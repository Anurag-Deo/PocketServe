"""Benchmark eager, compiled, and Triton implementations of the three fusions."""

import json
import math
import statistics
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F
from torch import Tensor

from pocketserve.kernels.qknorm_rope_triton import qknorm_rope_fused
from pocketserve.kernels.rmsnorm_triton import fused_add_rmsnorm
from pocketserve.kernels.swiglu_triton import swiglu_fused
from pocketserve.runtime import gpu_lock


def _rmsnorm(x: Tensor, residual: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    residual.add_(x)
    f = residual.float()
    norm = (f * torch.rsqrt(f.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    return norm * weight, residual


def _qknorm_rope(
    q: Tensor, k: Tensor, qw: Tensor, kw: Tensor, positions: Tensor, theta: float, eps: float
) -> tuple[Tensor, Tensor]:
    dim = q.shape[-1]
    inv_freq = theta ** (-torch.arange(0, dim, 2, device=q.device).float() / dim)
    angle = positions.float()[:, None, None] * inv_freq[None, None, :]
    cos, sin = angle.cos().to(q.dtype), angle.sin().to(q.dtype)

    def apply(x: Tensor, weight: Tensor) -> Tensor:
        f = x.float()
        norm = (f * torch.rsqrt(f.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
        first, second = (norm * weight).chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)

    return apply(q, qw), apply(k, kw)


def _swiglu(gate_up: Tensor) -> Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _measure(fn: Callable[[], object]) -> tuple[float, float]:
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(200)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(200)]
    for start, end in zip(starts, ends, strict=True):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    times = sorted(start.elapsed_time(end) * 1000 for start, end in zip(starts, ends, strict=True))
    return statistics.median(times), times[math.ceil(0.99 * len(times)) - 1]


def main() -> None:
    """Append 18 independent operation measurements to results/microbench.jsonl."""
    with gpu_lock(), torch.inference_mode():
        run_id = uuid4().hex
        timestamp = datetime.now(UTC).isoformat()
        gpu_name = torch.cuda.get_device_name()
        compiled_rms = torch.compile(_rmsnorm)
        compiled_qk = torch.compile(_qknorm_rope)
        compiled_swiglu = torch.compile(_swiglu)
        lines: list[dict[str, object]] = []
        for rows in (1, 512):
            x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
            weight = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
            residuals = [torch.randn_like(x) for _ in range(3)]
            q = torch.randn(rows, 16, 128, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(rows, 8, 128, device="cuda", dtype=torch.bfloat16)
            qw = torch.randn(128, device="cuda", dtype=torch.bfloat16)
            kw = torch.randn(128, device="cuda", dtype=torch.bfloat16)
            positions = torch.arange(rows, device="cuda")
            gate_up = torch.randn(rows, 12288, device="cuda", dtype=torch.bfloat16)
            operations: list[tuple[str, list[tuple[str, Callable[[], object]]]]] = [
                (
                    "rmsnorm",
                    [
                        ("eager", partial(_rmsnorm, x, residuals[0], weight, 1e-6)),
                        ("compiled", partial(compiled_rms, x, residuals[1], weight, 1e-6)),
                        ("triton", partial(fused_add_rmsnorm, x, residuals[2], weight, 1e-6)),
                    ],
                ),
                (
                    "qknorm_rope",
                    [
                        (
                            "eager",
                            partial(_qknorm_rope, q, k, qw, kw, positions, 1_000_000.0, 1e-6),
                        ),
                        (
                            "compiled",
                            partial(compiled_qk, q, k, qw, kw, positions, 1_000_000.0, 1e-6),
                        ),
                        (
                            "triton",
                            partial(qknorm_rope_fused, q, k, qw, kw, positions, 1_000_000.0, 1e-6),
                        ),
                    ],
                ),
                (
                    "swiglu",
                    [
                        ("eager", partial(_swiglu, gate_up)),
                        ("compiled", partial(compiled_swiglu, gate_up)),
                        ("triton", partial(swiglu_fused, gate_up)),
                    ],
                ),
            ]
            for op, implementations in operations:
                for impl, fn in implementations:
                    p50, p99 = _measure(fn)
                    lines.append(
                        {
                            "op": op,
                            "gpu_name": gpu_name,
                            "impl": impl,
                            "num_tokens": rows,
                            "us_p50": p50,
                            "us_p99": p99,
                            "run_id": run_id,
                            "timestamp": timestamp,
                        }
                    )
        results = Path("results/microbench.jsonl")
        results.parent.mkdir(parents=True, exist_ok=True)
        with results.open("a", encoding="utf-8") as output:
            for line in lines:
                output.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
