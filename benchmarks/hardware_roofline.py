"""Measure GPU bandwidth, matmul throughput, and attention backend support."""

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

from pocketserve.config import ModelConfig
from pocketserve.hub import resolve_model_dir
from pocketserve.runtime import Hardware, gpu_lock


def weight_bytes(config: ModelConfig) -> tuple[int, int]:
    """Calculate BF16 and group-128 INT4 decode weight traffic from model dimensions."""
    h = config.hidden_size
    q = config.num_query_heads * config.head_dim
    kv = config.num_kv_heads * config.head_dim
    linear = config.num_layers * (h * (q + 2 * kv) + q * h + 3 * h * config.intermediate_size)
    if not config.tie_word_embeddings:
        linear += config.vocab_size * h
    # Layer norms and query/key norms remain BF16 alongside the embedding.
    other = config.vocab_size * h + config.num_layers * (2 * h + 2 * config.head_dim) + h
    if linear % 128:
        raise ValueError("linear weight count must be divisible by INT4 group size 128")
    return 2 * (linear + other), linear // 2 + (linear // 128) * 4 + other * 2


def _elapsed_ms(fn: Callable[[], object], iterations: int = 200) -> float:
    for _ in range(20):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _attention_inputs(
    query_length: int, context_length: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn((1, 16, query_length, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 8, context_length, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    return q, k, v


def _is_unsupported(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return ("not supported" in message or "unsupported" in message) and any(
        subject in message
        for subject in (
            "operation",
            "dtype",
            "datatype",
            "data type",
            "bfloat16",
            "float8",
            "float16",
            "float32",
            "backend",
            "scaled_mm",
            "attention",
        )
    )


def _sdpa_unavailable(exc: RuntimeError) -> bool:
    """Recognize backend selection failures without hiding CUDA execution errors."""
    message = str(exc).lower()
    return _is_unsupported(exc) or any(
        phrase in message
        for phrase in (
            "no available kernel",
            "no suitable kernel",
            "no viable backend",
            "no available backend",
        )
    )


def _sdpa_probe() -> tuple[list[str], str, str]:
    shapes = [(_attention_inputs(128, 128), True), (_attention_inputs(1, 4096), False)]
    backends = [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
        SDPBackend.CUDNN_ATTENTION,
    ]
    supported_by_shape: list[list[str]] = []
    unsupported_by_shape: list[list[str]] = []
    default_kernels: list[str] = []
    for (q, k, v), causal in shapes:
        mask = (
            None
            if causal
            else torch.ones((q.shape[0], 1, 1, k.shape[2]), device=q.device, dtype=torch.bool)
        )
        supported: list[str] = []
        unsupported: list[str] = []
        for backend in backends:
            try:
                with sdpa_kernel(backend):
                    F.scaled_dot_product_attention(
                        q, k, v, attn_mask=mask, enable_gqa=True, is_causal=causal
                    )
                    torch.cuda.synchronize()
            except RuntimeError as exc:
                if not _sdpa_unavailable(exc):
                    raise
                unsupported.append(f"{str(backend).split('.')[-1]}: {exc}")
                continue
            supported.append(str(backend).split(".")[-1])
        supported_by_shape.append(supported)
        unsupported_by_shape.append(unsupported)
        try:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, enable_gqa=True, is_causal=causal
                )
                torch.cuda.synchronize()
            events = prof.events()
            if events is None:
                raise RuntimeError("Profiler did not capture SDPA events")
            kernels = [event.name for event in events if event.device_type.name == "CUDA"]
            if not kernels:
                raise RuntimeError("Profiler did not capture the default SDPA CUDA kernel")
            kernel = kernels[0]
            if any("_scaled_dot_product_attention_math" in event.name for event in events):
                kernel = f"MATH: {kernel}"
            default_kernels.append(kernel)
        except RuntimeError as exc:
            if not _sdpa_unavailable(exc):
                raise
            default_kernels.append(f"unsupported: {exc}")
    prefill = default_kernels[0]
    if unsupported_by_shape[0]:
        prefill += f" (unsupported backends: {'; '.join(unsupported_by_shape[0])})"
    decode = (
        f"{default_kernels[1]} (per-row Boolean mask; supported backends: "
        f"{', '.join(supported_by_shape[1]) or 'none'}"
    )
    if unsupported_by_shape[1]:
        decode += f"; unsupported backends: {'; '.join(unsupported_by_shape[1])}"
    return supported_by_shape[0], prefill, decode + ")"


def _copy_bandwidth() -> float:
    size = 256 * 1024 * 1024
    src = torch.empty(size, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    copy_ms = _elapsed_ms(lambda: dst.copy_(src))
    return (2 * size) / (copy_ms / 1000) / 1e9


def _matmul_throughput() -> tuple[float, float | None, bool]:
    n = 4096
    a = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    bf16_ms = _elapsed_ms(lambda: torch.mm(a, b))
    bf16_tflops = 2 * n**3 / (bf16_ms / 1000) / 1e12
    fp8_tflops = None
    scaled_mm_supported = False
    b8 = b.t().contiguous().to(torch.float8_e4m3fn).t()
    scale_b = torch.ones((1, n), device="cuda", dtype=torch.float32)
    try:
        for rows in (1, n):
            a8 = a[:rows].contiguous().to(torch.float8_e4m3fn)
            scale_a = torch.ones((rows, 1), device="cuda", dtype=torch.float32)
            fp8_ms = _elapsed_ms(
                lambda a8=a8, scale_a=scale_a: torch._scaled_mm(  # pyright: ignore[reportPrivateImportUsage]
                    a8,
                    b8,
                    scale_a=scale_a,
                    scale_b=scale_b,
                    out_dtype=torch.float32,
                    use_fast_accum=False,
                )
            )
            if rows == n:
                fp8_tflops = 2 * n**3 / (fp8_ms / 1000) / 1e12
        scaled_mm_supported = True
    except RuntimeError as exc:
        if not _is_unsupported(exc):
            raise
    return bf16_tflops, fp8_tflops, scaled_mm_supported


def measure_hardware(config: ModelConfig) -> Hardware:
    """Measure the current GPU; the caller must hold the GPU lock."""
    bandwidth = _copy_bandwidth()
    bf16_tflops, fp8_tflops, scaled_mm_supported = _matmul_throughput()
    backends, kernel, decode_kernel = _sdpa_probe()
    bf16_bytes, int4_bytes = weight_bytes(config)
    return Hardware(
        gpu_name=torch.cuda.get_device_name(),
        gpu_memory_bytes=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
        copy_bandwidth_gbs=bandwidth,
        bf16_tflops=bf16_tflops,
        fp8_tflops=fp8_tflops,
        scaled_mm_supported=scaled_mm_supported,
        sdpa_backends=backends,
        sdpa_default_kernel=kernel,
        sdpa_decode_kernel=decode_kernel,
        triton_version=triton.__version__,
        bf16_weight_bytes=bf16_bytes,
        int4_weight_bytes=int4_bytes,
        roofline_bf16_tok_s=bandwidth * 1e9 / bf16_bytes,
        roofline_int4_tok_s=bandwidth * 1e9 / int4_bytes,
    )


def main() -> None:
    """Write the measured roofline to the project's results directory."""
    config = ModelConfig.from_pretrained(resolve_model_dir("Qwen/Qwen3-1.7B"))
    with gpu_lock():
        hardware = measure_hardware(config)
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "hardware.json").write_text(
        json.dumps(asdict(hardware), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
