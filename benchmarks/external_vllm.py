"""Run an offline reference workload with the separate official vLLM environment."""

import argparse
import importlib
import json
import math
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from fcntl import LOCK_EX, flock
from pathlib import Path
from typing import Any, Iterator, TypedDict


class _Request(TypedDict):
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float


@contextmanager
def _gpu_lock() -> Iterator[None]:
    # The vLLM environment is separate from nano-infer, but uses the same lock.
    path = Path.home() / ".cache" / "nano-infer" / "gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        flock(handle, LOCK_EX)
        yield


def _load_workload(path: Path) -> list[_Request]:
    with path.open(encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, list) or not data:
        raise ValueError("workload must be a non-empty JSON list")
    requests: list[_Request] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"request {index} must be an object")
        missing = {"prompt_ids", "max_new_tokens", "temperature"} - item.keys()
        if missing:
            raise ValueError(f"request {index} missing required fields: {', '.join(sorted(missing))}")
        ids = item["prompt_ids"]
        length = item["max_new_tokens"]
        temperature = item["temperature"]
        if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError(f"request {index} prompt_ids must be a non-empty list of token IDs")
        if type(length) is not int or length < 1:
            raise ValueError(f"request {index} max_new_tokens must be a positive integer")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError(f"request {index} temperature must be a finite non-negative number")
        requests.append({"prompt_ids": ids, "max_new_tokens": length, "temperature": float(temperature)})
    return requests


def _driver_version() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).splitlines()[0].strip()


def _run(args: argparse.Namespace, requests: list[_Request]) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    vllm = importlib.import_module("vllm")
    triton = importlib.import_module("triton")
    options: dict[str, Any] = {
        "model": args.model,
        "dtype": "bfloat16",
        "enforce_eager": args.enforce_eager,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": max(len(r["prompt_ids"]) + r["max_new_tokens"] for r in requests),
        "seed": 0,
        # RequestStateStats.first_token_latency is not populated without stats collection.
        "disable_log_stats": False,
    }
    if args.concurrency is not None:
        options["max_num_seqs"] = args.concurrency
    llm = vllm.LLM(**options)
    prompts = [{"prompt_token_ids": request["prompt_ids"]} for request in requests]
    params = [
        vllm.SamplingParams(max_tokens=r["max_new_tokens"], temperature=r["temperature"])
        for r in requests
    ]
    per_request: list[dict[str, Any]] = []

    def record(output: Any, wall_time_s: float | None) -> None:
        metrics = output.metrics
        latency = getattr(metrics, "first_token_latency", None)
        ttft_ms = latency * 1000 if latency is not None and latency > 0 else None
        per_request.append({
            "generated_tokens": len(output.outputs[0].token_ids),
            "wall_time_s": wall_time_s,
            "ttft_ms": ttft_ms,
            "per_token_times_ms": None,
        })

    timestamp = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    if args.per_sequence:
        for prompt, sampling in zip(prompts, params, strict=True):
            request_start = time.perf_counter()
            output = llm.generate([prompt], [sampling], use_tqdm=False)[0]
            elapsed = time.perf_counter() - request_start
            record(output, elapsed)
    else:
        outputs = llm.generate(prompts, params, use_tqdm=False)
        for output in outputs:
            record(output, None)
    elapsed = time.perf_counter() - start
    generated = sum(request["generated_tokens"] for request in per_request)
    latencies = [request["ttft_ms"] for request in per_request]
    ttft = sum(latencies) / len(latencies) if all(value is not None for value in latencies) else None
    return {
        "vllm_version": str(vllm.__version__),
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
        "driver_version": _driver_version(),
        "gpu_name": torch.cuda.get_device_name(),
        "timestamp": timestamp,
        "model": args.model,
        "dtype": "bfloat16",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "max_model_len": options["max_model_len"],
        "concurrency": args.concurrency,
        "per_sequence": args.per_sequence,
        "num_requests": len(requests),
        "total_generated_tokens": generated,
        "wall_time_s": elapsed,
        "output_tok_s": generated / elapsed,
        "ttft_ms": ttft,
        "per_request": per_request,
        "notes": (
            "Output throughput includes prefill and generate-call overhead; TTFT is the mean "
            "of vLLM request first-token latencies when all are available. "
            "vLLM CompletionOutput does not expose per-token timestamps; per-token timings "
            "are unavailable. Per-request wall times are available only in per-sequence mode."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """Run a JSON workload and write one measured vLLM run as a JSON object."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSON workload file")
    parser.add_argument("--output", required=True, type=Path, help="JSON output file")
    parser.add_argument("--model", choices=("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"), default="Qwen/Qwen3-1.7B")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--per-sequence", action="store_true")
    parser.add_argument("--concurrency", type=int, help="vLLM maximum number of sequences")
    args = parser.parse_args(argv)
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.per_sequence and args.concurrency not in (None, 1):
        parser.error("--per-sequence cannot be combined with concurrency greater than 1")
    try:
        requests = _load_workload(args.input)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read workload {args.input}: {exc}")
    with _gpu_lock():
        result = _run(args, requests)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        parser.error(f"cannot write output {args.output}: {exc}")


if __name__ == "__main__":
    main()
