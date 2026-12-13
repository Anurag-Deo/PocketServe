"""Run an offline reference workload with the separate official vLLM environment."""

import argparse
import hashlib
import importlib
import json
import math
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from fcntl import LOCK_EX, flock
from itertools import pairwise
from pathlib import Path
from typing import Any, TypedDict


class _Request(TypedDict):
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float


@contextmanager
def _gpu_lock() -> Iterator[None]:
    # The vLLM environment is separate from PocketServe, but uses the same lock.
    path = Path.home() / ".cache" / "pocketserve" / "gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        flock(handle, LOCK_EX)
        yield


def _load_workload(path: Path) -> tuple[list[_Request], str | None]:
    with path.open(encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, list) or not data:
        raise ValueError("workload must be a non-empty JSON list")
    requests: list[_Request] = []
    kinds: set[str | None] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"request {index} must be an object")
        missing = {"prompt_ids", "max_new_tokens", "temperature"} - item.keys()
        if missing:
            raise ValueError(
                f"request {index} missing required fields: {', '.join(sorted(missing))}"
            )
        if item.get("arrival_step", 0) != 0 or item.get("arrival_time_s", 0) != 0:
            raise ValueError(
                f"request {index} has a delayed arrival; offline generate "
                "admits all requests together"
            )
        kind = item.get("workload_kind")
        if kind is not None and (not isinstance(kind, str) or not kind):
            raise ValueError(f"request {index} workload_kind must be a non-empty string")
        kinds.add(kind)
        ids = item["prompt_ids"]
        length = item["max_new_tokens"]
        temperature = item["temperature"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(token) is not int or token < 0 for token in ids)
        ):
            raise ValueError(f"request {index} prompt_ids must be a non-empty list of token IDs")
        if type(length) is not int or length < 1:
            raise ValueError(f"request {index} max_new_tokens must be a positive integer")
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError(f"request {index} temperature must be a finite non-negative number")
        requests.append(
            {"prompt_ids": ids, "max_new_tokens": length, "temperature": float(temperature)}
        )
    if len(kinds) != 1:
        raise ValueError("workload_kind must agree across all requests")
    return requests, next(iter(kinds))


def _workload_sha256(requests: list[_Request]) -> str:
    """Hash normalized request content, independent of input metadata and formatting."""
    content = json.dumps(requests, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _driver_version() -> str:
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        )
        .splitlines()[0]
        .strip()
    )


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
    }
    if args.concurrency is not None:
        options["max_num_seqs"] = args.concurrency
    if args.max_num_batched_tokens is not None:
        options["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.streaming:
        # LLM disables stats by default; V1 get_metrics() requires them.
        options["disable_log_stats"] = False
    llm = vllm.LLM(**options)
    scheduler_config = llm.llm_engine.vllm_config.scheduler_config
    prompts = [{"prompt_token_ids": request["prompt_ids"]} for request in requests]
    params = [
        vllm.SamplingParams(
            max_tokens=r["max_new_tokens"], temperature=r["temperature"], ignore_eos=True
        )
        for r in requests
    ]
    # Match the ablation runner's warmup without leaving cached prefixes in the workload.
    warmup = vllm.SamplingParams(
        max_tokens=min(10, requests[0]["max_new_tokens"]), temperature=0, ignore_eos=True
    )
    llm.generate([prompts[0]], [warmup], use_tqdm=False)
    if not llm.reset_prefix_cache():
        raise RuntimeError("vLLM could not clear the warmup prefix cache")
    per_request: list[dict[str, Any]] = []
    max_concurrent_requests: int | None = None

    def sample_running() -> None:
        nonlocal max_concurrent_requests
        get_metrics = getattr(llm, "get_metrics", None)
        if get_metrics is None:
            return
        try:
            metrics = get_metrics()
        except (AttributeError, NotImplementedError, AssertionError):
            return
        values = [metric.value for metric in metrics if metric.name == "vllm:num_requests_running"]
        if values:
            running = int(sum(values))
            max_concurrent_requests = max(max_concurrent_requests or 0, running)

    def record(
        output: Any,
        request: _Request,
        wall_time_s: float | None,
        token_times: list[float] | None = None,
        arrival_time: float | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "generated_tokens": len(output.outputs[0].token_ids),
            "prompt_len": len(request["prompt_ids"]),
            "max_new_tokens": request["max_new_tokens"],
            "temperature": request["temperature"],
            "wall_time_s": wall_time_s,
        }
        if token_times and arrival_time is not None:
            row.update(
                arrival_time_s=arrival_time,
                token_times_s=[arrival_time + stamp for stamp in token_times],
                ttft_ms=token_times[0] * 1000,
                per_token_times_ms=[1000 * (b - a) for a, b in pairwise(token_times)],
            )
        per_request.append(row)

    timestamp = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    if args.per_sequence:
        for prompt, sampling, request in zip(prompts, params, requests, strict=True):
            request_start = time.perf_counter()
            if args.streaming:
                engine = llm.llm_engine
                engine.add_request("benchmark", prompt, sampling)
                token_times: list[float] = []
                output = None
                completion: float | None = None
                while engine.has_unfinished_requests():
                    for current in engine.step():
                        stamp = time.perf_counter() - request_start
                        count = len(current.outputs[0].token_ids)
                        token_times.extend([stamp] * (count - len(token_times)))
                        output = current
                        completion = stamp
                    sample_running()
                if output is None or completion is None:
                    raise RuntimeError("vLLM produced no output for the streaming request")
                record(output, request, completion, token_times, request_start)
            else:
                output = llm.generate([prompt], [sampling], use_tqdm=False)[0]
                elapsed = time.perf_counter() - request_start
                record(output, request, elapsed)
    elif args.streaming:
        engine = llm.llm_engine
        token_times_by_id: dict[str, list[float]] = {}
        indices: dict[str, int] = {}
        completed: dict[str, tuple[Any, float]] = {}
        for index, (prompt, sampling) in enumerate(zip(prompts, params, strict=True)):
            request_id = f"benchmark-{index}"
            indices[request_id] = index
            token_times_by_id[request_id] = []
            # add_request returns an internal ID, but RequestOutput uses the external ID.
            engine.add_request(request_id, prompt, sampling)
        while engine.has_unfinished_requests():
            outputs = engine.step()
            stamp = time.perf_counter() - start
            for output in outputs:
                request_id = output.request_id
                token_times = token_times_by_id[request_id]
                count = len(output.outputs[0].token_ids)
                token_times.extend([stamp] * (count - len(token_times)))
                if output.finished:
                    completed[request_id] = (output, stamp)
            sample_running()
        if len(completed) != len(requests):
            raise RuntimeError("vLLM did not produce a final output for every streaming request")
        for request_id, index in indices.items():
            output, completion = completed[request_id]
            record(output, requests[index], completion, token_times_by_id[request_id], start)
    else:
        outputs = llm.generate(prompts, params, use_tqdm=False)
        batch_elapsed = time.perf_counter() - start
        for output, request in zip(outputs, requests, strict=True):
            record(output, request, batch_elapsed if len(requests) == 1 else None)
    elapsed = time.perf_counter() - start
    generated = sum(request["generated_tokens"] for request in per_request)
    result: dict[str, Any] = {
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
        "max_num_batched_tokens": scheduler_config.max_num_batched_tokens,
        "max_num_seqs": scheduler_config.max_num_seqs,
        "concurrency": args.concurrency,
        "per_sequence": args.per_sequence,
        "arrival_policy": "serial_service" if args.per_sequence else "burst_before_submission",
        "workload_sha256": _workload_sha256(requests),
        "ignore_eos": True,
        "num_requests": len(requests),
        "total_generated_tokens": generated,
        "wall_time_s": elapsed,
        "output_tok_s": generated / elapsed,
        "total_tok_s": (generated + sum(len(r["prompt_ids"]) for r in requests)) / elapsed,
        "per_request": per_request,
        "notes": (
            "Output throughput includes prefill and generate-call overhead. "
            "A warmup of up to 10 tokens precedes measurement and its prefix cache is cleared; "
            "EOS is ignored to match the ablation runner. "
            + (
                "Serial requests use service arrivals. "
                if args.per_sequence
                else "Burst arrival precedes submission; PocketServe starts latency after enqueue. "
            )
            + (
                "Streaming uses monotonic arrival and token timestamps at the engine step "
                "boundary; tokens emitted in one step share a timestamp. "
                "Running concurrency is sampled from vLLM scheduler stats after each step; "
                "sampling and stats logging add overhead and may miss within-step peaks."
                if args.streaming
                else "TTFT and inter-token timings require --streaming."
            )
            + (
                " Running concurrency was unavailable."
                if args.streaming and max_concurrent_requests is None
                else ""
            )
        ),
    }
    if getattr(args, "workload_kind", None) is not None:
        result["workload_kind"] = args.workload_kind
    if max_concurrent_requests is not None:
        result["max_concurrent_requests"] = max_concurrent_requests
    return result


def main(argv: list[str] | None = None) -> None:
    """Run a JSON workload and write one measured vLLM run as a JSON object."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSON workload file")
    parser.add_argument("--output", required=True, type=Path, help="JSON output file")
    parser.add_argument(
        "--model", choices=("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"), default="Qwen/Qwen3-1.7B"
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--per-sequence", action="store_true")
    parser.add_argument(
        "--streaming", action="store_true", help="measure token timing via vLLM engine steps"
    )
    parser.add_argument("--concurrency", type=int, help="vLLM maximum number of sequences")
    parser.add_argument(
        "--max-num-batched-tokens", type=int, help="vLLM maximum tokens per scheduler iteration"
    )
    args = parser.parse_args(argv)
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.max_num_batched_tokens is not None and args.max_num_batched_tokens < 1:
        parser.error("--max-num-batched-tokens must be positive")
    if args.per_sequence and args.concurrency not in (None, 1):
        parser.error("--per-sequence cannot be combined with concurrency greater than 1")
    try:
        requests, args.workload_kind = _load_workload(args.input)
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
