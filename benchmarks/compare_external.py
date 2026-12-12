"""Convert an official vLLM JSON run into the shared result-line format."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Literal

from nano_infer.hub import load_tokenizer, resolve_model_dir
from nano_infer.runtime import ResultLine, new_run_id, write_result

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.workloads import WorkloadRequest, speculative_domain, track_a_prompt, variable_mix


def _export(stage: str) -> None:
    directory = Path("workloads")
    directory.mkdir(parents=True, exist_ok=True)

    def save(name: str, requests: list[WorkloadRequest], temperature: float) -> None:
        path = directory / f"{name}.json"
        workload = [
            {
                "stage": stage.upper(),
                "prompt_ids": request.prompt_token_ids,
                "max_new_tokens": request.max_new_tokens,
                "temperature": temperature,
            }
            for request in requests
        ]
        path.write_text(json.dumps(workload) + "\n", encoding="utf-8")
        print(f"{path}: {len(workload)} requests")

    if stage == "a6":
        save("a6", [WorkloadRequest(track_a_prompt(1024), 256)], 0.0)
        return
    tokenizer = load_tokenizer(resolve_model_dir("Qwen/Qwen3-1.7B"))
    if stage == "a12":
        for domain in ("code", "qa", "creative"):
            requests = speculative_domain(tokenizer, domain)
            save(f"a12-{domain}", requests, 0.0)
            save(f"a12-{domain}-temp1", requests, 1.0)
    else:
        save("bmax", variable_mix(tokenizer, num_requests=64), 0.0)


def _load_run(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("reference input must be a JSON object")
    required = (
        "vllm_version",
        "torch_version",
        "triton_version",
        "driver_version",
        "gpu_name",
        "timestamp",
        "model",
        "dtype",
        "gpu_memory_utilization",
        "enforce_eager",
        "num_requests",
        "total_generated_tokens",
        "wall_time_s",
        "output_tok_s",
        "per_request",
        "notes",
    )
    missing = [key for key in required if key not in data or data[key] is None]
    if missing:
        raise ValueError(f"missing required reference fields: {', '.join(missing)}")
    return data


def _convert(
    data: dict[str, Any],
    track: Literal["A", "B"],
    stage: str,
    concurrency: int | None,
    workload: str,
) -> ResultLine:
    variant: dict[str, object] = {
        "reference_for": stage,
        "workload": "variable" if track == "B" else workload,
        "per_sequence": data.get("per_sequence", False),
    }
    if concurrency is not None:
        variant["concurrency"] = concurrency
    prompt_lengths = {request.get("prompt_len") for request in data["per_request"]}
    generation_lengths = {request.get("max_new_tokens") for request in data["per_request"]}
    temperatures = {request.get("temperature") for request in data["per_request"]}
    if len(temperatures) == 1 and None not in temperatures:
        variant["temperature"] = next(iter(temperatures))
    timed = [
        r
        for r in data["per_request"]
        if r.get("ttft_ms") is not None and r.get("per_token_times_ms") is not None
    ]
    gaps = [gap for r in timed for gap in r["per_token_times_ms"]]
    tpots = [statistics.mean(r["per_token_times_ms"]) for r in timed if r["per_token_times_ms"]]

    def percentile(values: list[float], p: float) -> float | None:
        if not values:
            return None
        values = sorted(values)
        rank = (len(values) - 1) * p
        low = math.floor(rank)
        return values[low] + (values[math.ceil(rank)] - values[low]) * (rank - low)

    return ResultLine(
        stage_id="REF-vllm",
        track=track,
        config_flags={
            "vllm_version": data["vllm_version"],
            "model": data["model"],
            "dtype": data["dtype"],
            "enforce_eager": data["enforce_eager"],
            "gpu_memory_utilization": data["gpu_memory_utilization"],
        },
        cumulative=False,
        run_id=new_run_id(),
        timestamp=data["timestamp"],
        gpu_name=data["gpu_name"],
        driver_version=data["driver_version"],
        torch_version=data["torch_version"],
        triton_version=data["triton_version"],
        num_requests=data["num_requests"],
        prompt_len=next(iter(prompt_lengths)) if len(prompt_lengths) == 1 else None,
        gen_len=next(iter(generation_lengths)) if len(generation_lengths) == 1 else None,
        ttft_ms=percentile([r["ttft_ms"] for r in timed], 0.5),
        e2e_p99_ms=percentile(
            [
                r["wall_time_s"] * 1000
                if r.get("wall_time_s") is not None
                else r["ttft_ms"] + sum(r["per_token_times_ms"])
                for r in timed
            ],
            0.99,
        ),
        first_to_last_p99_ms=percentile([sum(r["per_token_times_ms"]) for r in timed], 0.99),
        tpot_p50_ms=percentile(tpots, 0.5),
        tpot_p99_ms=percentile(tpots, 0.99),
        itl_p99_ms=percentile(gaps, 0.99),
        output_tok_s=data["output_tok_s"],
        max_concurrent_requests=data.get("max_concurrent_requests"),
        total_tok_s=(
            data["total_generated_tokens"] + sum(r["prompt_len"] for r in data["per_request"])
        )
        / data["wall_time_s"],
        variant=variant,
        notes=(
            f"{data['notes']} Wall time: {data['wall_time_s']} s; "
            f"generated tokens: {data['total_generated_tokens']}."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    """Append one converted reference measurement to the selected track file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=("a6", "a12", "bmax"))
    parser.add_argument("--input", type=Path, help="vLLM run JSON file")
    parser.add_argument("--track", choices=("A", "B"))
    parser.add_argument("--stage", choices=("A6", "A12", "BMAX"))
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if args.export is not None:
        if any(
            value is not None for value in (args.input, args.track, args.stage, args.concurrency)
        ):
            parser.error("--export cannot be combined with conversion options")
        try:
            _export(args.export)
        except (OSError, ValueError) as exc:
            parser.error(f"cannot export {args.export} workload: {exc}")
        return
    if args.input is None or args.track is None or args.stage is None:
        parser.error("conversion requires --input, --track and --stage")
    if (args.stage == "BMAX") != (args.track == "B"):
        parser.error("A6 and A12 require track A; BMAX requires track B")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be positive")
    try:
        data = _load_run(args.input)
        recorded = data.get("concurrency")
        if args.concurrency is not None and args.concurrency != recorded:
            raise ValueError("--concurrency must match the concurrency recorded by vLLM")
        line = _convert(data, args.track, args.stage, recorded, args.input.stem)
        write_result(line, args.results_dir)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot convert reference {args.input}: {exc}")


if __name__ == "__main__":
    main()
