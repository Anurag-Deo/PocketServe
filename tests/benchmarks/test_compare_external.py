"""Tests for converting official vLLM results to benchmark result lines."""

import json
from pathlib import Path

import pytest

from benchmarks.compare_external import _convert, main
from benchmarks.workloads import track_a_prompt


def test_converts_vllm_run_to_track_result(tmp_path: Path) -> None:
    """Preserve measured output throughput, token count, versions, and reference stage."""
    source = tmp_path / "vllm.json"
    source.write_text(
        json.dumps(
            {
                "vllm_version": "0.35.0",
                "torch_version": "2.14.0+cu130",
                "triton_version": "3.9.0",
                "driver_version": "621.40",
                "gpu_name": "test GPU",
                "model": "Qwen/Qwen3-1.7B",
                "dtype": "bfloat16",
                "gpu_memory_utilization": 0.8,
                "enforce_eager": False,
                "per_sequence": False,
                "concurrency": 8,
                "num_requests": 2,
                "total_generated_tokens": 80,
                "wall_time_s": 2.0,
                "output_tok_s": 40.0,
                "ttft_ms": 123.0,
                "per_request": [
                    {"generated_tokens": 32, "prompt_len": 100, "wall_time_s": None},
                    {"generated_tokens": 48, "prompt_len": 120, "wall_time_s": None},
                ],
                "timestamp": "2026-12-12T12:00:00+00:00",
                "notes": "Per-token timestamps unavailable.",
            }
        ),
        encoding="utf-8",
    )
    main(
        [
            "--input",
            str(source),
            "--track",
            "B",
            "--stage",
            "BMAX",
            "--concurrency",
            "8",
            "--results-dir",
            str(tmp_path),
        ]
    )
    result = json.loads((tmp_path / "track_b.jsonl").read_text(encoding="utf-8"))
    assert result["stage_id"] == "REF-vllm"
    assert result["track"] == "B"
    assert result["total_tok_s"] == 150.0
    assert result["output_tok_s"] == 40.0
    assert "decode_tok_s" not in result
    assert result["num_requests"] == 2
    assert result["variant"]["workload"] == "variable"
    assert "wall_time_s" not in result["variant"]
    assert "total_generated_tokens" not in result["variant"]
    assert result["variant"]["reference_for"] == "BMAX"
    assert result["variant"]["concurrency"] == 8
    assert result["config_flags"]["vllm_version"] == "0.35.0"
    assert result["config_flags"]["dtype"] == "bfloat16"
    assert result["config_flags"]["enforce_eager"] is False
    assert result["config_flags"]["gpu_memory_utilization"] == 0.8
    assert result["torch_version"] == "2.14.0+cu130"
    assert result["triton_version"] == "3.9.0"
    assert "ttft_ms" not in result


def test_streaming_latencies_are_converted() -> None:
    """Per-sequence arrivals and token gaps survive conversion into published metrics."""
    data = {
        "vllm_version": "0.35",
        "model": "m",
        "dtype": "bf16",
        "enforce_eager": False,
        "gpu_memory_utilization": 0.8,
        "timestamp": "now",
        "gpu_name": "gpu",
        "driver_version": "d",
        "torch_version": "t",
        "triton_version": "tr",
        "num_requests": 1,
        "total_generated_tokens": 3,
        "wall_time_s": 1.0,
        "output_tok_s": 3.0,
        "notes": "streaming",
        "per_sequence": True,
        "per_request": [
            {
                "prompt_len": 7,
                "max_new_tokens": 3,
                "temperature": 0,
                "ttft_ms": 10.0,
                "per_token_times_ms": [2.0, 4.0],
            }
        ],
    }
    row = _convert(data, "A", "A6", None, "test").to_dict()
    assert row["total_tok_s"] == 10.0 and row["output_tok_s"] == 3.0
    assert row["ttft_ms"] == 10.0 and row["e2e_p99_ms"] == 16.0
    assert row["first_to_last_p99_ms"] == 6.0
    assert row["itl_p99_ms"] == pytest.approx(3.98)


def test_track_b_streaming_uses_completion_and_observed_concurrency() -> None:
    """B rows group repeatably and use arrival-to-completion, not last-token time."""
    data = {
        "vllm_version": "0.35.0",
        "model": "m",
        "dtype": "bfloat16",
        "enforce_eager": False,
        "gpu_memory_utilization": 0.8,
        "timestamp": "now",
        "gpu_name": "gpu",
        "driver_version": "d",
        "torch_version": "t",
        "triton_version": "tr",
        "num_requests": 2,
        "total_generated_tokens": 3,
        "wall_time_s": 4.0,
        "output_tok_s": 0.75,
        "notes": "streaming",
        "per_sequence": False,
        "max_concurrent_requests": 2,
        "per_request": [
            {
                "prompt_len": 2,
                "max_new_tokens": 2,
                "temperature": 0.0,
                "wall_time_s": 2.5,
                "ttft_ms": 1000.0,
                "per_token_times_ms": [1000.0],
            },
            {
                "prompt_len": 3,
                "max_new_tokens": 1,
                "temperature": 0.0,
                "wall_time_s": 3.0,
                "ttft_ms": 1000.0,
                "per_token_times_ms": [],
            },
        ],
    }
    row = _convert(data, "B", "BMAX", 4, "bmax-repeat-1").to_dict()
    variant = row["variant"]
    assert isinstance(variant, dict)
    assert variant["workload"] == "variable"
    assert variant["concurrency"] == 4
    assert "wall_time_s" not in variant
    assert "total_generated_tokens" not in variant
    assert row["max_concurrent_requests"] == 2
    assert row["e2e_p99_ms"] == 2995.0
    assert row["first_to_last_p99_ms"] == 990.0
    data["wall_time_s"] = 5.0
    data["total_generated_tokens"] = 4
    other = _convert(data, "B", "BMAX", 4, "bmax-repeat-2").to_dict()
    assert row["variant"] == other["variant"]
    del data["max_concurrent_requests"]
    assert "max_concurrent_requests" not in _convert(data, "B", "BMAX", 4, "x").to_dict()


def test_export_a6_uses_the_stage_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The exported single-stream reference uses the actual Track A tokens and length."""
    monkeypatch.chdir(tmp_path)
    main(["--export", "a6"])
    workload = json.loads((tmp_path / "workloads" / "a6.json").read_text(encoding="utf-8"))
    assert workload == [
        {
            "stage": "A6",
            "prompt_ids": track_a_prompt(1024),
            "max_new_tokens": 256,
            "temperature": 0.0,
        }
    ]


def test_rejects_missing_required_run_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Incomplete reference data cannot silently become a benchmark result."""
    source = tmp_path / "missing.json"
    source.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--input", str(source), "--track", "A", "--stage", "A6"])
    assert "vllm_version" in capsys.readouterr().err
