"""Tests for converting official vLLM results to benchmark result lines."""

import json
from pathlib import Path

import pytest

from benchmarks.compare_external import main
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
                    {"generated_tokens": 32, "wall_time_s": None},
                    {"generated_tokens": 48, "wall_time_s": None},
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
    assert result["total_tok_s"] == 40.0
    assert "decode_tok_s" not in result
    assert result["num_requests"] == 2
    assert result["variant"]["total_generated_tokens"] == 80
    assert result["variant"]["reference_for"] == "BMAX"
    assert result["variant"]["concurrency"] == 8
    assert result["config_flags"]["vllm_version"] == "0.35.0"
    assert result["config_flags"]["dtype"] == "bfloat16"
    assert result["config_flags"]["enforce_eager"] is False
    assert result["config_flags"]["gpu_memory_utilization"] == 0.8
    assert result["torch_version"] == "2.14.0+cu130"
    assert result["triton_version"] == "3.9.0"
    assert "ttft_ms" not in result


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
