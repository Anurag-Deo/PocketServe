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
    assert result["variant"]["workload"] == "vllm"
    assert result["variant"]["arrival_policy"] == "burst_before_submission"
    assert "historical" in result["notes"].lower()
    assert "throttled" not in result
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
    variant = row["variant"]
    notes = row["notes"]
    assert isinstance(variant, dict) and variant["arrival_policy"] == "serial_service"
    assert isinstance(notes, str) and "burst" in notes.lower()
    data["per_request"][0].update(
        arrival_time_s=10.0, token_times_s=[10.01, 10.012, 10.016], wall_time_s=0.5
    )
    legacy = _convert(data, "A", "A12", None, "test").to_dict()
    assert legacy["e2e_p99_ms"] == pytest.approx(16.0)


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
    assert variant["workload"] == "bmax-repeat-1"
    assert variant["arrival_policy"] == "burst_before_submission"
    assert variant["concurrency"] == 4
    assert "wall_time_s" not in variant
    assert "total_generated_tokens" not in variant
    assert row["max_concurrent_requests"] == 2
    assert row["e2e_p99_ms"] == 2995.0
    assert row["first_to_last_p99_ms"] == 990.0
    data["arrival_policy"] = "burst_before_submission"
    explicit = _convert(data, "B", "BMAX", 4, "bmax-repeat-1").to_dict()
    assert "PocketServe" in str(explicit["notes"])
    assert "after enqueue" in str(explicit["notes"])
    del data["arrival_policy"]
    data["wall_time_s"] = 5.0
    data["total_generated_tokens"] = 4
    other = _convert(data, "B", "BMAX", 4, "bmax-repeat-1").to_dict()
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
            "workload_kind": "track_a",
            "prompt_ids": track_a_prompt(1024),
            "max_new_tokens": 256,
            "temperature": 0.0,
        }
    ]


def test_export_a12_declares_domain_kind_for_both_temperatures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import compare_external, external_vllm
    from benchmarks.workloads import WorkloadRequest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(compare_external, "resolve_model_dir", lambda _: tmp_path)
    monkeypatch.setattr(compare_external, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(
        compare_external, "speculative_domain", lambda *_args: [WorkloadRequest([1], 2)]
    )
    main(["--export", "a12"])
    for domain in ("code", "qa", "creative"):
        first, kind = external_vllm._load_workload(tmp_path / "workloads" / f"a12-{domain}.json")
        second, other_kind = external_vllm._load_workload(
            tmp_path / "workloads" / f"a12-{domain}-temp1.json"
        )
        assert kind == other_kind == f"a12-{domain}"
        assert external_vllm._workload_sha256(first) != external_vllm._workload_sha256(second)


def test_export_bmax_declares_variable_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import compare_external
    from benchmarks.workloads import WorkloadRequest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(compare_external, "resolve_model_dir", lambda _: tmp_path)
    monkeypatch.setattr(compare_external, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(
        compare_external, "variable_mix", lambda *args, **kwargs: [WorkloadRequest([1], 2)]
    )
    main(["--export", "bmax"])
    workload = json.loads((tmp_path / "workloads" / "bmax.json").read_text())
    assert workload[0]["workload_kind"] == "variable"


def test_export_peak_keeps_first_distinct_prompts_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import compare_external, external_vllm
    from benchmarks.workloads import WorkloadRequest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(compare_external, "resolve_model_dir", lambda _: tmp_path)
    monkeypatch.setattr(compare_external, "load_tokenizer", lambda _: None)

    def variable_mix(_tokenizer: object, *, seed: int, num_requests: int) -> list[WorkloadRequest]:
        assert num_requests == 64
        return [WorkloadRequest([i], seed + 1) for i in range(seed * 63, seed * 63 + 64)]

    monkeypatch.setattr(compare_external, "variable_mix", variable_mix)
    main(["--export", "peak"])
    path = tmp_path / "workloads" / "peak.json"
    requests, kind = external_vllm._load_workload(path)
    assert kind == "peak-variable"
    assert [request["prompt_ids"] for request in requests] == [[i] for i in range(512)]
    assert [requests[i]["max_new_tokens"] for i in (63, 64, 126, 127, 511)] == [1, 2, 2, 3, 9]
    assert all(request["temperature"] == 0.0 for request in requests)


def test_rejects_missing_required_run_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Incomplete reference data cannot silently become a benchmark result."""
    source = tmp_path / "missing.json"
    source.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--input", str(source), "--track", "A", "--stage", "A6"])
    assert "vllm_version" in capsys.readouterr().err


def test_archived_workload_enrichment_and_shape_validation(tmp_path: Path) -> None:
    """Only a matching archived workload can supply a kind and content identity."""
    source = tmp_path / "run.json"
    workload = tmp_path / "workload.json"
    data = {
        "vllm_version": "v",
        "torch_version": "t",
        "triton_version": "tr",
        "driver_version": "d",
        "gpu_name": "g",
        "timestamp": "now",
        "model": "m",
        "dtype": "bf16",
        "gpu_memory_utilization": 0.8,
        "enforce_eager": False,
        "num_requests": 1,
        "total_generated_tokens": 2,
        "wall_time_s": 1.0,
        "output_tok_s": 2.0,
        "notes": "old",
        "per_request": [{"prompt_len": 2, "max_new_tokens": 2, "temperature": 0.0}],
    }
    source.write_text(json.dumps(data), encoding="utf-8")
    item = {
        "prompt_ids": [1, 2],
        "max_new_tokens": 2,
        "temperature": 0,
        "workload_kind": "variable",
    }
    workload.write_text(json.dumps([item]), encoding="utf-8")
    args = [
        "--input",
        str(source),
        "--workload-input",
        str(workload),
        "--track",
        "B",
        "--stage",
        "BMAX",
        "--results-dir",
        str(tmp_path),
    ]
    main(args)
    row = json.loads((tmp_path / "track_b.jsonl").read_text())
    assert row["variant"]["workload"] == "variable"
    first_hash = row["variant"]["workload_sha256"]
    assert len(first_hash) == 64
    assert "cannot independently verify prompt IDs" in row["notes"]
    data["workload_sha256"] = first_hash
    source.write_text(json.dumps(data), encoding="utf-8")
    item["prompt_ids"] = [1, 3]
    workload.write_text(json.dumps([item]), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(args)
    del data["workload_sha256"]
    source.write_text(json.dumps(data), encoding="utf-8")
    workload.write_text(json.dumps([item]), encoding="utf-8")
    main(args)
    rows = (tmp_path / "track_b.jsonl").read_text().splitlines()
    assert json.loads(rows[1])["variant"]["workload_sha256"] != first_hash
    item["max_new_tokens"] = 3
    workload.write_text(json.dumps([item]), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(args)
    assert len((tmp_path / "track_b.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    "field,value",
    [("prompt_len", 3), ("max_new_tokens", 4), ("temperature", 0.5), ("num_requests", 2)],
)
def test_archived_workload_rejects_mismatched_shape(
    tmp_path: Path, field: str, value: int | float
) -> None:
    from benchmarks.compare_external import _enrich_workload

    data = {
        "num_requests": 1,
        "per_request": [{"prompt_len": 2, "max_new_tokens": 2, "temperature": 0.0}],
    }
    if field == "num_requests":
        data[field] = value
    else:
        data["per_request"][0][field] = value
    workload = tmp_path / "workload.json"
    workload.write_text('[{"prompt_ids":[1,2],"max_new_tokens":2,"temperature":0}]')
    with pytest.raises(ValueError, match="workload"):
        _enrich_workload(data, workload)
