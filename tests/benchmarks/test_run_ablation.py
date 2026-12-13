"""Regression coverage for benchmark workload and measurement boundaries."""

import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks import profile_step, run_ablation
from benchmarks.workloads import WorkloadRequest
from pocketserve.config import EngineConfig, ModelConfig
from pocketserve.eval.correctness import GateReport
from pocketserve.model.paged_cache import PagedKVCache
from pocketserve.quant.pack_int4 import PackedInt4
from pocketserve.serving.block_manager import OutOfBlocksError
from pocketserve.serving.engine import Generation, KvStats, RunResult
from viz.generate_blog_assets import _workload_matches


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--stage", "BMAX", "--workload-input", "WORKLOAD"], "--concurrency"),
        (["--stage", "BMAX", "--concurrency", "1"], "--workload-input"),
        (["--stage", "B9", "--workload-input", "WORKLOAD", "--concurrency", "1"], "BMAX"),
        (["--all", "--workload-input", "WORKLOAD", "--concurrency", "1"], "BMAX"),
        (
            ["--stage", "BMAX", "--workload-input", "WORKLOAD", "--concurrency", "1", "--quick"],
            "--quick",
        ),
        (
            [
                "--stage",
                "BMAX",
                "--workload-input",
                "WORKLOAD",
                "--concurrency",
                "1",
                "--set",
                "max_batch_size=2",
            ],
            "max_batch_size",
        ),
        (
            ["--stage", "BMAX", "--workload-input", "WORKLOAD", "--concurrency", "1", "1"],
            "duplicate",
        ),
        (["--stage", "BMAX", "--workload-input", "WORKLOAD", "--concurrency", "0"], "concurrency"),
        (["--stage", "BMAX", "--workload-input", "WORKLOAD", "--concurrency", "3"], "concurrency"),
        (
            [
                "--stage",
                "BMAX",
                "--workload-input",
                "WORKLOAD",
                "--concurrency",
                "1",
                "--set",
                "max_seq_len=3",
            ],
            "max_seq_len",
        ),
    ],
)
def test_exported_workload_rejects_invalid_cli_before_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    message: str,
) -> None:
    path = tmp_path / "workload.json"
    path.write_text(
        json.dumps(
            [
                {"prompt_ids": [1, 2], "max_new_tokens": 2, "temperature": 0},
                {"prompt_ids": [3], "max_new_tokens": 3, "temperature": 0},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv", ["run_ablation", *(str(path) if a == "WORKLOAD" else a for a in arguments)]
    )
    monkeypatch.setattr(run_ablation, "gpu_lock", lambda: pytest.fail("GPU lock acquired"))
    with pytest.raises(SystemExit) as exc:
        run_ablation.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [
        '[{"prompt_ids":[1],"max_new_tokens":1,"temperature":0.5}]',
        '[{"prompt_ids":[1],"max_new_tokens":1,"temperature":0,"arrival_step":1}]',
        '[{"prompt_ids":[],"max_new_tokens":1,"temperature":0}]',
        "not json",
    ],
)
def test_exported_workload_rejects_unsupported_or_invalid_data_before_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str,
) -> None:
    path = tmp_path / "workload.json"
    path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["run_ablation", "--stage", "BMAX", "--workload-input", str(path), "--concurrency", "1"],
    )
    monkeypatch.setattr(run_ablation, "gpu_lock", lambda: pytest.fail("GPU lock acquired"))
    with pytest.raises(SystemExit) as exc:
        run_ablation.main()
    assert exc.value.code == 2


def test_exported_workload_runs_only_cumulative_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "workload.json"
    path.write_text(
        json.dumps(
            [
                {
                    "prompt_ids": [1, 2],
                    "max_new_tokens": 2,
                    "temperature": 0,
                    "workload_kind": "peak-variable",
                },
                {
                    "prompt_ids": [3],
                    "max_new_tokens": 3,
                    "temperature": 0,
                    "workload_kind": "peak-variable",
                },
            ]
        ),
        encoding="utf-8",
    )
    rows = []
    gate = GateReport(True, 100, 0, 0, "ok")

    class Engine:
        def __init__(self, _config: object, eos: frozenset[int], **_kwargs: object) -> None:
            assert not eos
            self.model = object()

        def generate(self, *_args: object, **_kwargs: object) -> object:
            return SimpleNamespace()

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_ablation",
            "--stage",
            "BMAX",
            "--workload-input",
            str(path),
            "--concurrency",
            "1",
            "2",
        ],
    )
    monkeypatch.setattr(run_ablation, "gpu_lock", nullcontext)
    monkeypatch.setattr(run_ablation, "_check_hardware", lambda _: None)
    monkeypatch.setattr(run_ablation, "load_oracle", lambda _: SimpleNamespace(prompts=[[1]]))
    monkeypatch.setattr(run_ablation, "resolve_model_dir", lambda _: Path("snapshot"))
    monkeypatch.setattr(run_ablation, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(run_ablation, "LLMEngine", Engine)
    monkeypatch.setattr(run_ablation, "_gate_kind", lambda _: "lossless")
    monkeypatch.setattr(run_ablation, "_lossless_gate", lambda *_: gate)
    monkeypatch.setattr(run_ablation, "_compare_generated", lambda _a, _b, value: value)
    monkeypatch.setattr(run_ablation, "_batch_timed_gate", lambda _a, _b, value: value)
    monkeypatch.setattr(run_ablation, "_check_capacity", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        run_ablation, "_record", lambda *args, **kwargs: rows.append((args, kwargs))
    )
    assert run_ablation.main() == 0
    assert len(rows) == 2
    for cap, (args, kwargs) in zip((1, 2), rows, strict=True):
        assert args[1].max_batch_size == cap
        assert args[3] == [WorkloadRequest([1, 2], 2), WorkloadRequest([3], 3)]
        assert args[4]["concurrency"] == cap
        assert args[4]["workload"] == "peak-variable"
        assert (
            args[4]["workload_sha256"]
            == "288f0b9b5998a02775b793258e69a6bb337f02ec9572f51924fc16e581df21bb"
        )
        assert kwargs["cumulative"] is True


def test_workload_capacity_excludes_oracle() -> None:
    """The timed cache follows the requested workload, not a longer oracle prompt."""
    requests = [WorkloadRequest([1] * 128, 32)] * 8
    assert run_ablation._workload_capacity(requests) == 160


def test_paged_capacity_uses_largest_actual_request() -> None:
    """A long arrival is not multiplied by the number of short requests."""
    model = ModelConfig("test", 8, 2, 2, 2, 4, 16, 16, 1e-6, 10000, True)
    cache = PagedKVCache(model, torch.device("cpu"), 10, block_size=16)
    engine = SimpleNamespace(cache=cache)
    config = replace(EngineConfig.for_stage("B9"), block_size=16)
    requests = [WorkloadRequest([1] * 100, 10)] + [WorkloadRequest([1] * 16, 8)] * 8
    run_ablation._check_capacity(engine, requests, config)
    with pytest.raises(OutOfBlocksError):
        run_ablation._check_capacity(engine, [WorkloadRequest([1] * 160, 2)], config)


def test_speculative_bandwidth_excludes_prefill_and_no_decode() -> None:
    """No verification round yields no MBU; only timed decode forwards contribute."""
    result = SimpleNamespace(
        decode_target_forward_count=1,
        decode_draft_forward_count=2,
        decode_gpu_ms=4.0,
        target_forward_count=99,
        draft_forward_count=99,
        step_gpu_ms=[1000.0],
    )
    assert run_ablation._spec_bandwidth_pct(result, 1000, 500, 1e-3) == pytest.approx(50.0)  # type: ignore[arg-type]
    result.decode_gpu_ms = 0.0
    assert run_ablation._spec_bandwidth_pct(result, 1000, 500, 1e-3) is None  # type: ignore[arg-type]


def test_decode_rate_counts_only_outputs_from_decode_steps() -> None:
    """A mixed prefill step may also emit tokens and must not inflate decode speed."""
    result = SimpleNamespace(
        generations=[
            Generation(0, [1, 2, 3], "length", 0, [], [0, 1, 2]),
            Generation(1, [4, 5], "length", 0, [], [1, 2]),
        ],
        decode_step_indices=[2],
        decode_step_gpu_ms=[2.0],
    )
    assert run_ablation._decode_rate(result) == pytest.approx(1000.0)  # type: ignore[arg-type]


def test_speculative_burst_uses_full_verification_interval() -> None:
    """The first accepted burst is counted together with the work that produced it."""
    result = SimpleNamespace(verification_emitted_tokens=4, verification_elapsed_s=0.2)
    assert run_ablation._spec_decode_rate(result) == pytest.approx(20.0)  # type: ignore[arg-type]


def test_batched_model_bandwidth_counts_one_read_per_step() -> None:
    """A batch shares each model read instead of multiplying it by its output count."""
    assert run_ablation._model_bandwidth_pct(1000, [2.0, 2.0], 1e-3) == pytest.approx(50.0)


def test_naive_int4_bandwidth_includes_unpacked_matrix_read() -> None:
    """Naive INT4 reads the materialized BF16 weights in addition to packed weights."""
    packed = PackedInt4(
        torch.zeros((2, 1), dtype=torch.int32), torch.ones((2, 1)), torch.zeros((2, 1)), 8
    )
    model = SimpleNamespace(
        options=SimpleNamespace(quant="int4_naive"),
        bytes_per_decode_token=lambda: 100,
        linears=lambda: [("layer", SimpleNamespace(weight=packed))],
    )
    assert run_ablation._weight_bytes_read(model) == 132  # type: ignore[arg-type]


def test_full_perplexity_uses_partial_last_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """All predictions, including those in the last short window, contribute."""
    oracle = SimpleNamespace(wikitext_tokens=torch.zeros(2051, dtype=torch.int64))
    seen = []

    def score(_engine: object, window: torch.Tensor, span: tuple[int, int]) -> torch.Tensor:
        first, end = span
        seen.append((len(window), first, end))
        return torch.zeros((end - first, 2))

    monkeypatch.setattr(run_ablation, "_prefill_logits", score)
    engine = SimpleNamespace(model_config=SimpleNamespace(vocab_size=2))
    assert run_ablation._ppl(engine, oracle, quick=False) == pytest.approx(2.0)  # type: ignore[arg-type]
    assert seen == [(2048, 0, 2047), (3, 0, 2)]


def test_b8_b9_workload_metadata_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch engine flags do not contaminate the comparable workload metadata."""
    requests = [WorkloadRequest([1] * 128, 32)] * 64
    monkeypatch.setattr(run_ablation, "variable_mix", lambda *args, **kwargs: requests)
    a = run_ablation._stage_runs("B8", False, None, {})
    b = run_ablation._stage_runs("B9", False, None, {})
    av = next(
        variant
        for _, variant, flags in a
        if variant["concurrency"] == 8 and flags["max_batch_size"] == 8
    )
    bv = next(variant for _, variant, _ in b if variant["concurrency"] == 8)
    assert _workload_matches({"variant": av}, {"variant": bv})
    assert all(len(reqs) >= 64 for reqs, variant, _ in b if variant["concurrency"] == 64)


def test_result_reports_separate_step_and_wall_throughput(monkeypatch: pytest.MonkeyPatch) -> None:
    """Recorded decode, total, capacity and first-forward fields retain their meanings."""
    rows: list[dict[str, object]] = []
    sample = SimpleNamespace(clock_mhz=1000, power_w=1.0, temp_c=30)
    hardware = SimpleNamespace(gpu_name="gpu", sdpa_decode_kernel="flash", copy_bandwidth_gbs=1.0)
    monkeypatch.setattr(run_ablation, "load_hardware", lambda _: hardware)
    monkeypatch.setattr(run_ablation, "sample_gpu", lambda: sample)
    monkeypatch.setattr(run_ablation, "_driver_version", lambda: "driver")
    monkeypatch.setattr(run_ablation, "write_result", lambda row, _: rows.append(row.to_dict()))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(run_ablation, "track_a_prompt", lambda _: [1] * 128)
    generation = Generation(0, [1, 2, 3], "length", 1, [2, 2], [0, 1, 2])
    kv = SimpleNamespace(
        allocated_slots=0, live_tokens=0, wasted_pct=0, cache_hit_pct=None, num_blocks=0
    )
    result = SimpleNamespace(
        generations=[generation],
        decode_step_indices=[1, 2],
        decode_step_gpu_ms=[1.0, 1.0],
        prefill_step_gpu_ms=[3.0],
        step_gpu_ms=[3.0, 1.0, 1.0],
        kv=kv,
        peak_memory_bytes=0,
        scheduler_ms=[],
        peak_concurrent_requests=1,
    )
    monkeypatch.setattr(run_ablation, "_execute", lambda *args: (result, 2.0))
    model = SimpleNamespace(
        compile_time_s=1.25,
        options=SimpleNamespace(quant="bf16"),
        bytes_per_decode_token=lambda: 1000,
    )
    engine = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(kv_bytes_per_token=1),
        cache=object(),
        pool_free_vram_mb=None,
        generate=lambda *args: None,
    )
    config = replace(EngineConfig.for_stage("A2"), max_batch_size=1, max_seq_len=160)
    gate = GateReport(True, 100, 0, 0, "ok")
    run_ablation._record(
        "A2", config, engine, [WorkloadRequest([1] * 128, 32)], {}, gate, None, None
    )
    row = rows[0]
    assert row["decode_tok_s"] == pytest.approx(1000)
    assert row["total_tok_s"] == pytest.approx(65.5)
    assert row["output_tok_s"] == pytest.approx(1.5)
    assert row["e2e_p99_ms"] == pytest.approx(5.0)
    assert row["first_to_last_p99_ms"] == pytest.approx(4.0)
    assert "compile_time_s" not in row
    assert "first_forward_ms=1250.000" in str(row["notes"])
    assert "max_seq_len=160" in str(row["notes"])
    assert row["sdpa_backend"] == "flash"


def test_capacity_boundary_is_not_a_failed_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capacity limits are recorded without claiming the correctness gate failed."""
    rows = []
    monkeypatch.setattr(run_ablation, "load_hardware", lambda _: SimpleNamespace(gpu_name="gpu"))
    monkeypatch.setattr(run_ablation, "_driver_version", lambda: "driver")
    monkeypatch.setattr(run_ablation, "write_result", lambda row, _: rows.append(row.to_dict()))
    run_ablation._record_status("B9", EngineConfig.for_stage("B9"), {}, True, "capacity", "full")
    assert rows[0]["status"] == "capacity"
    assert "passed_gate" not in rows[0] and "total_tok_s" not in rows[0]


def test_failed_gate_records_no_performance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed correctness gate produces a failure row, never a throughput row."""
    rows = []
    monkeypatch.setattr(
        run_ablation,
        "load_hardware",
        lambda _: SimpleNamespace(gpu_name="gpu", sdpa_decode_kernel="flash"),
    )
    monkeypatch.setattr(run_ablation, "_driver_version", lambda: "driver")
    monkeypatch.setattr(run_ablation, "write_result", lambda row, _: rows.append(row.to_dict()))
    gate = GateReport(False, 50.0, 1.0, 0, "bad logits")
    run_ablation._record_failure("A2", EngineConfig.for_stage("A2"), {}, True, gate, None, None)
    assert rows[0]["passed_gate"] is False
    assert "decode_tok_s" not in rows[0] and "total_tok_s" not in rows[0]


def test_failed_gate_stops_each_track_without_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed stage stops later stages of its track but does not stop the other track."""
    failures: list[str] = []
    monkeypatch.setattr("sys.argv", ["run_ablation", "--all", "--quick"])
    monkeypatch.setattr(run_ablation, "gpu_lock", nullcontext)
    monkeypatch.setattr(run_ablation, "_check_hardware", lambda _: None)
    monkeypatch.setattr(run_ablation, "load_oracle", lambda _: SimpleNamespace(prompts=[[1]]))
    monkeypatch.setattr(run_ablation, "resolve_model_dir", lambda _: Path("snapshot"))
    monkeypatch.setattr(run_ablation, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(
        run_ablation, "_stage_runs", lambda *a: [([WorkloadRequest([1], 2)], {}, {})]
    )
    monkeypatch.setattr(run_ablation, "LLMEngine", lambda *a, **kw: SimpleNamespace(model=object()))
    monkeypatch.setattr(
        run_ablation, "_lossless_gate", lambda *a: GateReport(False, 0, 0, 0, "failed")
    )
    monkeypatch.setattr(run_ablation, "_record_failure", lambda stage, *a: failures.append(stage))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert run_ablation.main() == 1
    assert failures == ["A0", "B8"]


def test_cumulative_gate_model_is_released_between_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A correctness-check model cannot accumulate GPU allocations across workload lengths."""
    created: list[dict[str, object]] = []
    matrix_configs = [
        replace(EngineConfig.for_stage("A7"), max_seq_len=160),
        replace(EngineConfig.for_stage("A7"), max_seq_len=4096),
    ]
    original_configure = run_ablation._configure

    def configure(stage: str, overrides: dict[str, object], **defaults: object):
        if matrix_configs:
            return matrix_configs.pop(0)
        return original_configure(stage, overrides, **defaults)

    class Engine:
        def __init__(self, _config: object, _eos: object, **kwargs: object) -> None:
            if "model" not in kwargs:
                created.append(kwargs)
            self.model = object()

        def generate(self, *_args: object, **_kwargs: object) -> object:
            return SimpleNamespace()

    monkeypatch.setattr("sys.argv", ["run_ablation", "--stage", "A7", "--quick"])
    monkeypatch.setattr(run_ablation, "gpu_lock", nullcontext)
    monkeypatch.setattr(run_ablation, "_check_hardware", lambda _: None)
    monkeypatch.setattr(
        run_ablation, "load_oracle", lambda _: SimpleNamespace(prompts=[[1] * 3000])
    )
    monkeypatch.setattr(run_ablation, "resolve_model_dir", lambda _: Path("snapshot"))
    monkeypatch.setattr(run_ablation, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(run_ablation, "LLMEngine", Engine)
    monkeypatch.setattr(run_ablation, "_check_capacity", lambda *args: None)
    monkeypatch.setattr(run_ablation, "_configure", configure)
    monkeypatch.setattr(run_ablation, "_baseline_ppl", lambda *args: 1.0)
    monkeypatch.setattr(
        run_ablation,
        "_lossy_gate",
        lambda *_: (GateReport(True, 100, 0, 0, "ok"), 1.0, 0.0),
    )
    monkeypatch.setattr(
        run_ablation,
        "_compare_generated",
        lambda _a, _b, gate: GateReport(True, 100, 0, 0, gate.detail),
    )
    monkeypatch.setattr(run_ablation, "_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        run_ablation,
        "run_matrix",
        lambda _: [SimpleNamespace(flags={}, cumulative=True)],
    )
    monkeypatch.setattr(
        run_ablation,
        "_stage_runs",
        lambda *args: [
            ([WorkloadRequest([1] * 128, 32)], {}, {}),
            ([WorkloadRequest([1] * 1024, 32)], {}, {}),
        ],
    )
    assert run_ablation.main() == 0
    assert len(created) == 2
    assert len({kwargs["num_blocks"] for kwargs in created}) == 2


def test_unsupported_fp8_is_a_result_not_a_failed_track(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unsupported FP8 probe records a boundary without running the engine."""
    statuses = []
    monkeypatch.setattr("sys.argv", ["run_ablation", "--stage", "A6c", "--quick"])
    monkeypatch.setattr(run_ablation, "gpu_lock", nullcontext)
    monkeypatch.setattr(run_ablation, "_check_hardware", lambda _: None)
    monkeypatch.setattr(run_ablation, "load_oracle", lambda _: SimpleNamespace(prompts=[[1]]))
    monkeypatch.setattr(
        run_ablation, "load_hardware", lambda _: SimpleNamespace(scaled_mm_supported=False)
    )
    monkeypatch.setattr(run_ablation, "resolve_model_dir", lambda _: Path("snapshot"))
    monkeypatch.setattr(run_ablation, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(
        run_ablation, "_stage_runs", lambda *args: [([WorkloadRequest([1], 2)], {}, {})]
    )
    monkeypatch.setattr(
        run_ablation, "run_matrix", lambda _: [SimpleNamespace(flags={}, cumulative=True)]
    )
    monkeypatch.setattr(run_ablation, "_record_status", lambda *args: statuses.append(args[4]))
    assert run_ablation.main() == 0
    assert statuses == ["unsupported"]


def test_quality_is_reused_across_workload_only_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing prompt length does not rerun identical WikiText quality evaluation."""
    evaluated = []
    gate = GateReport(True, 90, 0, 0, "quality")

    class Engine:
        """Supply independent model objects while avoiding actual GPU work."""

        def __init__(self, _config: object, _eos: object, **_kwargs: object) -> None:
            self.model = object()

        def generate(self, *_args: object, **_kwargs: object) -> object:
            return SimpleNamespace()

    monkeypatch.setattr("sys.argv", ["run_ablation", "--stage", "A6", "--quick"])
    monkeypatch.setattr(run_ablation, "gpu_lock", nullcontext)
    monkeypatch.setattr(run_ablation, "_check_hardware", lambda _: None)
    monkeypatch.setattr(run_ablation, "load_oracle", lambda _: SimpleNamespace(prompts=[[1]]))
    monkeypatch.setattr(run_ablation, "resolve_model_dir", lambda _: Path("snapshot"))
    monkeypatch.setattr(run_ablation, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(run_ablation, "_baseline_ppl", lambda *args: 1.0)
    monkeypatch.setattr(run_ablation, "LLMEngine", Engine)
    monkeypatch.setattr(run_ablation, "_check_capacity", lambda *args: None)
    monkeypatch.setattr(
        run_ablation, "_lossy_gate", lambda *args: (evaluated.append(1) or gate, 1.0, 0.0)
    )
    monkeypatch.setattr(run_ablation, "_compare_generated", lambda _a, _b, value: value)
    monkeypatch.setattr(run_ablation, "_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        run_ablation, "run_matrix", lambda _: [SimpleNamespace(flags={}, cumulative=True)]
    )
    monkeypatch.setattr(
        run_ablation,
        "_stage_runs",
        lambda *args: [
            ([WorkloadRequest([1] * 128, 32)], {}, {}),
            ([WorkloadRequest([1] * 1024, 32)], {}, {}),
        ],
    )
    assert run_ablation.main() == 0
    assert evaluated == [1]


def test_speculative_bf16_gate_uses_oracle_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speculation matching its own target is insufficient when it fails the oracle."""
    result = SimpleNamespace(
        generations=[Generation(0, [1], "length", 0, [])], step_logits={0: torch.zeros((1, 2))}
    )
    decoder = SimpleNamespace(
        config=SimpleNamespace(quant="bf16"), generate=lambda *a, **kw: result
    )
    oracle = SimpleNamespace(prompts=[[0]])
    monkeypatch.setattr(
        run_ablation,
        "check_lossless",
        lambda tokens, logits, ref: GateReport(False, 0, 1, 0, "oracle mismatch"),
    )
    assert not run_ablation._spec_gate(decoder, oracle, [[1]]).passed  # type: ignore[arg-type]


def test_timed_configuration_rejects_large_margin_divergence() -> None:
    """Shared weights do not excuse a timed execution path that changes a clear decision."""
    gate = GateReport(True, 100, 0, 0, "ok")
    generation = Generation(0, [0], "length", 0, [])
    ref = SimpleNamespace(generations=[generation], step_logits={0: torch.tensor([[4.0, 0.0]])})
    other = SimpleNamespace(
        generations=[Generation(0, [1], "length", 0, [])],
        step_logits={0: torch.tensor([[3.9, 0.1]])},
    )
    assert not run_ablation._compare_generated(ref, other, gate).passed  # type: ignore[arg-type]


def test_timed_gate_reports_near_ties_and_rejects_nonfinite_logits() -> None:
    """A tolerated divergence is recorded and NaNs fail even with equal tokens."""
    gate = GateReport(True, 100, 0, 0, "oracle")
    ref = SimpleNamespace(
        generations=[Generation(0, [0, 1], "length", 0, [])],
        step_logits={0: torch.tensor([[1.0, 0.9], [0.0, 2.0]])},
    )
    actual = SimpleNamespace(
        generations=[Generation(0, [1, 1], "length", 0, [])],
        step_logits={0: torch.tensor([[0.8, 1.0], [0.0, 2.0]])},
    )
    report = run_ablation._compare_generated(ref, actual, gate)  # type: ignore[arg-type]
    assert report.passed and report.exact_match_pct == 50 and report.near_ties == 1
    actual.generations[0].token_ids[0] = 0
    actual.step_logits[0][0, 0] = float("nan")
    assert not run_ablation._compare_generated(ref, actual, gate).passed  # type: ignore[arg-type]


def test_non_sdpa_failure_does_not_claim_sdpa_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """An eager result does not claim the hardware probe's SDPA kernel."""
    rows = []
    monkeypatch.setattr(
        run_ablation,
        "load_hardware",
        lambda _: SimpleNamespace(gpu_name="gpu", sdpa_decode_kernel="flash"),
    )
    monkeypatch.setattr(run_ablation, "_driver_version", lambda: "driver")
    monkeypatch.setattr(run_ablation, "write_result", lambda row, _: rows.append(row.to_dict()))
    run_ablation._record_failure(
        "A1", EngineConfig.for_stage("A1"), {}, True, GateReport(False, 0, 0, 0, "fail"), None, None
    )
    assert "sdpa_backend" not in rows[0]


def test_speculative_runs_share_weights_and_compare_identical_workloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The baseline and speculation use the same workload and prebuilt packed models."""
    model, draft = object(), object()
    snapshots: list[str] = []
    engines: list[tuple[object, dict[str, object]]] = []
    decoders: list[tuple[object, dict[str, object]]] = []
    records: list[tuple[str, object, dict[str, object], object]] = []
    written: list[object] = []
    requests = [WorkloadRequest([1] * 128, 32)]
    variant: dict[str, object] = {"domain": "code", "spec_k": 4, "temperature": 1.0}
    gate = GateReport(True, 100, 0, 0, "ok")

    class Engine:
        """Expose a stable target model to the benchmark."""

        def __init__(self, config: object, _eos: object, **kwargs: object) -> None:
            self.model = model
            engines.append((config, kwargs))

        def generate(self, *_args: object, **_kwargs: object) -> object:
            return SimpleNamespace(generations=[Generation(0, [1], "length", 0, [])])

    class Decoder:
        """Expose a stable draft model across decoder instances."""

        def __init__(self, config: object, _eos: object, **kwargs: object) -> None:
            self.draft_model = draft
            decoders.append((config, kwargs))

        def generate(self, *_args: object, **_kwargs: object) -> object:
            return SimpleNamespace()

    def snapshot(model_id: str) -> Path:
        snapshots.append(model_id)
        return Path(model_id)

    def record(
        stage: str,
        _config: object,
        engine: object,
        reqs: object,
        metadata: dict[str, object],
        *_args: object,
        **_kwargs: object,
    ) -> object:
        records.append((stage, reqs, metadata, engine))
        return SimpleNamespace(passed_gate=True, exact_match_pct=75.0, notes="baseline")

    monkeypatch.setattr("sys.argv", ["run_ablation", "--stage", "A12", "--quick"])
    monkeypatch.setattr(run_ablation, "gpu_lock", nullcontext)
    monkeypatch.setattr(run_ablation, "_check_hardware", lambda _: None)
    monkeypatch.setattr(run_ablation, "_check_capacity", lambda *args: None)
    monkeypatch.setattr(run_ablation, "_baseline_ppl", lambda *args: 1.0)
    monkeypatch.setattr(
        run_ablation,
        "_lossy_gate",
        lambda *args: (GateReport(True, 75.0, 0, 0, "target"), 1.0, 0.0),
    )
    monkeypatch.setattr(run_ablation, "load_oracle", lambda _: SimpleNamespace(prompts=[[1] * 200]))
    monkeypatch.setattr(run_ablation, "resolve_model_dir", snapshot)
    monkeypatch.setattr(run_ablation, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(
        run_ablation, "_stage_runs", lambda *args: [(requests, variant, {"spec_k": 4})]
    )
    monkeypatch.setattr(
        run_ablation, "run_matrix", lambda _: [SimpleNamespace(flags={}, cumulative=True)]
    )
    monkeypatch.setattr(run_ablation, "LLMEngine", Engine)
    monkeypatch.setattr(run_ablation, "SpeculativeDecoder", Decoder)
    monkeypatch.setattr(run_ablation, "_spec_gate", lambda *args: gate)
    monkeypatch.setattr(run_ablation, "_compare_generated", lambda _ref, _actual, value: value)
    monkeypatch.setattr(run_ablation, "_record", record)
    monkeypatch.setattr(run_ablation, "write_result", lambda row, _: written.append(row))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    assert run_ablation.main() == 0
    assert [row[0] for row in records] == ["A6p", "A12"]
    assert all(row[1] is requests for row in records)
    assert records[0][2] == variant
    assert records[1][2]["spec_agreement_pct"] == 100
    assert len(snapshots) == 2 and len(set(snapshots)) == 2
    assert engines[1][1]["model"] is model
    assert all(kwargs["model"] is model for _, kwargs in decoders)
    assert all(kwargs["draft_model"] is draft for _, kwargs in decoders[1:])
    assert engines[0][0].max_seq_len == 2048  # type: ignore[attr-defined]
    assert engines[1][0].max_seq_len == 160  # type: ignore[attr-defined]
    assert len(written) == 1 and written[0].passed_gate  # type: ignore[attr-defined]
    assert written[0].exact_match_pct == 75.0  # type: ignore[attr-defined]


def test_hardware_mismatch_refuses_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    """A record from another device cannot label the active GPU's measurements."""
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "actual")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=8)
    )
    monkeypatch.setattr(
        run_ablation,
        "load_hardware",
        lambda _: SimpleNamespace(gpu_name="other", gpu_memory_bytes=8),
    )
    with pytest.raises(ValueError, match="--refresh-hardware"):
        run_ablation._check_hardware(False)


def test_batched_gate_detects_one_wrong_sequence() -> None:
    """An incorrect batch row must fail even when the first three rows match."""
    gate = GateReport(True, 100, 0, 0, "oracle")
    refs = [Generation(i, [0], "length", 0, []) for i in range(4)]
    actual = [*refs[:3], Generation(3, [1], "length", 0, [])]
    ref = SimpleNamespace(
        generations=refs, step_logits={i: torch.tensor([[4.0, 0.0]]) for i in range(4)}
    )
    out = SimpleNamespace(
        generations=actual, step_logits={i: torch.tensor([[3.9, 0.1]]) for i in range(4)}
    )
    report = run_ablation._compare_generated(ref, out, gate)  # type: ignore[arg-type]
    assert not report.passed and report.exact_match_pct == 75


def test_timed_batch_is_checked_against_single_requests() -> None:
    """A wrong batched row cannot pass merely because single requests work."""

    class Engine:
        """Produce a clear-margin error only when four requests run together."""

        config = replace(EngineConfig.for_stage("B10"), max_batch_size=4)

        def generate(
            self, prompts: list[list[int]], _params: object, **_kwargs: object
        ) -> RunResult:
            generations = [
                Generation(i, [1 if len(prompts) == 4 and i == 3 else 0], "length", 0, [])
                for i in range(len(prompts))
            ]
            logits = {i: torch.tensor([[3.9, 0.1]]) for i in range(len(prompts))}
            return RunResult(
                generations, [], [], 0, KvStats(0, 0, 0, 0, None), 0, step_logits=logits
            )

    requests = [WorkloadRequest([index], 1) for index in range(4)]
    report = run_ablation._batch_timed_gate(Engine(), requests, GateReport(True, 100, 0, 0, "ok"))  # type: ignore[arg-type]
    assert not report.passed and report.exact_match_pct == 75.0


def test_profiler_captures_draft_and_target_after_prefill() -> None:
    """A speculative trace includes the complete warmed verification round."""
    events: list[str] = []

    class Profiler:
        """Record the trace boundaries."""

        def __enter__(self) -> None:
            events.append("start")

        def __exit__(self, *_args: object) -> None:
            events.append("end")

    class Decoder:
        """Expose prefill and verification calls without using a GPU."""

        def __init__(self) -> None:
            self.model = object()
            self.draft = object()

        def _forward(self, model: object) -> None:
            events.append("target" if model is self.model else "draft")

        def generate(self, *_args: object) -> None:
            self._forward(self.model)
            self._forward(self.draft)
            self._forward(self.draft)
            self._forward(self.draft)
            self._forward(self.model)

    decoder = Decoder()
    profile_step._profile_speculative(decoder, [1], Profiler())  # type: ignore[arg-type]
    start = events.index("start")
    end = events.index("end")
    assert events[start + 1 : end] == ["draft", "draft", "target"]
