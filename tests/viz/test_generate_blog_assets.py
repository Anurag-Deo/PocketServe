"""Integration tests for generated blog assets."""

import json
import subprocess
import sys
from pathlib import Path

FIGURES = (
    "fig01_track_a_ladder",
    "fig02_profiler_traces",
    "fig03_per_operation",
    "fig04_speed_quality",
    "fig05_vram_packing",
    "fig06_throughput_latency",
    "fig07_itl_timeline",
    "fig08_prefix_cache",
    "fig09_speculative_decoding",
    "fig10_architecture",
)


def _write_lines(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_every_figure_and_table_is_written(tmp_path: Path) -> None:
    """Every available source generates a named SVG, PNG, and table."""
    hardware = {
        "gpu_name": "Test GPU",
        "copy_bandwidth_gbs": 200.0,
        "bf16_tflops": 20.0,
        "fp8_tflops": 40.0,
        "scaled_mm_supported": True,
        "sdpa_backends": ["flash"],
        "sdpa_default_kernel": "flash",
        "triton_version": "3.9",
        "bf16_weight_bytes": 4000000000,
        "int4_weight_bytes": 1500000000,
        "roofline_bf16_tok_s": 50.0,
        "roofline_int4_tok_s": 133.0,
    }
    (tmp_path / "hardware.json").write_text(json.dumps(hardware), encoding="utf-8")
    common: dict[str, object] = {
        "config_flags": {"block_size": 16},
        "cumulative": True,
        "run_id": "test",
        "timestamp": "2026-12-12",
        "gpu_name": "Test GPU",
        "driver_version": "1",
        "torch_version": "2",
        "triton_version": "3",
        "passed_gate": True,
        "prompt_len": 1024,
        "gen_len": 256,
        "batch_size": 8,
        "num_requests": 8,
        "decode_tok_s": 100.0,
        "total_tok_s": 120.0,
        "ttft_ms": 20.0,
        "itl_p99_ms": 12.0,
        "e2e_p99_ms": 100.0,
        "peak_vram_mb": 5000.0,
        "wasted_kv_pct": 10.0,
        "wikitext_ppl": 10.0,
        "num_kv_blocks": 100,
        "weights_mb": 3000.0,
        "kv_cache_mb": 1800.0,
        "kv_live_mb": 1500.0,
        "prefix_cache_hit_pct": 50.0,
        "itl_timeline_ms": [10.0, 11.0],
    }
    a_ids = (
        "A0",
        "A1",
        "A2",
        "A3",
        "A4",
        "A5A",
        "A5B",
        "A5C",
        "A5",
        "A6n",
        "A6",
        "A6c",
        "A7",
        "A6p",
        "A12",
    )
    b_ids = ("B8", "B9", "B10", "B11a", "B11b", "BMAX")
    _write_lines(
        tmp_path / "track_a.jsonl",
        [
            {
                **common,
                "stage_id": stage,
                "track": "A",
                "decode_tok_s": 50.0 if stage == "A6n" else 80.0 if stage == "A12" else 100.0,
                "variant": {"spec_k": 4, "domain": "code"},
            }
            for stage in a_ids
        ],
    )
    _write_lines(
        tmp_path / "track_b.jsonl",
        [
            {**common, "stage_id": stage, "track": "B", "variant": {"concurrency": 16}}
            for stage in b_ids
        ],
    )
    _write_lines(
        tmp_path / "microbench.jsonl",
        [
            {
                "op": op,
                "gpu_name": "Test GPU",
                "impl": impl,
                "num_tokens": 1,
                "us_p50": 12.0 if impl == "triton" else 10.0,
                "us_p99": 12.0,
                "run_id": "test",
                "timestamp": "2026-12-12",
            }
            for op in ("rmsnorm", "qknorm_rope", "swiglu")
            for impl in ("eager", "compile", "triton")
        ],
    )
    traces = tmp_path / "traces"
    traces.mkdir()
    for stage in ("A1", "A4"):
        (traces / f"{stage}.json").write_text(
            json.dumps(
                {
                    "traceEvents": [
                        {"name": "kernel", "ph": "X", "ts": 100, "dur": 20, "pid": 1, "tid": 1}
                    ]
                }
            ),
            encoding="utf-8",
        )

    subprocess.run(
        [sys.executable, "viz/generate_blog_assets.py", "--results-dir", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    for name in FIGURES:
        for extension in ("svg", "png"):
            assert (tmp_path / "figures" / f"{name}.{extension}").stat().st_size > 0
    for name in ("track_a.md", "track_b.md", "what_failed.md"):
        assert (tmp_path / "tables" / name).stat().st_size > 0
    assert "A12" in (tmp_path / "tables" / "track_a.md").read_text(encoding="utf-8")
    failures = (tmp_path / "tables" / "what_failed.md").read_text(encoding="utf-8")
    assert "A6n" in failures and "Slower than A5" in failures
    assert "A12" in failures and "Slower than A6p" in failures
    assert "Triton slower than Inductor" in failures
    ladder = (tmp_path / "figures" / "fig01_track_a_ladder.svg").read_text(encoding="utf-8")
    assert "BF16 roofline" in ladder and "INT4 roofline" in ladder
    concurrency = (tmp_path / "figures" / "fig06_throughput_latency.svg").read_text(
        encoding="utf-8"
    )
    assert "B10 (concurrency)" in concurrency
    assert "end-to-end" in concurrency


def test_baseline_requires_matching_domain_flags_and_median() -> None:
    from viz.generate_blog_assets import _baseline

    common = {
        "gpu_name": "GPU",
        "prompt_len": 128,
        "gen_len": 256,
        "batch_size": 1,
        "cumulative": True,
        "variant": {"domain": "code", "temperature": 0.0},
        "config_flags": {"spec_decode": False, "quant": "bf16", "compile": "inductor"},
    }
    row = {
        **common,
        "stage_id": "A12",
        "config_flags": {**common["config_flags"], "spec_decode": True},
    }
    rows = [
        {**common, "stage_id": "A6p", "decode_tok_s": 10.0},
        {**common, "stage_id": "A6p", "decode_tok_s": 30.0},
        {**common, "stage_id": "A6p", "decode_tok_s": 100.0, "cumulative": False},
        {
            **common,
            "stage_id": "A6p",
            "decode_tok_s": 100.0,
            "variant": {"domain": "creative", "temperature": 0.0},
        },
        {
            **common,
            "stage_id": "A6p",
            "decode_tok_s": 100.0,
            "config_flags": {**common["config_flags"], "compile": "none"},
        },
    ]
    baseline = _baseline(row, rows, "A6p")
    assert baseline is not None and baseline["decode_tok_s"] == 20.0
    assert _baseline(row, rows[2:], "A6p") is None


def test_failures_reports_slower_ladder_stage_and_unavailable_baseline() -> None:
    from viz.generate_blog_assets import table_failures

    common = {
        "gpu_name": "GPU",
        "prompt_len": 128,
        "gen_len": 256,
        "batch_size": 1,
        "cumulative": True,
        "config_flags": {"compile": "none"},
        "passed_gate": True,
    }
    rows = [
        {**common, "stage_id": "A2", "decode_tok_s": 100.0},
        {**common, "stage_id": "A3", "decode_tok_s": 80.0, "config_flags": {"compile": "inductor"}},
        {
            **common,
            "stage_id": "A12",
            "decode_tok_s": 80.0,
            "variant": {"domain": "code", "spec_k": 4},
        },
    ]
    output = table_failures(rows, [], [], {})
    assert "Slower than A2" in output
    assert "unavailable" in output.lower()


def test_int4_kv_stage_compares_against_matching_int4_baseline() -> None:
    from viz.generate_blog_assets import table_failures

    common = {
        "gpu_name": "GPU",
        "cumulative": True,
        "decode_tok_s": 100.0,
        "config_flags": {
            "quant": "int4_triton",
            "kv_cache": "static",
            "attn_backend": "sdpa",
            "kv_dtype": "bf16",
        },
    }
    rows = [
        {**common, "stage_id": "A6"},
        {
            **common,
            "stage_id": "A7",
            "decode_tok_s": 80.0,
            "config_flags": {
                **common["config_flags"],
                "kv_cache": "paged",
                "attn_backend": "triton",
                "kv_dtype": "fp8",
            },
        },
    ]
    assert "Slower than A6" in table_failures(rows, [], [], {})


def test_microbenchmark_figure_excludes_other_gpus() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_operations

    rows = [
        {"gpu_name": "GPU A", "op": "rmsnorm", "impl": "triton", "num_tokens": 1, "us_p50": 1.0},
        {"gpu_name": "GPU B", "op": "swiglu", "impl": "triton", "num_tokens": 1, "us_p50": 99.0},
    ]
    fig = figure_operations(rows, "GPU A")
    assert fig is not None
    assert [label.get_text() for label in fig.axes[0].get_xticklabels()] == ["rmsnorm\n1 tokens"]
    plt.close(fig)


def test_tables_exclude_other_gpus(tmp_path: Path) -> None:
    from viz.generate_blog_assets import generate_assets

    (tmp_path / "hardware.json").write_text(json.dumps({"gpu_name": "GPU A"}))
    _write_lines(
        tmp_path / "track_a.jsonl",
        [
            {"gpu_name": "GPU A", "stage_id": "A2"},
            {"gpu_name": "GPU B", "stage_id": "A3"},
        ],
    )
    generate_assets(tmp_path)
    table = (tmp_path / "tables" / "track_a.md").read_text()
    assert "GPU A" in table and "GPU B" not in table


def test_missing_sources_are_reported(tmp_path: Path) -> None:
    """A missing trace and other missing measurements are reported rather than invented."""
    (tmp_path / "hardware.json").write_text(json.dumps({"gpu_name": "Test GPU"}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "viz/generate_blog_assets.py", "--results-dir", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "fig02_profiler_traces" in result.stdout
    assert not (tmp_path / "figures" / "fig02_profiler_traces.svg").exists()
