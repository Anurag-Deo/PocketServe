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
