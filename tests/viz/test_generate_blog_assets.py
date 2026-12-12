"""Integration tests for generated blog assets."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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
        "wikitext_ppl_scope": "full_stream",
        "max_concurrent_requests": 8,
        "num_kv_blocks": 100,
        "weights_mb": 3000.0,
        "kv_cache_mb": 1800.0,
        "kv_live_mb": 1500.0,
        "prefix_cache_hit_pct": 50.0,
        "itl_timeline_ms": [[80, 10.0], [81, 11.0]],
        "arrival_step": 80,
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
        ]
        + [
            {
                **common,
                "stage_id": "B11a",
                "track": "B",
                "variant": {"workload": "shared_prefix"},
            }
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
    assert "B10" in concurrency and "Observed peak concurrent requests" in concurrency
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
    assert _baseline(row, rows[3:], "A6p") is None


def test_outcome_metadata_does_not_break_baseline_or_repeat_matching() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import _baseline, figure_speculation

    config = {"quant": "bf16", "spec_decode": False}
    workload = {"domain": "code", "temperature": 0.0}
    baseline = {
        "stage_id": "A6p",
        "cumulative": True,
        "config_flags": config,
        "variant": {**workload, "oracle_exact_match_pct": 100.0, "oracle_near_ties": 0},
        "decode_tok_s": 10.0,
    }
    row = {
        "stage_id": "A12",
        "cumulative": True,
        "config_flags": {**config, "spec_decode": True, "spec_k": 4},
        "variant": {
            **workload,
            "spec_k": 4,
            "oracle_exact_match_pct": 99.0,
            "oracle_near_ties": 1,
            "spec_agreement_pct": 100.0,
        },
        "decode_tok_s": 20.0,
    }
    repeat = {**row, "variant": {**row["variant"], "oracle_near_ties": 2}, "decode_tok_s": 40.0}
    assert _baseline(row, [baseline], "A6p") is not None
    fig = figure_speculation([baseline, row, repeat], "GPU")
    assert fig is not None
    matrix = fig.axes[0].images[0].get_array()
    assert matrix is not None
    assert matrix[0, 0] == 3.0
    plt.close(fig)


def test_isolated_baseline_uses_matching_control_configuration() -> None:
    from viz.generate_blog_assets import table_track_a

    common = {"gpu_name": "GPU", "track": "A", "prompt_len": 128, "batch_size": 1}
    rows = [
        {
            **common,
            "stage_id": "A2",
            "cumulative": True,
            "config_flags": {"compile": "none"},
            "decode_tok_s": 100.0,
        },
        {
            **common,
            "stage_id": "A3",
            "cumulative": False,
            "config_flags": {"compile": "inductor"},
            "decode_tok_s": 80.0,
        },
    ]
    assert "0.80" in table_track_a(rows)
    assert "unavailable" in table_track_a(rows[1:])


@pytest.mark.parametrize("stage", ["B8", "B9", "BMAX"])
def test_concurrency_uses_observed_peak_and_separates_configurations(stage: str) -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_concurrency

    common = {
        "stage_id": stage,
        "cumulative": True,
        "config_flags": {"scheduler": "static"},
        "e2e_p99_ms": 10.0,
    }
    rows = [
        {
            **common,
            "batch_size": 4,
            "variant": {"concurrency": 16},
            "max_concurrent_requests": 3,
            "total_tok_s": 10.0,
        },
        {
            **common,
            "batch_size": 4,
            "variant": {"concurrency": 16},
            "max_concurrent_requests": 5,
            "total_tok_s": 20.0,
        },
        {
            **common,
            "batch_size": 8,
            "variant": {"concurrency": 16},
            "max_concurrent_requests": 7,
            "total_tok_s": 30.0,
        },
        {
            **common,
            "batch_size": 8,
            "variant": {"workload": "shared_prefix"},
            "max_concurrent_requests": 8,
            "total_tok_s": 999.0,
        },
        {**common, "batch_size": 8, "variant": {"workload": "interruption"}, "total_tok_s": 999.0},
    ]
    fig = figure_concurrency(rows, "GPU")
    assert fig is not None
    lines = fig.axes[0].lines
    assert len(lines) == 2
    assert sorted(
        (np.asarray(line.get_xdata()).tolist(), np.asarray(line.get_ydata()).tolist())
        for line in lines
    ) == [
        ([4.0], [15.0]),
        ([7.0], [30.0]),
    ]
    assert any("batch 4" in str(line.get_label()) for line in lines)
    plt.close(fig)


def test_concurrency_connects_continuous_caps_without_merging_other_flags() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_concurrency

    common = {"stage_id": "B10", "cumulative": True, "num_requests": 64}
    rows = [
        {
            **common,
            "batch_size": cap,
            "config_flags": {"scheduler": "continuous", "max_batch_size": cap, "quant": quant},
            "variant": {"concurrency": cap},
            "max_concurrent_requests": peak,
            "total_tok_s": rate,
        }
        for cap, peak, rate, quant in (
            (4, 3, 10.0, "bf16"),
            (4, 5, 20.0, "bf16"),
            (8, 7, 30.0, "bf16"),
            (8, 6, 40.0, "int4"),
        )
    ]
    fig = figure_concurrency(rows, "GPU")
    assert fig is not None
    assert sorted(
        (np.asarray(line.get_xdata()).tolist(), np.asarray(line.get_ydata()).tolist())
        for line in fig.axes[0].lines
    ) == [([4.0, 7.0], [15.0, 30.0]), ([6.0], [40.0])]
    plt.close(fig)


def test_concurrency_includes_labeled_vllm_reference_only_with_observed_peak() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_concurrency

    common = {
        "stage_id": "REF-vllm",
        "cumulative": False,
        "config_flags": {"vllm_version": "0.1", "model": "test"},
        "num_requests": 64,
    }
    rows = [
        {
            **common,
            "variant": {"workload": "variable", "reference_for": "BMAX", "concurrency": 4},
            "max_concurrent_requests": 3,
            "total_tok_s": 10.0,
        },
        {
            **common,
            "variant": {"workload": "variable", "reference_for": "BMAX", "concurrency": 8},
            "max_concurrent_requests": 7,
            "total_tok_s": 20.0,
        },
        {
            **common,
            "variant": {"workload": "variable", "reference_for": "BMAX", "concurrency": 16},
            "total_tok_s": 999.0,
        },
    ]
    fig = figure_concurrency(rows, "GPU")
    assert fig is not None
    (line,) = fig.axes[0].lines
    assert np.asarray(line.get_xdata()).tolist() == [3.0, 7.0]
    assert np.asarray(line.get_ydata()).tolist() == [10.0, 20.0]
    assert "vllm" in str(line.get_label()).lower()
    assert "isolated" not in str(line.get_label()).lower()
    plt.close(fig)


def test_timeline_uses_recorded_steps_and_arrival() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_itl

    fig = figure_itl(
        [{"stage_id": "B11b", "itl_timeline_ms": [[79, 1.0], [81, 9.0]], "arrival_step": 80}],
        "GPU",
    )
    assert fig is not None
    assert np.asarray(fig.axes[0].lines[0].get_xdata()).tolist() == [79, 81]
    assert np.asarray(fig.axes[0].lines[1].get_xdata()).tolist() == [80, 80]
    plt.close(fig)


def test_quality_and_prefix_require_matching_workload_scope() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_prefix, figure_speed_quality

    quality = {"stage_id": "A6", "decode_tok_s": 20.0, "wikitext_ppl": 9.0}
    assert (
        figure_speed_quality([{**quality, "wikitext_ppl_scope": "quick_32_windows"}], "GPU") is None
    )
    fig = figure_speed_quality([{**quality, "wikitext_ppl_scope": "full_stream"}], "GPU")
    assert fig is not None
    plt.close(fig)
    prefix = {"stage_id": "B11a", "prefix_cache_hit_pct": 20.0, "ttft_ms": 10.0}
    assert figure_prefix([{**prefix, "variant": {"concurrency": 8}}], "GPU") is None
    fig = figure_prefix([{**prefix, "variant": {"workload": "shared_prefix"}}], "GPU")
    assert fig is not None
    plt.close(fig)


def test_speculation_heatmap_shows_measured_domain_lookahead_cells() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_speculation

    rows = []
    for domain, k, speeds in (("code", 2, (10.0, 30.0)), ("qa", 4, (5.0,))):
        variant = {"domain": domain, "temperature": 0.0}
        rows.append(
            {
                "stage_id": "A6p",
                "cumulative": True,
                "config_flags": {"quant": "bf16", "spec_decode": False},
                "variant": variant,
                "decode_tok_s": 10.0,
            }
        )
        for speed in speeds:
            rows.append(
                {
                    "stage_id": "A12",
                    "cumulative": True,
                    "config_flags": {"quant": "bf16", "spec_decode": True, "spec_k": k},
                    "variant": {**variant, "spec_k": k},
                    "decode_tok_s": speed,
                }
            )
    rows.append(
        {
            "stage_id": "A12",
            "cumulative": True,
            "config_flags": {"quant": "bf16", "spec_decode": True, "spec_k": 8},
            "variant": {"domain": "creative", "temperature": 0.0, "spec_k": 8},
            "decode_tok_s": 90.0,
        }
    )
    for invalid_k in (True, 2.5):
        rows.append(
            {
                **rows[-1],
                "config_flags": {"quant": "bf16", "spec_decode": True, "spec_k": invalid_k},
                "variant": {"domain": "creative", "temperature": 0.0, "spec_k": invalid_k},
            }
        )
    fig = figure_speculation(rows, "GPU")
    assert fig is not None
    ax = fig.axes[0]
    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["code", "qa", "creative"]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["2", "4", "8"]
    matrix = ax.images[0].get_array()
    assert matrix is not None
    assert matrix[0, 0] == 2.0
    assert matrix[1, 1] == 0.5
    assert np.ma.is_masked(matrix[0, 1])
    assert np.ma.is_masked(matrix[1, 0])
    assert np.ma.is_masked(matrix[2, 0])
    assert np.ma.is_masked(matrix[2, 1])
    assert np.ma.is_masked(matrix[2, 2])
    annotations = {text.get_text() for text in ax.texts}
    assert {"2.00\u00d7", "0.50\u00d7", "—"} <= annotations
    assert np.asarray(ax.images[0].norm(np.array([1.0])))[0] == 0.5
    plt.close(fig)


def test_speculation_keeps_distinct_facets_and_aggregates_repeats() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_speculation

    rows = []
    for quant, temperature, cumulative in (("bf16", 0.0, True), ("int4_triton", 1.0, False)):
        config = {"quant": quant, "spec_decode": False}
        variant = {"domain": "code", "temperature": temperature}
        rows.append(
            {
                "stage_id": "A6p",
                "cumulative": cumulative,
                "config_flags": config,
                "variant": variant,
                "decode_tok_s": 10.0,
            }
        )
        for k in (2, 4):
            for speed in (20.0, 40.0) if cumulative else (40.0, 60.0):
                rows.append(
                    {
                        "stage_id": "A12",
                        "cumulative": cumulative,
                        "config_flags": {**config, "spec_decode": True, "spec_k": k},
                        "variant": {**variant, "spec_k": k},
                        "decode_tok_s": speed,
                    }
                )
    fig = figure_speculation(rows, "GPU")
    assert fig is not None
    axes = [ax for ax in fig.axes if ax.images]
    assert len(axes) == 2
    bf16 = next(ax for ax in axes if "bf16" in ax.get_title(loc="left"))
    int4 = next(ax for ax in axes if "int4_triton" in ax.get_title(loc="left"))
    assert "0.0" in bf16.get_title(loc="left")
    assert "isolated" in int4.get_title(loc="left")
    bf16_matrix = bf16.images[0].get_array()
    int4_matrix = int4.images[0].get_array()
    assert bf16_matrix is not None and int4_matrix is not None
    assert bf16_matrix[0].tolist() == [3.0, 3.0]
    assert int4_matrix[0].tolist() == [5.0, 5.0]
    assert bf16.images[0].norm is int4.images[0].norm
    plt.close(fig)


def test_speculation_separates_each_workload_and_configuration_dimension() -> None:
    import matplotlib.pyplot as plt

    from viz.generate_blog_assets import figure_speculation

    cases = (
        ({}, {}, {}, True),
        ({"compile": "inductor"}, {}, {}, True),
        ({}, {"temperature": 1.0}, {}, True),
        ({}, {}, {}, False),
        ({}, {}, {"prompt_len": 256}, True),
        ({}, {"seed": 12}, {}, True),
        ({}, {}, {"workload_kind": "other"}, True),
    )
    rows = []
    for i, (config_extra, variant_extra, workload_extra, cumulative) in enumerate(cases):
        config = {"quant": "bf16", "spec_decode": False, **config_extra}
        variant = {"domain": "code", "temperature": 0.0, **variant_extra}
        common = {"cumulative": cumulative, "variant": variant, **workload_extra}
        rows.append({**common, "stage_id": "A6p", "config_flags": config, "decode_tok_s": 10.0})
        rows.append(
            {
                **common,
                "stage_id": "A12",
                "config_flags": {**config, "spec_decode": True, "spec_k": 4},
                "variant": {**variant, "spec_k": 4},
                "decode_tok_s": float((i + 1) * 10),
            }
        )
    fig = figure_speculation(rows, "GPU")
    assert fig is not None
    matrices = [ax.images[0].get_array() for ax in fig.axes if ax.images]
    assert len(matrices) == len(cases)
    assert all(matrix is not None for matrix in matrices)
    assert sorted(float(matrix[0, 0]) for matrix in matrices if matrix is not None) == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
    ]
    plt.close(fig)


def test_speculation_does_not_draw_without_matching_control() -> None:
    from viz.generate_blog_assets import figure_speculation, table_failures

    variant = {"domain": "code", "temperature": 0.0}
    rows = [
        {
            "stage_id": "A6p",
            "config_flags": {"quant": "bf16"},
            "variant": variant,
            "decode_tok_s": 10.0,
        },
        {
            "stage_id": "A12",
            "config_flags": {"quant": "int4_triton", "spec_k": 4},
            "variant": {**variant, "spec_k": 4},
            "decode_tok_s": 20.0,
        },
    ]
    assert figure_speculation(rows, "GPU") is None
    assert "Baseline unavailable" in table_failures(rows, [], [], {})


def test_tables_show_configuration_and_skip_unevaluated_gate() -> None:
    from viz.generate_blog_assets import table_failures, table_track_a, table_track_b

    row = {
        "stage_id": "Ref",
        "run_id": "run-123",
        "cumulative": False,
        "config_flags": {"int4_group_size": 64, "int4_method": "awq"},
        "passed_gate": None,
    }
    for table in (table_track_a([row]), table_track_b([row])):
        assert (
            "run-123" in table and "int4_group_size" in table and "64" in table and "awq" in table
        )
        assert "Configuration" in table and "Cumulative" in table
    assert "Correctness gate failed" not in table_failures([row], [], [], {})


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
