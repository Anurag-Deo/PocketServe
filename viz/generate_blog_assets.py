"""Regenerate publication figures and tables from recorded benchmark results."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

from nano_infer.config import EngineConfig
from nano_infer.quant.pack_int4 import BITS_PER_VALUE, VALUES_PER_WORD

Row = dict[str, Any]
PALETTE = ("#2463a6", "#e48242", "#41936f", "#9a5ba8", "#c75b59", "#64748b")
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
A_STAGES = (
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
B_STAGES = ("B8", "B9", "B10", "B11a", "B11b", "BMAX")
BASELINES = {
    "A1": "A0",
    "A2": "A1",
    "A3": "A2",
    "A4": "A3",
    "A5A": "A4",
    "A5B": "A4",
    "A5C": "A4",
    "A5": "A4",
    "A6n": "A5",
    "A6": "A5",
    "A6c": "A5",
    "A7": "A5",
    "A6p": "A6",
    "A12": "A6p",
    "B9": "B8",
    "B10": "B9",
    "B11a": "B10",
    "B11b": "B11a",
    "BMAX": "B11b",
}
STAGE_CHANGES = {
    "A1": {"kv_cache"},
    "A2": {"attn_backend"},
    "A3": {"compile"},
    "A4": {"cuda_graph"},
    "A5A": {"triton_fusions"},
    "A5B": {"triton_fusions"},
    "A5C": {"triton_fusions"},
    "A5": {"triton_fusions"},
    "A6n": {"quant", "compile", "int4_group_size", "int4_method"},
    "A6": {"quant", "int4_group_size", "int4_method"},
    "A6c": {"quant"},
    "A7": {"kv_cache", "attn_backend", "kv_dtype"},
    "A6p": {"kv_cache", "attn_backend"},
    "A12": {"spec_decode", "spec_k", "draft_model_id"},
    "B9": {"kv_cache", "attn_backend"},
    "B10": {"scheduler", "cuda_graph"},
    "B11a": {"prefix_cache"},
    "B11b": {"chunked_prefill", "max_num_batched_tokens"},
    "BMAX": {"quant", "kv_dtype", "int4_group_size", "int4_method"},
}


def _rows(path: Path) -> list[Row]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _number(row: Row, key: str) -> float | None:
    value = row.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=PALETTE),
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def _title(ax: Axes, title: str, gpu: str) -> None:
    ax.set_title(f"{title}\n{gpu}", loc="left", fontweight="bold", pad=14)


def _save(fig: Figure, directory: Path, name: str) -> None:
    fig.tight_layout()
    for suffix in ("svg", "png"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _matching_rows(rows: list[Row], stage: str, key: str) -> list[Row]:
    return [r for r in rows if r.get("stage_id") == stage and _number(r, key) is not None]


def _workload_matches(a: Row, b: Row) -> bool:
    fields = (
        "gpu_name",
        "track",
        "prompt_len",
        "gen_len",
        "batch_size",
        "num_requests",
        "cumulative",
        "workload",
        "workload_kind",
        "temperature",
        "domain",
    )
    if any(a.get(key) != b.get(key) for key in fields):
        return False
    av, bv = a.get("variant") or {}, b.get("variant") or {}
    return {k: v for k, v in av.items() if k != "spec_k"} == {
        k: v for k, v in bv.items() if k != "spec_k"
    }


def _baseline(
    row: Row,
    rows: list[Row],
    stage: str,
    *,
    metric: str = "decode_tok_s",
    extra_changes: frozenset[str] = frozenset(),
) -> Row | None:
    changed = STAGE_CHANGES.get(str(row.get("stage_id")), set()) | extra_changes
    config = row.get("config_flags") or {}
    matches = []
    for candidate in _matching_rows(rows, stage, metric):
        other = candidate.get("config_flags") or {}
        if _workload_matches(row, candidate) and all(
            config.get(key) == other.get(key) for key in (config.keys() | other.keys()) - changed
        ):
            matches.append(candidate)
    if not matches:
        return None
    result = dict(matches[0])
    result[metric] = statistics.median(float(match[metric]) for match in matches)
    return result


def _ladder_baseline(row: Row, rows: list[Row], metric: str) -> tuple[str | None, Row | None]:
    stage = str(row.get("stage_id"))
    primary = BASELINES.get(stage)
    candidates = [primary] if primary else []
    if stage == "A7":
        candidates.append("A6")
    if row.get("cumulative") is False and stage in {
        "A3",
        "A4",
        "A5A",
        "A5B",
        "A5C",
        "A5",
        "A6n",
        "A6",
        "A6c",
    }:
        candidates.append("A2")
    for candidate in candidates:
        base = _baseline(row, rows, candidate, metric=metric)
        if base is not None:
            return candidate, base
    return primary, None


def _median_measurement(row: Row, rows: list[Row], metric: str) -> float:
    matches = [
        r[metric]
        for r in _matching_rows(rows, str(row.get("stage_id")), metric)
        if _workload_matches(row, r)
        and r.get("variant") == row.get("variant")
        and r.get("config_flags") == row.get("config_flags")
    ]
    return statistics.median(matches)


def figure_track_a(rows: list[Row], hardware: Row, gpu: str) -> Figure | None:
    """Plot measured Track A decode speeds by stage and prompt length."""
    data = [
        r for r in rows if r.get("stage_id") in A_STAGES and _number(r, "decode_tok_s") is not None
    ]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(11, 5.5))
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in data:
        groups[
            f"prompt {row['prompt_len']}"
            if row.get("prompt_len") is not None
            else "prompt not recorded"
        ].append(row)
    for label, group in sorted(groups.items()):
        ax.scatter(
            [A_STAGES.index(r["stage_id"]) for r in group],
            [r["decode_tok_s"] for r in group],
            s=34,
            label=label,
            alpha=0.8,
        )
    for key, label, color in (
        ("roofline_bf16_tok_s", "BF16 roofline", PALETTE[2]),
        ("roofline_int4_tok_s", "INT4 roofline", PALETTE[1]),
    ):
        value = _number(hardware, key)
        if value is not None:
            ax.axhline(value, color=color, linestyle="--", label=label)
    ax.set_xticks(range(len(A_STAGES)), A_STAGES, rotation=45, ha="right")
    ax.set_ylabel("Decode tokens / second")
    ax.legend(frameon=False, fontsize=9)
    _title(ax, "Single-stream decode ladder", gpu)
    return fig


def figure_profiler(results_dir: Path, gpu: str) -> Figure | None:
    """Draw measured Chrome trace durations for A1 and A4 when available."""
    traces: list[tuple[str, list[Row]]] = []
    for stage in ("A1", "A4"):
        path = results_dir / "traces" / f"{stage}.json"
        if path.exists():
            content = json.loads(path.read_text(encoding="utf-8"))
            events = content.get("traceEvents", []) if isinstance(content, dict) else content
            complete = [
                event
                for event in events
                if event.get("ph") == "X"
                and _number(event, "ts") is not None
                and _number(event, "dur") is not None
                and event["dur"] > 0
            ]
            if complete:
                traces.append((stage, complete))
    if not traces:
        return None
    fig, axes = plt.subplots(len(traces), 1, figsize=(11, 3.2 * len(traces)), squeeze=False)
    for index, (stage, events) in enumerate(traces):
        ax = axes[index, 0]
        origin = min(float(e["ts"]) for e in events)
        lanes = sorted({(str(e.get("pid", "")), str(e.get("tid", ""))) for e in events})
        for event in events:
            lane = lanes.index((str(event.get("pid", "")), str(event.get("tid", ""))))
            ax.broken_barh(
                [(float(event["ts"]) - origin, float(event["dur"]))],
                (lane - 0.35, 0.7),
                facecolors=PALETTE[lane % len(PALETTE)],
            )
        ax.set_yticks(range(len(lanes)), [f"{pid}:{tid}" for pid, tid in lanes])
        ax.set_ylabel(f"{stage}\nprocess:thread")
        ax.set_xlabel("Time from first event (µs)")
    _title(axes[0, 0], "Decode-step profiler traces", gpu)
    return fig


def figure_operations(rows: list[Row], gpu: str) -> Figure | None:
    """Compare measured operation latency across implementations and token counts."""
    data = [
        r
        for r in rows
        if r.get("gpu_name") == gpu
        and _number(r, "us_p50") is not None
        and r.get("op")
        and r.get("impl")
        and r.get("num_tokens") is not None
    ]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = sorted({f"{r['op']}\n{r['num_tokens']} tokens" for r in data})
    implementations = sorted({str(r["impl"]) for r in data})
    width = 0.8 / len(implementations)
    for i, impl in enumerate(implementations):
        for row in (r for r in data if r["impl"] == impl):
            pos = labels.index(f"{row['op']}\n{row['num_tokens']} tokens") - 0.4 + width * (i + 0.5)
            ax.scatter(
                pos,
                row["us_p50"],
                color=PALETTE[i % len(PALETTE)],
                s=36,
                label=impl if not any(h.get_label() == impl for h in ax.collections) else None,
            )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Median latency (µs)")
    ax.legend(frameon=False)
    _title(ax, "Fusion operation latency", gpu)
    return fig


def figure_speed_quality(rows: list[Row], gpu: str) -> Figure | None:
    """Plot measured decode speed against measured perplexity."""
    data = [
        r
        for r in rows
        if _number(r, "decode_tok_s") is not None and _number(r, "wikitext_ppl") is not None
    ]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, stage in enumerate(dict.fromkeys(str(r.get("stage_id", "?")) for r in data)):
        group = [r for r in data if r.get("stage_id") == stage]
        ax.scatter(
            [r["wikitext_ppl"] for r in group],
            [r["decode_tok_s"] for r in group],
            label=stage,
            color=PALETTE[i % len(PALETTE)],
            s=45,
        )
    ax.set_xlabel("WikiText-2 perplexity (lower is better)")
    ax.set_ylabel("Decode tokens / second")
    ax.legend(frameon=False, ncol=2)
    _title(ax, "Decode speed and quality", gpu)
    return fig


def figure_vram(rows: list[Row], gpu: str) -> Figure | None:
    """Compare measured weight traffic, live KV, and unused KV allocation."""
    data = [
        r
        for r in rows
        if r.get("stage_id") in ("B8", "BMAX")
        and all(_number(r, key) is not None for key in ("weights_mb", "kv_cache_mb", "kv_live_mb"))
    ]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = []
    for i, row in enumerate(data):
        weights = float(row["weights_mb"])
        live = float(row["kv_live_mb"])
        wasted = float(row["kv_cache_mb"]) - live
        if wasted < 0:
            raise ValueError("kv_live_mb exceeds kv_cache_mb")
        ax.bar(
            i,
            weights,
            color=PALETTE[0],
            label="Weight bytes read / decode token" if i == 0 else None,
        )
        ax.bar(i, live, bottom=weights, color=PALETTE[2], label="Live KV" if i == 0 else None)
        ax.bar(
            i,
            wasted,
            bottom=weights + live,
            color=PALETTE[1],
            label="Unused KV allocation" if i == 0 else None,
        )
        labels.append(f"{row['stage_id']}\n{row.get('run_id', '')}")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_ylabel("Recorded weight traffic + KV allocation (MiB)")
    ax.legend(frameon=False)
    _title(ax, "Weights and KV allocation", gpu)
    return fig


def figure_concurrency(rows: list[Row], gpu: str) -> Figure | None:
    """Compare throughput and tail latency against recorded concurrency."""
    groups: dict[tuple[str, str], list[tuple[float, Row]]] = defaultdict(list)
    for row in rows:
        variant = row.get("variant") or {}
        concurrency = _number(variant, "concurrency")
        source = "concurrency"
        if concurrency is None:
            concurrency = _number(row, "batch_size")
            source = "batch size"
        if concurrency is not None and (
            _number(row, "total_tok_s") is not None or _number(row, "e2e_p99_ms") is not None
        ):
            groups[(str(row.get("stage_id", "?")), source)].append((concurrency, row))
    if not groups:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for i, ((stage, source), group) in enumerate(groups.items()):
        group.sort(key=lambda item: item[0])
        for ax, metric in zip(axes, ("total_tok_s", "e2e_p99_ms"), strict=True):
            points = [(x, row) for x, row in group if _number(row, metric) is not None]
            if points:
                ax.plot(
                    [x for x, _ in points],
                    [row[metric] for _, row in points],
                    marker="o",
                    color=PALETTE[i % len(PALETTE)],
                    label=f"{stage} ({source})",
                )
    axes[0].set_ylabel("Total tokens / second")
    axes[1].set_ylabel("99th percentile end-to-end latency (ms)")
    for ax in axes:
        ax.set_xlabel("Concurrent requests or batch size (see legend)")
    axes[0].legend(frameon=False, ncol=2, fontsize=8)
    _title(axes[0], "Throughput and tail latency", gpu)
    return fig


def figure_itl(rows: list[Row], gpu: str) -> Figure | None:
    """Plot the recorded inter-token latency timelines."""
    data = [
        r
        for r in rows
        if r.get("stage_id") in ("B10", "B11a", "B11b")
        and isinstance(r.get("itl_timeline_ms"), list)
        and r["itl_timeline_ms"]
    ]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(11, 5))
    for row in data:
        ax.plot(
            range(len(row["itl_timeline_ms"])),
            row["itl_timeline_ms"],
            label=f"{row['stage_id']} · {row.get('run_id', '')}",
            linewidth=1.5,
        )
    ax.axvline(
        80, color=PALETTE[-1], linestyle="--", linewidth=1, label="4K prompt arrival (step 80)"
    )
    ax.set_xlabel("Decode step")
    ax.set_ylabel("Inter-token latency (ms)")
    ax.legend(frameon=False, fontsize=8)
    _title(ax, "Inter-token latency during long prefill", gpu)
    return fig


def figure_prefix(rows: list[Row], gpu: str) -> Figure | None:
    """Plot measured prefix-cache hit rates against first-token latency."""
    data = [
        r
        for r in rows
        if r.get("stage_id") == "B11a"
        and _number(r, "prefix_cache_hit_pct") is not None
        and _number(r, "ttft_ms") is not None
    ]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        [r["prefix_cache_hit_pct"] for r in data],
        [r["ttft_ms"] for r in data],
        s=48,
        color=PALETTE[0],
    )
    ax.set_xlabel("Measured prefix-cache hit rate (%)")
    ax.set_ylabel("Time to first token (ms)")
    _title(ax, "Prefix caching and first-token latency", gpu)
    return fig


def figure_speculation(rows: list[Row], gpu: str) -> Figure | None:
    """Plot speculative speedup only when a comparable target baseline exists."""
    points: list[tuple[str, float, float]] = []
    for row in _matching_rows(rows, "A12", "decode_tok_s"):
        variant = row.get("variant") or {}
        config = row.get("config_flags") or {}
        k = variant.get("spec_k", config.get("spec_k"))
        domain = variant.get("domain")
        base = _baseline(row, rows, "A6p")
        if (
            isinstance(k, (int, float))
            and isinstance(domain, str)
            and base
            and base["decode_tok_s"] > 0
        ):
            points.append(
                (
                    domain,
                    float(k),
                    _median_measurement(row, rows, "decode_tok_s") / base["decode_tok_s"],
                )
            )
    if not points:
        return None
    fig, ax = plt.subplots(figsize=(9, 5))
    for domain in sorted({p[0] for p in points}):
        group = sorted((p for p in points if p[0] == domain), key=lambda p: p[1])
        ax.plot([p[1] for p in group], [p[2] for p in group], marker="o", label=domain)
    ax.axhline(1, color=PALETTE[-1], linestyle="--", linewidth=1)
    ax.set_xlabel("Draft lookahead K")
    ax.set_ylabel("Speedup over comparable A6p")
    ax.legend(frameon=False)
    _title(ax, "Speculative decoding by domain", gpu)
    return fig


def figure_architecture(gpu: str) -> Figure:
    """Draw the actual INT4 word layout and default paged-cache block size."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    ax = axes[0]
    ax.set_xlim(0, VALUES_PER_WORD)
    ax.set_ylim(-0.8, 1.8)
    for i in range(VALUES_PER_WORD):
        ax.add_patch(Rectangle((i, 0), 1, 0.8, facecolor=PALETTE[i % 2], edgecolor="white"))
        ax.text(i + 0.5, 0.4, f"value {i}", ha="center", va="center", color="white", fontsize=9)
        ax.text(
            i + 0.5,
            -0.2,
            f"{BITS_PER_VALUE * i}-{BITS_PER_VALUE * (i + 1) - 1}",
            ha="center",
            fontsize=9,
        )
    ax.text(0, 1.1, f"{BITS_PER_VALUE * VALUES_PER_WORD}-bit word · bit positions", fontsize=11)
    ax.text(
        VALUES_PER_WORD / 2,
        -0.65,
        "unpack: (word >> bit offset) & mask → (value - zero point) x scale",
        ha="center",
        fontsize=10,
    )
    ax.axis("off")
    _title(ax, "INT4 unpacking and paged prefix cache", gpu)
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    block_size = EngineConfig().block_size
    ax.text(0, 3.7, f"Block tables · {block_size} tokens per block", fontsize=11, fontweight="bold")
    for y, label, ids in (
        (2.9, "Sequence A", ("0", "1", "2")),
        (1.8, "Sequence B", ("0", "1", "3")),
    ):
        ax.text(0, y + 0.25, label, va="center")
        for i, block in enumerate(ids):
            ax.add_patch(
                Rectangle(
                    (2 + i * 0.85, y),
                    0.75,
                    0.5,
                    facecolor=PALETTE[0] if i < 2 else PALETTE[1],
                    edgecolor="white",
                )
            )
            ax.text(2.375 + i * 0.85, y + 0.25, block, ha="center", va="center", color="white")
    ax.text(6.2, 3.3, "Prefix hash tree", fontsize=11, fontweight="bold")
    for x, y, text in (
        (6.3, 2.7, "root"),
        (7.5, 2.7, "H(block 0)"),
        (8.8, 2.7, "H(block 1)"),
        (9.6, 3.3, "H(2)"),
        (9.6, 2.0, "H(3)"),
    ):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eaf0f7", "edgecolor": "none"},
        )
    for start, end in (
        ((6.7, 2.7), (7.0, 2.7)),
        ((8.0, 2.7), (8.3, 2.7)),
        ((9.2, 2.85), (9.4, 3.15)),
        ((9.2, 2.55), (9.4, 2.15)),
    ):
        ax.add_patch(
            FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=10, color=PALETTE[-1])
        )
    ax.text(6.2, 0.9, "Each hash includes its parent and block tokens.", fontsize=9)
    return fig


def _cell(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(rows: list[Row], columns: tuple[tuple[str, str], ...]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |\n"
    separator = "| " + " | ".join("---" for _ in columns) + " |\n"
    body = "".join(
        "| " + " | ".join(_cell(row.get(key)) for key, _ in columns) + " |\n" for row in rows
    )
    return header + separator + body


def table_track_a(rows: list[Row]) -> str:
    """Render every Track A measurement without hiding variants or failures."""
    return "# Track A\n\n" + _table(
        _with_speedups(rows, "decode_tok_s"),
        (
            ("stage_id", "Stage"),
            ("gpu_name", "GPU"),
            ("prompt_len", "Prompt tokens"),
            ("cumulative", "Cumulative"),
            ("variant", "Variant"),
            ("decode_tok_s", "Decode tok/s"),
            ("speedup", "Speedup vs baseline"),
            ("ttft_ms", "TTFT ms"),
            ("mbu_pct", "MBU %"),
            ("peak_vram_mb", "Peak VRAM MiB"),
            ("compile_time_s", "Compile s"),
            ("wikitext_ppl", "Perplexity"),
            ("kl_to_oracle", "KL"),
            ("exact_match_pct", "Exact match %"),
            ("spec_acceptance_rate", "Acceptance rate"),
            ("passed_gate", "Gate passed"),
            ("notes", "Notes"),
        ),
    )


def table_track_b(rows: list[Row]) -> str:
    """Render every Track B measurement without hiding variants or failures."""
    return "# Track B\n\n" + _table(
        _with_speedups(rows, "total_tok_s"),
        (
            ("stage_id", "Stage"),
            ("gpu_name", "GPU"),
            ("batch_size", "Batch size"),
            ("num_requests", "Requests"),
            ("variant", "Variant"),
            ("total_tok_s", "Total tok/s"),
            ("speedup", "Speedup vs baseline"),
            ("e2e_p99_ms", "End-to-end p99 ms"),
            ("ttft_ms", "TTFT ms"),
            ("itl_p99_ms", "ITL p99 ms"),
            ("peak_vram_mb", "Peak VRAM MiB"),
            ("wasted_kv_pct", "KV waste %"),
            ("max_concurrent_requests", "Max concurrency"),
            ("cpu_sched_p50_ms", "Scheduler p50 ms"),
            ("cpu_sched_p99_ms", "Scheduler p99 ms"),
            ("prefix_cache_hit_pct", "Prefix hit %"),
            ("passed_gate", "Gate passed"),
            ("notes", "Notes"),
        ),
    )


def _with_speedups(rows: list[Row], metric: str) -> list[Row]:
    enriched = []
    for row in rows:
        _, base = _ladder_baseline(row, rows, metric)
        speedup: float | str = "unavailable"
        if base and base[metric] > 0 and _number(row, metric) is not None:
            speedup = _median_measurement(row, rows, metric) / base[metric]
        enriched.append({**row, "speedup": speedup})
    return enriched


def table_failures(a: list[Row], b: list[Row], microbench: list[Row], hardware: Row) -> str:
    """List failed gates and measured regressions against comparable baselines."""
    findings: list[Row] = []
    for row in a + b:
        stage = str(row.get("stage_id", "?"))
        if row.get("passed_gate") is False:
            findings.append(
                {
                    "result": stage,
                    "finding": "Correctness gate failed",
                    "detail": row.get("notes", ""),
                }
            )
        metric = "decode_tok_s" if stage.startswith("A") else "total_tok_s"
        source = a if stage.startswith("A") else b
        baseline_stage, baseline = _ladder_baseline(row, source, metric)
        if baseline_stage and _number(row, metric) is not None:
            if baseline is None:
                findings.append(
                    {
                        "result": stage,
                        "finding": "Baseline unavailable",
                        "detail": (
                            f"No comparable {baseline_stage}; variant {_cell(row.get('variant'))}"
                        ),
                    }
                )
            else:
                measured = _median_measurement(row, source, metric)
                if measured < baseline[metric]:
                    findings.append(
                        {
                            "result": stage,
                            "finding": f"Slower than {baseline_stage}",
                            "detail": (
                                f"{measured:.2f} vs {baseline[metric]:.2f} {metric}; "
                                f"variant {_cell(row.get('variant'))}"
                            ),
                        }
                    )
        if stage == "B10" and row.get("batch_size") == 1 and _number(row, metric) is not None:
            baseline = _baseline(
                row, b, "B8", metric=metric, extra_changes=frozenset(STAGE_CHANGES["B9"])
            )
            if baseline and _median_measurement(row, b, metric) < baseline[metric]:
                measured = _median_measurement(row, b, metric)
                findings.append(
                    {
                        "result": stage,
                        "finding": "Slower than B8",
                        "detail": (
                            f"{measured:.2f} vs {baseline[metric]:.2f} {metric}; batch size 1"
                        ),
                    }
                )
    for row in microbench:
        if row.get("impl") != "triton" or _number(row, "us_p50") is None:
            continue
        matches = [
            r
            for r in microbench
            if r.get("op") == row.get("op")
            and r.get("gpu_name") == row.get("gpu_name")
            and r.get("num_tokens") == row.get("num_tokens")
            and r.get("impl") in ("compile", "compiled", "inductor")
            and _number(r, "us_p50") is not None
        ]
        triton = [
            r["us_p50"]
            for r in microbench
            if r.get("op") == row.get("op")
            and r.get("gpu_name") == row.get("gpu_name")
            and r.get("num_tokens") == row.get("num_tokens")
            and r.get("impl") == "triton"
            and _number(r, "us_p50") is not None
        ]
        compiled = statistics.median(r["us_p50"] for r in matches) if matches else None
        measured = statistics.median(triton)
        if compiled is not None and measured > compiled:
            findings.append(
                {
                    "result": str(row.get("op")),
                    "finding": "Triton slower than Inductor",
                    "detail": (
                        f"{measured:.2f} vs {compiled:.2f} µs; {row.get('num_tokens')} tokens"
                    ),
                }
            )
    if hardware.get("scaled_mm_supported") is False:
        findings.append(
            {
                "result": "A6c",
                "finding": "FP8 scaled matmul unsupported",
                "detail": "Hardware probe reports scaled_mm_supported=false",
            }
        )
    unique = list({json.dumps(finding, sort_keys=True): finding for finding in findings}.values())
    return "# What failed\n\n" + _table(
        unique, (("result", "Result"), ("finding", "Finding"), ("detail", "Details"))
    )


def generate_assets(results_dir: Path) -> None:
    """Generate available figures and all tables, reporting missing sources."""
    _style()
    hardware_path = results_dir / "hardware.json"
    hardware: Row = (
        json.loads(hardware_path.read_text(encoding="utf-8")) if hardware_path.exists() else {}
    )
    all_a, all_b = _rows(results_dir / "track_a.jsonl"), _rows(results_dir / "track_b.jsonl")
    microbench = _rows(results_dir / "microbench.jsonl")
    gpu = str(hardware.get("gpu_name") or "GPU not recorded")
    a = [r for r in all_a if r.get("gpu_name") == gpu]
    b = [r for r in all_b if r.get("gpu_name") == gpu]
    figures = results_dir / "figures"
    tables = results_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    microbench = [r for r in microbench if r.get("gpu_name") == gpu]
    (tables / "track_a.md").write_text(table_track_a(a), encoding="utf-8")
    (tables / "track_b.md").write_text(table_track_b(b), encoding="utf-8")
    (tables / "what_failed.md").write_text(
        table_failures(a, b, microbench, hardware), encoding="utf-8"
    )
    plots = (
        lambda: figure_track_a(a, hardware, gpu),
        lambda: figure_profiler(results_dir, gpu),
        lambda: figure_operations(microbench, gpu),
        lambda: figure_speed_quality(a, gpu),
        lambda: figure_vram(b, gpu),
        lambda: figure_concurrency(b, gpu),
        lambda: figure_itl(b, gpu),
        lambda: figure_prefix(b, gpu),
        lambda: figure_speculation(a, gpu),
        lambda: figure_architecture(gpu),
    )
    for name, plot in zip(FIGURES, plots, strict=True):
        fig = plot()
        if fig is None:
            for suffix in ("svg", "png"):
                (figures / f"{name}.{suffix}").unlink(missing_ok=True)
            print(f"Skipped {name}: required source measurements are missing")
        else:
            _save(fig, figures, name)
            print(f"Wrote {name}.svg and {name}.png")
    print("Wrote tables: track_a.md, track_b.md, what_failed.md")


def main() -> None:
    """Run the asset generator against the chosen results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    generate_assets(args.results_dir)


if __name__ == "__main__":
    main()
