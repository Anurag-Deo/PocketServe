"""Workload and correctness-gate registry for the ablation matrix."""

from dataclasses import dataclass
from typing import Literal

Track = Literal["A", "B"]
Workload = Literal["track_a", "variable", "shared_prefix", "interruption", "speculative"]


@dataclass(frozen=True)
class Stage:
    """Track and workload kinds for an ablation stage."""

    track: Track
    workloads: tuple[Workload, ...]


@dataclass(frozen=True)
class StageRun:
    """One cumulative or isolated configuration in the stage matrix."""

    cumulative: bool
    flags: dict[str, object]


def run_matrix(stage_id: str) -> tuple[StageRun, ...]:
    """Return the cumulative configuration and meaningful isolated comparisons."""
    cumulative = StageRun(True, {})
    if stage_id == "A1":
        return (cumulative, StageRun(False, {"kv_cache": "static_cat"}))
    if stage_id in {"A5A", "A5B", "A5C", "A5", "A6n", "A6", "A6c"}:
        runs = []
        for compile_mode in ("none", "inductor"):
            if stage_id == "A6n" and compile_mode == "inductor":
                continue
            flags: dict[str, object] = {"compile": compile_mode, "cuda_graph": False}
            if stage_id.startswith("A6"):
                flags["triton_fusions"] = frozenset()
            runs.append(StageRun(False, flags))
        return (cumulative, *runs)
    if stage_id == "A3":
        return (cumulative, StageRun(False, {}))
    if stage_id == "A4":
        return (cumulative, StageRun(False, {"compile": "none"}))
    if stage_id in {"A7", "A6p", "A12"}:
        return (
            cumulative,
            StageRun(
                False, {"compile": "none", "cuda_graph": False, "triton_fusions": frozenset()}
            ),
        )
    if stage_id == "B9":
        return (cumulative, StageRun(False, {}))
    if stage_id == "B10":
        return (cumulative, StageRun(False, {}))
    if stage_id == "B11a":
        return (cumulative, StageRun(False, {"scheduler": "static", "cuda_graph": False}))
    if stage_id == "B11b":
        return (cumulative, StageRun(False, {"prefix_cache": False, "cuda_graph": False}))
    if stage_id == "BMAX":
        return (
            cumulative,
            StageRun(
                False,
                {
                    "scheduler": "static",
                    "cuda_graph": False,
                    "prefix_cache": False,
                    "chunked_prefill": False,
                },
            ),
        )
    return (cumulative,)


STAGES: dict[str, Stage] = {
    **{
        name: Stage("A", ("track_a",))
        for name in ("A0", "A1", "A2", "A3", "A4", "A5A", "A5B", "A5C", "A5")
    },
    **{name: Stage("A", ("track_a",)) for name in ("A6n", "A6", "A6c", "A7", "A6p")},
    "A12": Stage("A", ("speculative",)),
    **{name: Stage("B", ("variable",)) for name in ("B8", "B9", "B10")},
    **{
        name: Stage("B", ("variable", "shared_prefix", "interruption")) for name in ("B11a", "B11b")
    },
    "BMAX": Stage("B", ("variable", "shared_prefix", "interruption")),
}
