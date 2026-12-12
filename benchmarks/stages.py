"""Workload and correctness-gate registry for the ablation matrix."""

from dataclasses import dataclass
from typing import Literal

Track = Literal["A", "B"]
Gate = Literal["lossless", "lossy", "speculative"]
Workload = Literal["track_a", "variable", "shared_prefix", "interruption", "speculative"]


@dataclass(frozen=True)
class Stage:
    """Track, workload kinds and correctness gate for an ablation stage."""

    track: Track
    workloads: tuple[Workload, ...]
    gate: Gate


STAGES: dict[str, Stage] = {
    **{
        name: Stage("A", ("track_a",), "lossless")
        for name in ("A0", "A1", "A2", "A3", "A4", "A5A", "A5B", "A5C", "A5")
    },
    **{name: Stage("A", ("track_a",), "lossy") for name in ("A6n", "A6", "A6c", "A7", "A6p")},
    "A12": Stage("A", ("speculative",), "speculative"),
    **{name: Stage("B", ("variable",), "lossless") for name in ("B8", "B9", "B10")},
    **{
        name: Stage("B", ("variable", "shared_prefix", "interruption"), "lossless")
        for name in ("B11a", "B11b")
    },
    "BMAX": Stage("B", ("variable", "shared_prefix", "interruption"), "lossy"),
}
