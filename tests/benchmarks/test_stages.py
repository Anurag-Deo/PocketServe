"""Coverage for benchmark stage registration and command-line overrides."""

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor

from benchmarks import run_ablation
from benchmarks.run_ablation import parse_overrides
from benchmarks.stages import STAGES, run_matrix
from pocketserve.config import EngineConfig, ModelConfig
from pocketserve.model.paged_cache import PagedKVCache


def test_every_stage_has_a_runner() -> None:
    """Every stage has a track and workload."""
    expected = {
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
        "B8",
        "B9",
        "B10",
        "B11a",
        "B11b",
        "BMAX",
    }
    assert set(STAGES) == expected
    for stage_id, stage in STAGES.items():
        assert stage.track == stage_id[0]
        assert stage.workloads


def test_isolated_matrix_contains_cache_and_fusion_comparisons() -> None:
    """The matrix exposes both unfused bases and concatenating-cache comparison."""
    a1 = run_matrix("A1")
    assert any(not run.cumulative and run.flags.get("kv_cache") == "static_cat" for run in a1)
    for stage in ("A5A", "A5B", "A5C", "A5"):
        runs = [run for run in run_matrix(stage) if not run.cumulative]
        assert {run.flags["compile"] for run in runs} == {"none", "inductor"}
        assert all(run.flags["cuda_graph"] is False for run in runs)


def test_run_matrix_emits_distinct_valid_effective_configs() -> None:
    """An isolated variant must not spend another run on the cumulative configuration."""
    for stage_id in STAGES:
        configs = [run_ablation._configure(stage_id, run.flags) for run in run_matrix(stage_id)]
        assert len(set(configs)) == len(configs), stage_id
        for config in configs:
            config.validate()


def test_b10_compares_continuous_batching_with_and_without_graphs() -> None:
    """Hold scheduler and cache behavior fixed when measuring the graph contribution."""
    cumulative, isolated = [run_ablation._configure("B10", run.flags) for run in run_matrix("B10")]
    assert cumulative.cuda_graph and not isolated.cuda_graph
    assert isolated == run_ablation._configure("B10", {"cuda_graph": False})
    assert isolated.scheduler == "continuous"


def test_parse_overrides() -> None:
    """Overrides retain YAML scalar and sequence types for EngineConfig."""
    assert parse_overrides(
        [
            "int4_group_size=64",
            "triton_fusions=[rmsnorm]",
            "cuda_graph=true",
            "prefix_cache=false",
        ]
    ) == {
        "int4_group_size": 64,
        "triton_fusions": ["rmsnorm"],
        "cuda_graph": True,
        "prefix_cache": False,
    }
    with pytest.raises(ValueError, match="unknown"):
        parse_overrides(["unknown=1"])


def test_sliced_perplexity_scores_each_window_in_full_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every token after a window's first is scored exactly once, across slice boundaries."""
    tokens = torch.arange(32 * 2048, dtype=torch.int64) % 2
    oracle = SimpleNamespace(wikitext_tokens=tokens)

    def logits(_engine: Any, ids: Tensor, logit_range: tuple[int, int]) -> Tensor:
        positions = torch.arange(*logit_range)
        assert ids.numel() == 2048
        return torch.stack((torch.zeros_like(positions), (positions % 3).float()), dim=-1)

    monkeypatch.setattr(run_ablation, "_prefill_logits", logits)
    positions = torch.arange(2047)
    all_logits = torch.stack((torch.zeros_like(positions), (positions % 3).float()), dim=-1)
    expected = torch.nn.functional.cross_entropy(all_logits, tokens[1:2048]).item()
    engine = SimpleNamespace(model_config=SimpleNamespace(vocab_size=2))
    assert run_ablation._ppl(engine, oracle) == pytest.approx(math.exp(expected), rel=1e-6)  # type: ignore[arg-type]


def test_gate_follows_effective_configuration() -> None:
    """Overrides that quantize weights or KV change the correctness criterion."""
    from dataclasses import replace

    base = EngineConfig.for_stage("A2")
    assert run_ablation._gate_kind(base) == "lossless"
    assert run_ablation._gate_kind(replace(base, quant="int4_triton")) == "lossy"
    assert run_ablation._gate_kind(EngineConfig.for_stage("A7")) == "lossy"
    assert run_ablation._gate_kind(EngineConfig.for_stage("A12")) == "speculative"
    assert (
        run_ablation._gate_kind(
            replace(EngineConfig.for_stage("A12"), spec_decode=False, quant="bf16")
        )
        == "lossless"
    )


@pytest.mark.parametrize(
    ("dtype", "bytes_per_token"),
    [(torch.bfloat16, 64), (torch.float8_e4m3fn, 48), (torch.int8, 48)],
)
def test_paged_cache_accounting_includes_scales(dtype: torch.dtype, bytes_per_token: int) -> None:
    """Reported allocation and live-token sizes include FP8 and INT8 scale storage."""
    model = ModelConfig("test", 8, 2, 2, 2, 4, 16, 16, 1e-6, 10000, True)
    cache = PagedKVCache(model, torch.device("cpu"), 3, dtype=dtype, block_size=16)
    allocated, live_token_bytes = run_ablation._paged_cache_bytes(cache, 16)
    assert allocated == 3 * 16 * bytes_per_token
    assert live_token_bytes == bytes_per_token
