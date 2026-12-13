"""Serving with FP8 and INT8 paged KV pools."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import pytest
import torch
from torch import Tensor

from pocketserve.config import EngineConfig, ModelConfig
from pocketserve.model.paged_cache import PagedKVCache
from pocketserve.serving.engine import LLMEngine
from pocketserve.serving.sampling import SamplingParams

pytestmark = pytest.mark.gpu


@pytest.fixture
def make_engine(monkeypatch: pytest.MonkeyPatch) -> Callable[[EngineConfig], LLMEngine]:
    """Use one deterministic small checkpoint for all cache formats in a test."""
    config = ModelConfig("random", 128, 1, 4, 2, 32, 256, 512, 1e-6, 10000.0, False)
    torch.manual_seed(19)

    def mat(*shape: int) -> Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02

    weights = {
        "model.embed_tokens.weight": mat(512, 128),
        "model.norm.weight": torch.ones(128, device="cuda", dtype=torch.bfloat16),
        "lm_head.weight": mat(512, 128),
        "model.layers.0.self_attn.qkv_proj.weight": mat(256, 128),
        "model.layers.0.self_attn.o_proj.weight": mat(128, 128),
        "model.layers.0.mlp.gate_up_proj.weight": mat(512, 128),
        "model.layers.0.mlp.down_proj.weight": mat(128, 256),
        "model.layers.0.input_layernorm.weight": torch.ones(
            128, device="cuda", dtype=torch.bfloat16
        ),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(
            128, device="cuda", dtype=torch.bfloat16
        ),
    }
    monkeypatch.setattr("pocketserve.serving.engine.resolve_model_dir", lambda _: None)
    monkeypatch.setattr("pocketserve.serving.engine.ModelConfig.from_pretrained", lambda _: config)
    monkeypatch.setattr("pocketserve.serving.engine.load_weights", lambda *args, **kwargs: weights)

    def build(flags: EngineConfig, *, num_blocks: int | None = 64) -> LLMEngine:
        return LLMEngine(flags, frozenset(), torch.device("cuda"), num_blocks=num_blocks)

    return build


def _flags(dtype: Literal["bf16", "fp8", "int8"]) -> EngineConfig:
    return EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        kv_dtype=dtype,
        scheduler="continuous",
        max_batch_size=2,
        max_seq_len=16,
        kv_pool_fraction=0.0001,
    )


def _check_trajectory(
    make_engine: Callable[[EngineConfig], LLMEngine], dtype: Literal["fp8", "int8"]
) -> None:
    prompts = [[1, 2, 3, 4], [7, 8, 9]]
    expected_engine = make_engine(_flags("bf16"))
    actual_engine = make_engine(_flags(dtype))
    params = SamplingParams(max_new_tokens=4)
    expected = expected_engine.generate(prompts, params, return_logits=True)
    actual = actual_engine.generate(prompts, params, return_logits=True)
    for i, (reference, quantised) in enumerate(
        zip(expected.generations, actual.generations, strict=True)
    ):
        assert len(reference.token_ids) == len(quantised.token_ids) == 4
        cumulative_error = 0.0
        for expected_token, actual_token, reference_logits, actual_logits in zip(
            reference.token_ids,
            quantised.token_ids,
            expected.step_logits[i],
            actual.step_logits[i],
            strict=True,
        ):
            cumulative_error = max(
                cumulative_error, (reference_logits - actual_logits).abs().max().item()
            )
            assert cumulative_error < 1.0
            if expected_token != actual_token:
                margin = reference_logits.topk(2).values.diff().abs().item()
                assert margin <= cumulative_error
                break


def test_engine_runs_with_fp8_cache(make_engine: Callable[[EngineConfig], LLMEngine]) -> None:
    """FP8 greedy trajectories agree with BF16 apart from differences within logit noise."""
    _check_trajectory(make_engine, "fp8")


def test_engine_runs_with_int8_cache(make_engine: Callable[[EngineConfig], LLMEngine]) -> None:
    """INT8 greedy trajectories agree with BF16 apart from differences within logit noise."""
    _check_trajectory(make_engine, "int8")


def test_pool_bytes_follow_kv_dtype(
    make_engine: Callable[..., LLMEngine], monkeypatch: pytest.MonkeyPatch
) -> None:
    """For equal block counts, pool plus scale allocations reflect the selected dtype."""
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda *_args: (64 * 1024 * 1024, 64 * 1024 * 1024)
    )
    # Fraction accounts for the smaller eight-bit payload, yielding the same block count.
    caches = []
    for dtype, fraction in (("bf16", 0.002), ("fp8", 0.0010625), ("int8", 0.0010625)):
        flags = replace(_flags(dtype), kv_pool_fraction=fraction)  # type: ignore[arg-type]
        cache = make_engine(flags, num_blocks=None).cache
        assert isinstance(cache, PagedKVCache)
        caches.append(cache)
    bf16, fp8, int8 = caches
    assert bf16.num_blocks == fp8.num_blocks == int8.num_blocks

    def size(cache: PagedKVCache) -> int:
        return cache.pool.numel() * cache.pool.element_size() + (
            0 if cache.scales is None else cache.scales.numel() * cache.scales.element_size()
        )

    assert size(fp8) == size(bf16) * 0.53125
    assert size(int8) == size(bf16) * 0.53125


def test_pool_allocation_failure_reports_sizes(
    make_engine: Callable[..., LLMEngine], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed pool allocation identifies the free, requested, and block bytes."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (1024, 1024))
    with pytest.raises(ValueError, match=r"free.*1024.*requested.*512.*block.*4096"):
        make_engine(replace(_flags("bf16"), kv_pool_fraction=0.5), num_blocks=None)


@pytest.mark.parametrize("stage", ["A7", "BMAX"])
def test_eight_bit_stage_runs(stage: str, make_engine: Callable[[EngineConfig], LLMEngine]) -> None:
    """The actual stage flags validate and execute with a small checkpoint."""
    flags = replace(
        EngineConfig.for_stage(stage),
        max_batch_size=1,
        max_seq_len=8,
        max_num_batched_tokens=8,
        kv_pool_fraction=0.0001,
    )
    flags.validate()
    engine = make_engine(flags)
    result = engine.generate([[1, 2, 3]], SamplingParams(max_new_tokens=2))
    assert len(result.generations[0].token_ids) == 2
