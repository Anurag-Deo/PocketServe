"""Chunked prefill preserves decoding and the shared token budget."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import pytest
import torch
from torch import Tensor

from pocketserve.config import EngineConfig, ModelConfig
from pocketserve.model.kv_cache import StaticKVCache
from pocketserve.model.paged_cache import PagedKVCache
from pocketserve.serving.block_manager import BlockManager
from pocketserve.serving.cuda_graph import DecodeGraphRunner
from pocketserve.serving.engine import LLMEngine
from pocketserve.serving.request import Request
from pocketserve.serving.sampling import SamplingParams
from pocketserve.serving.scheduler import Scheduler


def _setup() -> tuple[LLMEngine, Scheduler]:
    config = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        scheduler="continuous",
        chunked_prefill=True,
        max_num_batched_tokens=512,
        max_batch_size=16,
        max_seq_len=2048,
        block_size=16,
    )
    blocks = BlockManager(512, 16)
    engine = LLMEngine.__new__(LLMEngine)
    engine.config = config
    engine.blocks = blocks
    engine.device = torch.device("cpu")
    dimensions = ModelConfig("test", 1, 1, 1, 1, 1, 1, 1, 1e-6, 10000, False)
    engine.cache = PagedKVCache(dimensions, engine.device, 512, block_size=16)
    return engine, Scheduler(blocks, config)


def test_long_prompt_is_split_into_chunks_of_at_most_the_budget() -> None:
    engine, scheduler = _setup()
    request = Request(0, list(range(1300)), SamplingParams())
    scheduler.add(request)
    lengths, pasts = [], []
    for step in range(3):
        prepared = engine._prepare(scheduler.schedule(step))
        lengths.append(prepared.plan.tok_lens.tolist())
        pasts.append(prepared.plan.past_lens.tolist())
        request.computed_tokens = prepared.end_positions[0]
        assert engine.blocks is not None
        engine.blocks.mark_computed(request.request_id, request.computed_tokens)
    assert lengths == [[512], [512], [276]]
    assert pasts == [[0], [512], [1024]]


def test_decode_tokens_share_the_pass_with_a_prefill_chunk() -> None:
    engine, scheduler = _setup()
    decode = Request(0, [5, 6], SamplingParams())
    scheduler.add(decode)
    scheduler.schedule(0)
    decode.computed_tokens = 2
    decode.output_ids.append(7)
    long = Request(1, list(range(1300)), SamplingParams(), arrival_step=1)
    scheduler.add(long)
    for step, expected in enumerate((511, 511, 278), start=1):
        prepared = engine._prepare(scheduler.schedule(step))
        assert prepared.requests == [decode, long]
        assert prepared.plan.tok_lens.tolist() == [1, expected]
        for request, end in zip(prepared.requests, prepared.end_positions, strict=True):
            request.computed_tokens = end
        decode.output_ids.append(7)


def test_budget_counts_decode_tokens() -> None:
    engine, scheduler = _setup()
    decoders = [Request(i, [i], SamplingParams()) for i in range(8)]
    for request in decoders:
        scheduler.add(request)
    scheduler.schedule(0)
    for request in decoders:
        request.computed_tokens = 1
        request.output_ids.append(10)
    long = Request(8, list(range(1300)), SamplingParams(), arrival_step=1)
    scheduler.add(long)
    prepared = engine._prepare(scheduler.schedule(1))
    assert prepared.plan.tok_lens.tolist() == [1] * 8 + [504]
    assert sum(prepared.plan.tok_lens.tolist()) == 512


def test_chunked_prefill_is_registered_as_valid() -> None:
    for stage in ("B11b", "BMAX"):
        EngineConfig.for_stage(stage).validate()


def test_paged_capacity_is_not_limited_by_batch_size() -> None:
    engine, _ = _setup()
    assert engine.blocks is not None
    engine.blocks.allocate(99, [1] * 16)
    assert engine.max_concurrent_requests(16, 16) == 256


def test_static_capacity_reflects_cache_rows() -> None:
    engine, _ = _setup()
    dimensions = ModelConfig("test", 1, 1, 1, 1, 1, 1, 1, 1e-6, 10000, False)
    engine.cache = StaticKVCache(dimensions, engine.device, 3, 2048)
    engine.blocks = None
    assert engine.max_concurrent_requests(16, 16) == 3


def test_orphaned_cached_child_is_never_a_writable_slot() -> None:
    engine, _ = _setup()
    engine.blocks = BlockManager(5, 2, prefix_cache=True)
    engine.config = replace(engine.config, block_size=2, prefix_cache=True)
    blocks = engine.blocks
    original = blocks.allocate(9, [1, 2, 3, 4])
    blocks.mark_computed(9, 4)
    blocks.free(9)
    blocks.allocate(10, [7, 8, 9, 10, 11, 12, 13, 14])
    blocks.free(10)
    first, second = (
        Request(0, [1, 2, 3, 4, 5], SamplingParams()),
        Request(1, [1, 2, 3, 4, 6], SamplingParams()),
    )
    scheduler = Scheduler(blocks, engine.config)
    scheduler.add(first)
    scheduler.add(second)
    prepared = engine._prepare(scheduler.schedule(0))
    assert blocks.computed_prefix(0) == 0
    assert blocks.block_table(0)[1] == blocks.block_table(1)[1] == original[1]
    assert prepared.plan.slot_mapping is not None
    slots = prepared.plan.slot_mapping.tolist()
    assert slots[2:4] == slots[7:9] == [-1, -1]
    writes = [slot for slot in slots if slot >= 0]
    assert len(writes) == len(set(writes))


def test_only_computed_chunks_are_reused_by_later_requests() -> None:
    engine, _ = _setup()
    engine.blocks = BlockManager(512, 16, prefix_cache=True)
    scheduler = Scheduler(engine.blocks, replace(engine.config, prefix_cache=True))
    prompt = list(range(1300))
    first = Request(0, prompt, SamplingParams())
    scheduler.add(first)
    prepared = engine._prepare(scheduler.schedule(0))
    first.computed_tokens = prepared.end_positions[0]
    engine.blocks.mark_computed(first.request_id, first.computed_tokens)
    second = Request(1, prompt, SamplingParams(), arrival_step=1)
    scheduler.add(second)
    scheduler.schedule(1)
    assert second.computed_tokens == 512
    assert engine.blocks.computed_prefix(second.request_id) == 512


def test_decoder_is_not_deferred_behind_an_earlier_chunk() -> None:
    engine, scheduler = _setup()
    prompt = Request(0, list(range(1300)), SamplingParams())
    decoder = Request(1, [5], SamplingParams())
    scheduler.add(prompt)
    scheduler.add(decoder)
    scheduler.schedule(0)
    decoder.computed_tokens = 1
    decoder.output_ids.append(10)
    prepared = engine._prepare(scheduler.schedule(1))
    assert prepared.requests == [prompt, decoder]
    assert prepared.plan.tok_lens.tolist() == [511, 1]


@pytest.fixture
def small_engine(monkeypatch: pytest.MonkeyPatch) -> LLMEngine:
    """Construct a small real Qwen model without checkpoint downloads."""
    config = ModelConfig("random", 128, 1, 4, 2, 32, 256, 512, 1e-6, 10000, False)
    torch.manual_seed(12)
    device = torch.device("cuda")

    def mat(*shape: int) -> Tensor:
        return torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02

    weights = {
        "model.embed_tokens.weight": mat(512, 128),
        "model.norm.weight": torch.ones(128, device=device, dtype=torch.bfloat16),
        "lm_head.weight": mat(512, 128),
        "model.layers.0.self_attn.qkv_proj.weight": mat(256, 128),
        "model.layers.0.self_attn.o_proj.weight": mat(128, 128),
        "model.layers.0.mlp.gate_up_proj.weight": mat(512, 128),
        "model.layers.0.mlp.down_proj.weight": mat(128, 256),
        "model.layers.0.input_layernorm.weight": torch.ones(
            128, device=device, dtype=torch.bfloat16
        ),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(
            128, device=device, dtype=torch.bfloat16
        ),
    }
    monkeypatch.setattr("pocketserve.serving.engine.resolve_model_dir", lambda _: None)
    monkeypatch.setattr("pocketserve.serving.engine.ModelConfig.from_pretrained", lambda _: config)
    monkeypatch.setattr("pocketserve.serving.engine.load_weights", lambda *args, **kwargs: weights)
    flags = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        scheduler="continuous",
        max_batch_size=1,
        max_seq_len=1536,
        kv_pool_fraction=0.002,
    )
    return LLMEngine(flags, frozenset(), device, num_blocks=128)


@pytest.mark.gpu
def test_chunk_buffers_are_prepared_after_host_timing(
    small_engine: LLMEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pocketserve.runtime import StepTimer
    from pocketserve.serving.engine import _Step

    engine = small_engine
    engine.config = replace(engine.config, chunked_prefill=True, max_num_batched_tokens=128)
    inside_host = False
    inside_forward = False
    original_measure = StepTimer.measure
    original_prepare = engine._prepare

    def measure(
        timer: StepTimer,
        host_fn: Callable[[], object],
        gpu_fn: Callable[[], Tensor | None],
        prepare_fn: Callable[[], None] | None = None,
    ) -> tuple[object, Tensor | None]:
        def host() -> object:
            nonlocal inside_host
            inside_host = True
            try:
                return host_fn()
            finally:
                inside_host = False

        def forward() -> Tensor | None:
            nonlocal inside_forward
            inside_forward = True
            try:
                return gpu_fn()
            finally:
                inside_forward = False

        return original_measure(timer, host, forward, prepare_fn=prepare_fn)

    def prepare(requests: list[Request]) -> _Step:
        assert not inside_host and not inside_forward
        return original_prepare(requests)

    monkeypatch.setattr(StepTimer, "measure", measure)
    monkeypatch.setattr(engine, "_prepare", prepare)
    result = engine.generate([[1] * 300], SamplingParams(max_new_tokens=1))
    assert result.generations[0].token_steps == [2]


@pytest.mark.gpu
def test_chunked_prefill_changes_no_tokens(small_engine: LLMEngine) -> None:
    engine = small_engine
    flags = engine.config
    prompt = [i % 512 for i in range(1500)]
    params = SamplingParams(max_new_tokens=4)
    reference = engine.generate([prompt], params, return_logits=True)
    engine.config = replace(flags, chunked_prefill=True)
    actual = engine.generate([prompt], params, return_logits=True)
    reference_generation = reference.generations[0]
    actual_generation = actual.generations[0]
    assert len(reference_generation.token_ids) == len(actual_generation.token_ids) == 4
    assert actual_generation.token_steps == [2, 3, 4, 5]
    assert len(actual.decode_step_gpu_ms) == 3
    assert actual.step_logits[0].shape == (4, 512)
    max_diff = 0.0
    for token, expected, logits, expected_logits in zip(
        actual_generation.token_ids,
        reference_generation.token_ids,
        actual.step_logits[0],
        reference.step_logits[0],
        strict=True,
    ):
        max_diff = max(max_diff, float((logits - expected_logits).abs().max()))
        assert max_diff < 1.0
        margin = float(expected_logits.topk(2).values.diff().abs().item())
        if token != expected:
            assert margin <= max_diff
            break


@pytest.mark.gpu
def test_returned_logits_and_decode_timings_follow_the_same_rollout(
    small_engine: LLMEngine,
) -> None:
    engine = small_engine
    result = engine.generate([[1, 2, 3]], SamplingParams(max_new_tokens=3), return_logits=True)
    generation = result.generations[0]
    assert generation.token_steps == [0, 1, 2]
    assert result.step_logits[0].dtype == torch.float32
    assert result.step_logits[0].argmax(dim=-1).tolist() == generation.token_ids
    assert len(result.step_gpu_ms) == 3
    assert len(result.decode_step_gpu_ms) == 2
    assert len(result.prefill_step_gpu_ms) == 1
    assert engine.generate([[1, 2]], SamplingParams(max_new_tokens=1)).step_logits == {}


@pytest.mark.gpu
def test_generation_concurrency_can_be_below_batch_capacity(small_engine: LLMEngine) -> None:
    engine = small_engine
    engine.config = replace(engine.config, max_batch_size=2, scheduler="static")
    result = engine.generate([[1, 2], [3, 4]], SamplingParams(max_new_tokens=2), max_concurrency=1)
    assert [g.token_steps for g in result.generations] == [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="max_concurrency"):
        engine.generate([[1]], max_concurrency=0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["fp8", "int8"])
def test_quantized_kv_cache_engine(
    small_engine: LLMEngine, dtype: Literal["fp8", "int8"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Automatic pool sizing budgets both packed values and their scales."""
    free_bytes = 64 * 1024 * 1024
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (free_bytes, free_bytes))
    flags = replace(small_engine.config, kv_dtype=dtype)
    engine = LLMEngine(flags, frozenset(), small_engine.device)
    assert isinstance(engine.cache, PagedKVCache)
    assert engine.cache.pool.dtype == {"fp8": torch.float8_e4m3fn, "int8": torch.int8}[dtype]
    dimensions = engine.model_config
    per_block = (
        dimensions.num_layers
        * 2
        * flags.block_size
        * dimensions.num_kv_heads
        * (dimensions.head_dim + 2)
    )
    assert engine.pool_free_vram_mb == 64
    assert engine.cache.num_blocks == int(free_bytes * flags.kv_pool_fraction) // per_block
    result = engine.generate([[1, 2]], SamplingParams(max_new_tokens=2))
    assert len(result.generations[0].token_ids) == 2


@pytest.mark.gpu
def test_decode_above_graph_bucket_runs_without_graph(small_engine: LLMEngine) -> None:
    engine = small_engine
    engine.config = replace(engine.config, max_batch_size=2)
    graph = DecodeGraphRunner(engine.model, engine.cache, 1, 96, engine.device)
    graph.capture_all()
    engine.graph = graph
    result = engine.generate([[1, 2], [3, 4]], SamplingParams(max_new_tokens=4))
    assert [generation.token_steps for generation in result.generations] == [
        [0, 1, 2, 3],
        [1, 2, 3, 4],
    ]
    assert len(result.decode_step_gpu_ms) == 3
