"""End-to-end serving with a small randomly initialized Qwen model."""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from pocketserve.config import EngineConfig, ModelConfig
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import KVCache
from pocketserve.serving.engine import Generation, LLMEngine
from pocketserve.serving.sampling import SamplingParams

pytestmark = pytest.mark.gpu


def _assert_trajectory(
    actual: Generation,
    expected: Generation,
    actual_logits: list[Tensor],
    expected_logits: list[Tensor],
) -> None:
    assert len(actual.token_ids) == len(expected.token_ids)
    max_diff = 0.0
    for token, reference_token, logits, reference in zip(
        actual.token_ids, expected.token_ids, actual_logits, expected_logits, strict=True
    ):
        max_diff = max(max_diff, float((logits - reference).abs().max()))
        assert max_diff < 1.0
        margin = float(reference.topk(2).values.diff().abs().item())
        if token != reference_token:
            assert margin <= max_diff
            break


def _request_logits(
    recorded: list[Tensor], generations: list[Generation], row: int, staggered: bool
) -> list[Tensor]:
    starts = list(range(len(generations))) if staggered else [0] * len(generations)
    result = []
    for token_index in range(len(generations[row].token_ids)):
        step = starts[row] + token_index
        active_before = sum(
            starts[i] <= step < starts[i] + len(generations[i].token_ids) for i in range(row)
        )
        result.append(recorded[step][active_before])
    return result


@pytest.fixture
def make_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[EngineConfig, frozenset[int]], LLMEngine]:
    """Construct engines without checkpoint downloads."""
    config = ModelConfig("random", 256, 2, 8, 4, 128, 512, 4000, 1e-6, 10000, False)
    torch.manual_seed(12)

    def weights(device: torch.device) -> dict[str, Tensor]:
        def mat(*shape: int) -> Tensor:
            return torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02

        w = {
            "model.embed_tokens.weight": mat(4000, 256),
            "model.norm.weight": torch.ones(256, device=device, dtype=torch.bfloat16),
            "lm_head.weight": mat(4000, 256),
        }
        for i in range(2):
            p = f"model.layers.{i}."
            w[p + "self_attn.qkv_proj.weight"] = mat(2048, 256)
            w[p + "self_attn.o_proj.weight"] = mat(256, 1024)
            w[p + "mlp.gate_up_proj.weight"] = mat(1024, 256)
            w[p + "mlp.down_proj.weight"] = mat(256, 512)
            w[p + "input_layernorm.weight"] = torch.ones(256, device=device, dtype=torch.bfloat16)
            w[p + "post_attention_layernorm.weight"] = torch.ones(
                256, device=device, dtype=torch.bfloat16
            )
        return w

    saved = weights(torch.device("cuda"))
    monkeypatch.setattr("pocketserve.serving.engine.resolve_model_dir", lambda _: None)
    monkeypatch.setattr("pocketserve.serving.engine.ModelConfig.from_pretrained", lambda _: config)
    monkeypatch.setattr("pocketserve.serving.engine.load_weights", lambda *args, **kwargs: saved)
    return lambda cfg, eos=frozenset(), calibration_prompts=None: LLMEngine(
        cfg, eos, torch.device("cuda"), calibration_prompts=calibration_prompts, num_blocks=512
    )


def test_small_engine_uses_explicit_capacity_when_free_memory_is_zero(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Random-model scheduling tests do not size their pools from free VRAM."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_args: (0, 0))
    config = EngineConfig(kv_cache="paged", attn_backend="triton", max_batch_size=1, max_seq_len=16)
    engine = make_engine(config, frozenset())
    result = engine.generate([[1, 2]], SamplingParams(max_new_tokens=2))
    assert result.kv.num_blocks == 512
    assert len(result.generations[0].token_ids) == 2


def test_generate_matches_single_sequence_runs(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    cfg = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        scheduler="continuous",
        max_batch_size=4,
        max_seq_len=32,
        kv_pool_fraction=0.002,
    )
    engine = make_engine(cfg, frozenset())
    prompts = [[1, 2, 3], [3, 4], [7, 8, 9, 10]]
    params = SamplingParams(max_new_tokens=4)
    recorded: list[Tensor] = []
    hook = engine.model.register_forward_hook(
        lambda _module, _inputs, output: recorded.append(output.detach().cpu())
    )
    batched = engine.generate(prompts, params)
    batch_logits = recorded.copy()
    recorded.clear()
    single = []
    single_logits = []
    for prompt in prompts:
        single.append(engine.generate([prompt], params).generations[0])
        single_logits.append(recorded.copy())
        recorded.clear()
    hook.remove()
    for row, (batched_result, single_result) in enumerate(
        zip(batched.generations, single, strict=True)
    ):
        _assert_trajectory(
            batched_result,
            single_result,
            _request_logits(batch_logits, batched.generations, row, staggered=True),
            [logits[0] for logits in single_logits[row]],
        )


def test_paged_pool_sizing_follows_largest_warmup_step(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pocketserve.model.qwen3 import Qwen3Model

    tokens_seen: list[tuple[int, list[int]]] = []
    seen_at_read: list[tuple[int, list[int]]] = []
    original_forward = Qwen3Model.forward
    original_mem_info = torch.cuda.mem_get_info

    def forward(
        model: Qwen3Model, ids: Tensor, positions: Tensor, plan: AttentionPlan, cache: KVCache
    ) -> Tensor:
        tokens_seen.append((ids.numel(), plan.tok_lens.tolist()))
        return original_forward(model, ids, positions, plan, cache)

    def mem_info(device: torch.device | None = None) -> tuple[int, int]:
        seen_at_read.append(tokens_seen[-1])
        return original_mem_info(device)

    monkeypatch.setattr(Qwen3Model, "forward", forward)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_info)
    make_engine(
        EngineConfig(
            kv_cache="paged",
            attn_backend="triton",
            scheduler="continuous",
            max_batch_size=4,
            max_seq_len=16,
            max_num_batched_tokens=16,
            kv_pool_fraction=0.002,
        ),
        frozenset(),
    )
    assert seen_at_read == [(19, [16, 1, 1, 1])]


def test_workload_warmup_uses_actual_static_batches(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    """Disjoint batches warm separately, while simultaneous prompts are padded."""
    config = EngineConfig(
        model_id="random",
        kv_cache="paged",
        attn_backend="triton",
        scheduler="static",
        max_batch_size=3,
        max_seq_len=16,
        kv_pool_fraction=0.002,
    )
    original = make_engine(config, frozenset())
    seen: list[list[int]] = []

    def capture(_model: object, inputs: tuple[object, ...]) -> None:
        plan = inputs[2]
        assert isinstance(plan, AttentionPlan)
        seen.append(plan.tok_lens.tolist())

    hook = original.model.register_forward_pre_hook(capture)
    LLMEngine(
        config,
        frozenset(),
        original.device,
        model=original.model,
        num_blocks=2,
        warmup_lengths=[[2, 3], [16]],
    )
    hook.remove()
    assert seen == [[3, 3], [16]]


def test_static_paged_reserves_decode_blocks_before_admission(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    from pocketserve.model.paged_cache import PagedKVCache
    from pocketserve.serving.block_manager import BlockManager

    config = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        scheduler="static",
        block_size=2,
        max_batch_size=2,
        max_seq_len=8,
        kv_pool_fraction=0.002,
    )
    engine = make_engine(config, frozenset())
    engine.cache = PagedKVCache(engine.model_config, engine.device, 2, block_size=2)
    engine.blocks = BlockManager(2, 2)
    result = engine.generate([[1, 2], [3, 4]], SamplingParams(max_new_tokens=2))
    assert [g.token_steps for g in result.generations] == [[0, 1], [2, 3]]
    assert [len(g.token_ids) for g in result.generations] == [2, 2]
    assert result.num_waiting_at_end == 0


def test_static_paged_warmup_uses_full_padded_batch(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pocketserve.model.qwen3 import Qwen3Model

    seen: list[list[int]] = []
    original = Qwen3Model.forward

    def forward(
        model: Qwen3Model, ids: Tensor, positions: Tensor, plan: AttentionPlan, cache: KVCache
    ) -> Tensor:
        seen.append(plan.tok_lens.tolist())
        return original(model, ids, positions, plan, cache)

    monkeypatch.setattr(Qwen3Model, "forward", forward)
    make_engine(
        EngineConfig(
            kv_cache="paged",
            attn_backend="triton",
            scheduler="static",
            max_batch_size=4,
            max_seq_len=16,
            kv_pool_fraction=0.002,
        ),
        frozenset(),
    )
    assert seen[0] == [16, 16, 16, 16]


def test_concat_reports_actual_peak_kv_allocation(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    from dataclasses import replace

    config = EngineConfig(kv_cache="static_cat", max_batch_size=2, max_seq_len=16)
    dynamic = make_engine(config, frozenset())
    static = make_engine(replace(config, kv_cache="static"), frozenset())
    params = SamplingParams(max_new_tokens=2)
    actual = dynamic.generate([[1, 2]], params)
    fixed = static.generate([[1, 2]], params)
    assert 0 < actual.kv.allocated_bytes < fixed.kv.allocated_bytes
    assert actual.kv.allocated_bytes == 3 * dynamic.model_config.kv_bytes_per_token
    assert fixed.kv.allocated_bytes == 32 * static.model_config.kv_bytes_per_token


def test_engine_can_share_model_and_set_paged_capacity(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    from pocketserve.model.paged_cache import PagedKVCache

    cfg = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        max_batch_size=1,
        max_seq_len=16,
        kv_pool_fraction=0.002,
    )
    from dataclasses import replace

    cfg = replace(cfg, model_id="random")
    original = make_engine(cfg, frozenset())
    shared = LLMEngine(cfg, frozenset(), original.device, model=original.model, num_blocks=2)
    assert shared.model is original.model
    assert isinstance(shared.cache, PagedKVCache) and shared.cache.num_blocks == 2
    result = shared.generate([[1, 2]], SamplingParams(max_new_tokens=3))
    assert result.decode_step_indices == [1, 2]
    assert result.peak_concurrent_requests == 1
    assert result.decode_elapsed_s > 0
    assert result.decode_emitted_tokens == 2


def test_uncached_generation_reports_decode_steps(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    engine = make_engine(
        EngineConfig(kv_cache="none", attn_backend="eager", max_batch_size=1, max_seq_len=16),
        frozenset(),
    )
    result = engine.generate([[1, 2]], SamplingParams(max_new_tokens=3))
    assert result.decode_step_indices == [1, 2]
    assert len(result.decode_step_gpu_ms) == 2
    assert result.decode_emitted_tokens == 2


def test_awq_engine_calibrates_and_generates(
    make_engine: Callable[..., LLMEngine],
) -> None:
    engine = make_engine(
        EngineConfig(quant="int4_naive", int4_method="awq", max_batch_size=1, max_seq_len=16),
        frozenset(),
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    )
    result = engine.generate([[1, 2]], SamplingParams(max_new_tokens=2))
    assert len(result.generations[0].token_ids) == 2
    assert all(0 <= token < 4000 for token in result.generations[0].token_ids)


def test_stops_at_end_of_sequence(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    cfg = EngineConfig(max_batch_size=1, max_seq_len=16)
    engine = make_engine(cfg, frozenset(range(4000)))
    result = engine.generate([[1, 2]], SamplingParams(max_new_tokens=5)).generations[0]
    assert len(result.token_ids) == 1
    assert result.token_ids[-1] in engine.eos_ids
    assert result.finish_reason == "stop"


def test_stops_at_max_new_tokens(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    engine = make_engine(EngineConfig(max_batch_size=1, max_seq_len=16), frozenset())
    result = engine.generate([[1, 2]], SamplingParams(max_new_tokens=3)).generations[0]
    assert len(result.token_ids) == 3
    assert result.finish_reason == "length"


def test_generation_is_cut_at_max_seq_len(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    engine = make_engine(EngineConfig(max_batch_size=1, max_seq_len=4096), frozenset())
    result = engine.generate([[1] * 4000], SamplingParams(max_new_tokens=256)).generations[0]
    assert len(result.token_ids) == 96
    assert result.finish_reason == "length"


def test_ttft_and_itl_are_positive_and_ordered(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    engine = make_engine(
        EngineConfig(max_batch_size=2, max_seq_len=16, scheduler="static"), frozenset()
    )
    result = engine.generate(
        [[1, 2], [3, 4]], SamplingParams(max_new_tokens=3), arrival_steps=[0, 2]
    )
    assert all(
        g.ttft_ms > 0 and len(g.itl_ms) == 2 and all(x > 0 for x in g.itl_ms)
        for g in result.generations
    )
    latencies = [sum(g.itl_ms) for g in result.generations]
    assert min(latencies) <= result.e2e_p99_ms <= max(latencies)


def test_wasted_pct_static_vs_paged(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    prompts = [[1] * 64, [2] * 512]
    sampling = SamplingParams(max_new_tokens=2)
    static = make_engine(
        EngineConfig(max_batch_size=8, max_seq_len=520, scheduler="static"), frozenset()
    )
    static_result = static.generate(prompts, sampling)
    paged = make_engine(
        EngineConfig(
            kv_cache="paged",
            attn_backend="triton",
            scheduler="static",
            max_batch_size=8,
            max_seq_len=520,
            kv_pool_fraction=0.002,
        ),
        frozenset(),
    )
    paged_result = paged.generate(prompts, sampling)
    assert static_result.kv.wasted_pct > paged_result.kv.wasted_pct
    assert paged_result.kv.num_blocks > 0
    assert 0 < paged_result.kv.live_tokens <= paged_result.kv.allocated_slots


def test_padded_host_preparation_is_timed(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU planning counts as scheduling but staging does not."""
    from pocketserve.runtime import StepTimer
    from pocketserve.serving.request import Request
    from pocketserve.serving.scheduler import Scheduler

    engine = make_engine(
        EngineConfig(scheduler="static", max_batch_size=2, max_seq_len=16), frozenset()
    )
    scheduler = Scheduler(None, engine.config)
    scheduler.add(Request(0, [1, 2], SamplingParams()))
    scheduler.add(Request(1, [3, 4, 5, 6], SamplingParams()))
    clock = 0
    prepare_host, stage = engine._prepare_host, engine._stage

    def host(requests: list[Request]):
        nonlocal clock
        result = prepare_host(requests)
        clock += 7_000_000
        return result

    def staging(plan):
        nonlocal clock
        clock += 100_000_000
        return stage(plan)

    monkeypatch.setattr("pocketserve.runtime.time.perf_counter_ns", lambda: clock)
    monkeypatch.setattr(engine, "_prepare_host", host)
    monkeypatch.setattr(engine, "_stage", staging)
    timer = StepTimer()
    prepared, _ = engine._timed_step(scheduler, 0, timer)
    assert prepared is not None and prepared.plan.tok_lens.tolist() == [4, 4]
    assert timer.host_ms() == [7.0]


@pytest.mark.parametrize("paged", [False, True])
def test_finished_static_rows_are_not_live_kv(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine], paged: bool
) -> None:
    """A finished row remains reserved but does not contribute live slots."""
    config = EngineConfig(
        kv_cache="paged" if paged else "static",
        attn_backend="triton" if paged else "sdpa",
        scheduler="static",
        max_batch_size=2,
        max_seq_len=16,
        block_size=4,
        kv_pool_fraction=0.002,
    )
    engine = make_engine(config, frozenset())
    result = engine.generate(
        [[1, 2], [3, 4]], [SamplingParams(max_new_tokens=1), SamplingParams(max_new_tokens=4)]
    )
    assert result.kv.live_tokens == 5
    assert result.kv.allocated_slots > result.kv.live_tokens


def test_chunked_prefill_live_kv_tracks_completed_chunks(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    """The admitted but not yet computed prompt does not occupy live KV."""
    config = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        scheduler="continuous",
        chunked_prefill=True,
        max_num_batched_tokens=2,
        max_batch_size=1,
        max_seq_len=16,
        block_size=4,
        kv_pool_fraction=0.002,
    )
    engine = make_engine(config, frozenset())
    assert engine.blocks is not None
    live: list[int] = []

    def capture(_model: object, _inputs: tuple[object, ...]) -> None:
        assert engine.blocks is not None
        live.append(engine.blocks.live_tokens())

    hook = engine.model.register_forward_pre_hook(capture)
    result = engine.generate([[1, 2, 3, 4, 5, 6]], SamplingParams(max_new_tokens=1))
    hook.remove()
    assert live == [0, 2, 4]
    assert result.kv.live_tokens == 6
    assert result.kv.allocated_slots == 8


def test_shared_model_must_match_engine_options(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    """Reusing BF16 weights for an INT4-labelled run is rejected."""
    from dataclasses import replace

    config = EngineConfig(model_id="random", max_batch_size=1, max_seq_len=16)
    engine = make_engine(config, frozenset())
    with pytest.raises(ValueError, match="quant"):
        LLMEngine(
            replace(config, quant="int4_naive"), frozenset(), engine.device, model=engine.model
        )
    with pytest.raises(ValueError, match="model_id"):
        LLMEngine(replace(config, model_id="other"), frozenset(), engine.device, model=engine.model)


def test_static_prefill_pads_to_longest_prompt(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    engine = make_engine(
        EngineConfig(scheduler="static", max_batch_size=2, max_seq_len=16), frozenset()
    )
    lengths: list[list[int]] = []

    def record(_module: object, inputs: tuple[object, ...]) -> None:
        plan = inputs[2]
        assert isinstance(plan, AttentionPlan)
        lengths.append(plan.tok_lens.tolist())

    hook = engine.model.register_forward_pre_hook(record)
    engine.generate([[1, 2], [3, 4, 5, 6]], SamplingParams(max_new_tokens=1))
    hook.remove()
    assert lengths == [[4, 4]]


@pytest.mark.parametrize("paged", [False, True])
def test_static_padded_prefill_matches_single_requests(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
    paged: bool,
) -> None:
    config = EngineConfig(
        kv_cache="paged" if paged else "static",
        attn_backend="triton" if paged else "sdpa",
        scheduler="static",
        max_batch_size=2,
        max_seq_len=16,
        kv_pool_fraction=0.002,
    )
    engine = make_engine(config, frozenset())
    prompts = [[1, 2], [3, 4, 5, 6]]
    recorded: list[Tensor] = []
    hook = engine.model.register_forward_hook(
        lambda _module, _inputs, output: recorded.append(output.detach().cpu())
    )
    params = SamplingParams(max_new_tokens=2)
    batched = engine.generate(prompts, params)
    batch_logits = recorded.copy()
    for row, prompt in enumerate(prompts):
        recorded.clear()
        single = engine.generate([prompt], params)
        _assert_trajectory(
            batched.generations[row],
            single.generations[0],
            [logits[row] for logits in batch_logits],
            [logits[0] for logits in recorded],
        )
    hook.remove()


def test_prefix_cache_reuses_computed_prompt(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
) -> None:
    cfg = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        scheduler="continuous",
        prefix_cache=True,
        block_size=16,
        max_batch_size=2,
        max_seq_len=64,
        kv_pool_fraction=0.002,
    )
    engine = make_engine(cfg, frozenset())
    prompt = list(range(32))
    recorded: list[Tensor] = []
    hook = engine.model.register_forward_hook(
        lambda _module, _inputs, output: recorded.append(output.detach().cpu())
    )
    first = engine.generate([prompt], SamplingParams(max_new_tokens=2))
    first_logits = [x[0] for x in recorded]
    recorded.clear()
    second = engine.generate([prompt], SamplingParams(max_new_tokens=2))
    second_logits = [x[0] for x in recorded]
    hook.remove()
    _assert_trajectory(second.generations[0], first.generations[0], second_logits, first_logits)
    assert second.kv.cache_hit_pct is not None and second.kv.cache_hit_pct > 0


@pytest.mark.parametrize("paged", [False, True])
def test_cuda_graph_matches_eager_with_finished_rows(
    make_engine: Callable[[EngineConfig, frozenset[int]], LLMEngine],
    paged: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    config = EngineConfig(
        kv_cache="paged" if paged else "static",
        attn_backend="triton" if paged else "sdpa",
        scheduler="continuous" if paged else "static",
        max_batch_size=4,
        max_seq_len=16,
        kv_pool_fraction=0.002,
    )
    engine = make_engine(config, frozenset())
    prompts = [[1, 2], [3, 4], [5, 6], [7, 8]]
    params = [
        SamplingParams(max_new_tokens=1),
        SamplingParams(max_new_tokens=3),
        SamplingParams(max_new_tokens=3),
        SamplingParams(max_new_tokens=3),
    ]
    eager_logits: list[Tensor] = []
    hook = engine.model.register_forward_hook(
        lambda _module, _inputs, output: eager_logits.append(output.detach().cpu())
    )
    expected = engine.generate(prompts, params)
    hook.remove()
    graph_engine = make_engine(replace(config, cuda_graph=True), frozenset())
    assert graph_engine.graph is not None
    graph_logits: list[Tensor] = []
    hook = graph_engine.model.register_forward_hook(
        lambda _module, _inputs, output: graph_logits.append(output.detach().cpu())
    )
    run = graph_engine.graph.run

    def record_graph(
        ids: Tensor, positions: Tensor, plan: AttentionPlan, padding_rows: list[int] | None = None
    ) -> Tensor:
        result = run(ids, positions, plan, padding_rows)
        graph_logits.append(result.detach().cpu())
        return result

    monkeypatch.setattr(graph_engine.graph, "run", record_graph)
    actual = graph_engine.generate(prompts, params)
    hook.remove()
    for row, (actual_generation, expected_generation) in enumerate(
        zip(actual.generations, expected.generations, strict=True)
    ):
        _assert_trajectory(
            actual_generation,
            expected_generation,
            _request_logits(graph_logits, actual.generations, row, staggered=paged),
            _request_logits(eager_logits, expected.generations, row, staggered=paged),
        )
