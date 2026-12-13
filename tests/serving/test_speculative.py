"""Speculative generation and rejection sampling against small Qwen models."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from pocketserve.config import EngineConfig, ModelConfig
from pocketserve.model.attention import AttentionPlan
from pocketserve.runtime import StepTimer
from pocketserve.serving.block_manager import BlockManager
from pocketserve.serving.engine import LLMEngine
from pocketserve.serving.sampling import SamplingParams
from pocketserve.serving.speculative import SpeculativeDecoder, _accept, _resample

pytestmark = pytest.mark.gpu


def _weights(config: ModelConfig) -> dict[str, Tensor]:
    def mat(*shape: int) -> Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02

    h, d, q, k, inter, vocab = (
        config.hidden_size,
        config.head_dim,
        config.num_query_heads,
        config.num_kv_heads,
        config.intermediate_size,
        config.vocab_size,
    )
    weights = {
        "model.embed_tokens.weight": mat(vocab, h),
        "model.norm.weight": torch.ones(h, device="cuda", dtype=torch.bfloat16),
        "lm_head.weight": mat(vocab, h),
    }
    for i in range(config.num_layers):
        p = f"model.layers.{i}."
        weights[p + "self_attn.qkv_proj.weight"] = mat((q + 2 * k) * d, h)
        weights[p + "self_attn.o_proj.weight"] = mat(h, q * d)
        weights[p + "mlp.gate_up_proj.weight"] = mat(2 * inter, h)
        weights[p + "mlp.down_proj.weight"] = mat(h, inter)
        weights[p + "input_layernorm.weight"] = torch.ones(h, device="cuda", dtype=torch.bfloat16)
        weights[p + "post_attention_layernorm.weight"] = torch.ones(
            h, device="cuda", dtype=torch.bfloat16
        )
    return weights


@pytest.fixture
def make_decoders(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[], tuple[SpeculativeDecoder, LLMEngine]]:
    """Use deterministic random weights in place of checkpoint downloads."""
    target = ModelConfig("target", 256, 2, 8, 4, 128, 512, 4000, 1e-6, 10000, False)
    draft = ModelConfig("draft", 128, 2, 4, 2, 128, 256, 4000, 1e-6, 10000, False)
    torch.manual_seed(12)
    saved = {"target": _weights(target), "draft": _weights(draft)}
    monkeypatch.setattr(
        "pocketserve.serving.speculative.resolve_model_dir", lambda model_id: Path(model_id)
    )
    monkeypatch.setattr(
        "pocketserve.serving.engine.resolve_model_dir", lambda model_id: Path(model_id)
    )
    monkeypatch.setattr(
        ModelConfig, "from_pretrained", lambda path: target if path.name == "target" else draft
    )
    monkeypatch.setattr(
        "pocketserve.serving.speculative.load_weights", lambda path, device: saved[path.name]
    )
    monkeypatch.setattr(
        "pocketserve.serving.engine.load_weights", lambda path, device: saved[path.name]
    )
    config = EngineConfig(
        model_id="target",
        draft_model_id="draft",
        kv_cache="paged",
        attn_backend="triton",
        spec_decode=True,
        max_batch_size=1,
        max_seq_len=80,
        kv_pool_fraction=0.001,
        block_size=4,
    )
    return lambda graph=False: (
        SpeculativeDecoder(replace(config, cuda_graph=graph), frozenset(), num_blocks=64),
        LLMEngine(replace(config, spec_decode=False, cuda_graph=graph), frozenset(), num_blocks=64),
    )


def test_greedy_speculation_equals_target_only_decoding(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    decoder, target = make_decoders()
    prompts = [[1, 2, 3], [4, 5, 6, 7], [17, 18, 19, 20, 21]]
    params = SamplingParams(max_new_tokens=64)
    for prompt in prompts:
        verified: dict[int, Tensor] = {}
        baseline: dict[int, Tensor] = {}

        def record(store: dict[int, Tensor]) -> Callable[..., None]:
            def hook(_model: object, inputs: tuple[object, ...], output: Tensor) -> None:
                positions = inputs[1]
                plan = inputs[2]
                assert isinstance(positions, Tensor)
                assert isinstance(plan, AttentionPlan)
                for pos, row in zip(positions[plan.logit_positions].tolist(), output, strict=True):
                    store[pos] = row.detach().cpu()

            return hook

        target_hook = decoder.model.register_forward_hook(record(verified))
        baseline_hook = target.model.register_forward_hook(record(baseline))
        actual = decoder.generate([prompt], params).generations[0]
        expected = target.generate([prompt], params).generations[0]
        target_hook.remove()
        baseline_hook.remove()
        assert len(actual.token_ids) == len(expected.token_ids) == 64
        max_diff = 0.0
        for index, (token, reference) in enumerate(
            zip(actual.token_ids, expected.token_ids, strict=True)
        ):
            pos = len(prompt) + index - 1
            max_diff = max(max_diff, float((verified[pos] - baseline[pos]).abs().max()))
            assert max_diff < 1.0
            if token != reference:
                margin = float(baseline[pos].topk(2).values.diff().abs().item())
                assert margin <= max_diff, (index, margin, max_diff)
                break


def test_reused_child_block_is_never_overwritten(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    """Both models preserve a cached child when its parent was evicted."""
    decoder, _ = make_decoders()
    decoder._target_forward_count = decoder._draft_forward_count = 0
    prompt = list(range(8))
    for model, cache in (
        (decoder.model, decoder.target_cache),
        (decoder.draft_model, decoder.draft_cache),
    ):
        blocks = BlockManager(4, 4, prefix_cache=True)
        original = blocks.allocate(1, prompt)
        decoder._forward(model, cache, blocks, 1, prompt, 0, 7, StepTimer(), force_prefill=True)
        blocks.free(1)
        blocks.allocate(2, list(range(20, 32)))
        blocks.free(2)
        table = blocks.allocate(3, prompt)
        assert table[1] == original[1]
        assert blocks.computed_prefix(3) == 0
        child_before = cache.pool[:, :, table[1]].clone()
        mappings: list[list[int]] = []

        def capture(
            _model: object, inputs: tuple[object, ...], *, captured: list[list[int]] = mappings
        ) -> None:
            plan = inputs[2]
            assert isinstance(plan, AttentionPlan) and plan.slot_mapping is not None
            captured.append(plan.slot_mapping.tolist())

        hook = model.register_forward_pre_hook(capture)
        decoder._forward(model, cache, blocks, 3, prompt, 0, 7, StepTimer(), force_prefill=True)
        hook.remove()
        assert mappings == [[table[0] * 4 + i for i in range(4)] + [-1] * 4]
        torch.testing.assert_close(cache.pool[:, :, table[1]], child_before, rtol=0, atol=0)


def test_supplied_speculative_models_must_match(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    """Validate both target and draft model identity and execution flags."""
    decoder, target = make_decoders()
    with pytest.raises(ValueError, match="quant"):
        SpeculativeDecoder(
            replace(decoder.config, quant="int4_triton"), frozenset(), model=target.model
        )
    with pytest.raises(ValueError, match="model_id"):
        SpeculativeDecoder(
            decoder.config, frozenset(), model=target.model, draft_model=target.model
        )
    with pytest.raises(ValueError, match="attn_backend"):
        decoder.draft_model.options = replace(decoder.draft_model.options, attn_backend="sdpa")
        SpeculativeDecoder(
            decoder.config, frozenset(), model=target.model, draft_model=decoder.draft_model
        )


def test_decode_metrics_exclude_prompt_forwards(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    """Decode counts and GPU time omit both initial prefills."""
    decoder, _ = make_decoders()
    result = decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=5))
    assert result.decode_target_forward_count == result.target_forward_count - 1
    assert result.decode_draft_forward_count == result.draft_forward_count - 1
    assert result.decode_target_forward_count > 0
    assert result.decode_draft_forward_count > 0
    assert result.decode_gpu_ms == pytest.approx(sum(result.step_gpu_ms[2:]))


def test_requests_share_the_same_arrival_time(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later requests include queueing behind earlier speculative requests."""
    decoder, _ = make_decoders()
    clock = 0

    def forward(
        model: object,
        cache: object,
        blocks: object,
        seq_id: int,
        tokens: list[int],
        start: int,
        first_logit: int,
        timer: object,
        force_prefill: bool = False,
    ) -> Tensor:
        nonlocal clock
        clock += 1_000_000_000
        logits = torch.zeros((1, 4000), device="cuda")
        logits[0, 7] = 1
        return logits

    monkeypatch.setattr(decoder, "_forward", forward)
    monkeypatch.setattr("pocketserve.serving.speculative.time.perf_counter_ns", lambda: clock)
    result = decoder.generate([[1, 2], [3, 4]], SamplingParams(max_new_tokens=1))
    assert [generation.ttft_ms for generation in result.generations] == [1000.0, 2000.0]


def test_rejection_probability_is_min_one_p_over_q() -> None:
    target = torch.tensor([0.2, 0.8], device="cuda").expand(20000, -1)
    draft = torch.tensor([0.5, 0.5], device="cuda").expand(20000, -1)
    tokens = torch.zeros(20000, dtype=torch.long, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(19)
    assert abs(_accept(target, draft, tokens, generator).float().mean().item() - 0.4) < 0.01
    tokens.fill_(1)
    assert _accept(target, draft, tokens, generator).all().item()


def test_resampled_token_never_equals_rejected_token() -> None:
    target = torch.tensor([0.2, 0.8], device="cuda")
    draft = torch.tensor([0.5, 0.5], device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(12)
    assert all(_resample(target, draft, generator).item() == 1 for _ in range(100))
    target = torch.tensor([0.1, 0.3, 0.6], device="cuda").expand(20000, -1)
    draft = torch.tensor([0.5, 0.2, 0.3], device="cuda").expand(20000, -1)
    samples = _resample(target, draft, generator)
    assert not (samples == 0).any().item()
    assert abs((samples == 1).float().mean().item() - 0.25) < 0.01


def test_rejected_tokens_release_blocks(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder, _ = make_decoders()
    releases: list[int] = []
    for manager in (decoder.target_blocks, decoder.draft_blocks):
        original = manager.truncate

        def truncate(
            seq_id: int,
            length: int,
            *,
            original: Callable[[int, int], list[int]] = original,
            owner: BlockManager = manager,
        ) -> list[int]:
            before = len(owner.block_table(seq_id))
            table = original(seq_id, length)
            assert (
                len(table) == (length + decoder.config.block_size - 1) // decoder.config.block_size
            )
            releases.append(before - len(table))
            return table

        monkeypatch.setattr(manager, "truncate", truncate)
    decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=20))
    assert any(release > 0 for release in releases)
    assert decoder.target_blocks.num_free_blocks == decoder.target_cache.num_blocks
    assert decoder.draft_blocks.num_free_blocks == decoder.draft_cache.num_blocks


def test_acceptance_rate_is_reported(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Count proposed tokens, including those after rejection, but not bonuses."""
    decoder, _ = make_decoders()
    draft_tokens = iter([10, 11, 12, 13, 20, 21, 22, 23, 30])
    target_round = 0

    def forward(
        model: object,
        cache: object,
        blocks: object,
        seq_id: int,
        tokens: list[int],
        start: int,
        first_logit: int,
        timer: object,
        force_prefill: bool = False,
    ) -> Tensor:
        nonlocal target_round
        rows = len(tokens) - first_logit
        logits = torch.full((rows, 4000), -100.0, device="cuda")
        if model is decoder.draft_model:
            # Draft prompt prefill is not itself a proposal.
            token = 0 if len(tokens) == 3 else next(draft_tokens)
            logits[:, token] = 100
        else:
            choices = ([5], [10, 99, 0, 0, 0], [20, 21, 22, 23, 77], [88, 0], [0])[target_round]
            target_round += 1
            for row, token in enumerate(choices):
                logits[row, token] = 100
        return logits

    monkeypatch.setattr(decoder, "_forward", forward)
    result = decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=10), record_logits=True)
    assert result.generations[0].token_ids == [5, 10, 99, 20, 21, 22, 23, 77, 88, 0]
    assert result.num_draft_tokens == 9
    assert result.num_accepted_tokens == 5
    assert result.accepted_per_step == [0.25, 1.0, 0.0]
    assert sum(result.accepted_per_step[i] * n for i, n in enumerate([4, 4, 1])) / 9 == 5 / 9
    assert result.verification_emitted_tokens == 9
    assert result.step_logits[0].shape == (10, 4000)
    assert result.step_logits[0].argmax(dim=-1).tolist() == result.generations[0].token_ids


def test_first_accepted_burst_is_timed(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first verified burst, not just later rounds, contributes to decode throughput."""
    decoder, _ = make_decoders()
    clock = 0

    def forward(
        model: object,
        cache: object,
        blocks: object,
        seq_id: int,
        tokens: list[int],
        start: int,
        first_logit: int,
        timer: object,
        force_prefill: bool = False,
    ) -> Tensor:
        nonlocal clock
        # Prompt prefills take 100 seconds each; the verification round takes two.
        clock += 100_000_000_000 if len(tokens) == 3 else 2_000_000_000
        logits = torch.zeros((len(tokens) - first_logit, 4000), device="cuda")
        logits[:, 7] = 1
        return logits

    monkeypatch.setattr(decoder, "_forward", forward)
    monkeypatch.setattr("pocketserve.serving.speculative.time.perf_counter_ns", lambda: clock)
    result = decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=5))
    assert result.generations[0].token_ids == [7, 7, 7, 7, 7]
    assert result.num_draft_tokens == result.num_accepted_tokens == 3
    assert result.verification_emitted_tokens == 4
    assert result.verification_elapsed_s == 8.0


def test_input_staging_is_not_scheduler_time(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tensor construction never occurs inside a measured host callback."""
    decoder, _ = make_decoders()
    in_host = False
    original_measure = StepTimer.measure
    original_tensor = torch.tensor
    original_arange = torch.arange

    def measure(
        timer: StepTimer,
        host: Callable[..., Any],
        gpu: Callable[..., Any],
        prepare_fn: Callable[[], object] | None = None,
    ) -> Any:
        def checked_host() -> Any:
            nonlocal in_host
            in_host = True
            try:
                return host()
            finally:
                in_host = False

        return original_measure(timer, checked_host, gpu, prepare_fn=prepare_fn)

    def tensor(*args: Any, **kwargs: Any) -> Tensor:
        assert not in_host
        return original_tensor(*args, **kwargs)

    def arange(*args: Any, **kwargs: Any) -> Tensor:
        assert not in_host
        return original_arange(*args, **kwargs)

    monkeypatch.setattr(StepTimer, "measure", measure)
    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(torch, "arange", arange)
    decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=3))


def test_reuses_target_and_respects_explicit_pool_size(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared packed model is not loaded again, and both pools use the requested size."""
    decoder, target = make_decoders()
    original_load = __import__(
        "pocketserve.serving.speculative", fromlist=["load_weights"]
    ).load_weights

    def load_draft_only(path: Path, device: torch.device) -> dict[str, Tensor]:
        assert path.name == "draft"
        return original_load(path, device)

    monkeypatch.setattr("pocketserve.serving.speculative.load_weights", load_draft_only)
    shared = SpeculativeDecoder(decoder.config, frozenset(), model=target.model, num_blocks=2)
    assert shared.model is target.model
    assert shared.target_cache.num_blocks == shared.draft_cache.num_blocks == 2
    assert (
        len(shared.generate([[1, 2, 3]], SamplingParams(max_new_tokens=1)).generations[0].token_ids)
        == 1
    )

    def no_load(path: Path, device: torch.device) -> dict[str, Tensor]:
        raise AssertionError("a shared model must not reload weights")

    monkeypatch.setattr("pocketserve.serving.speculative.load_weights", no_load)
    both = SpeculativeDecoder(
        decoder.config,
        frozenset(),
        model=target.model,
        draft_model=decoder.draft_model,
        num_blocks=2,
    )
    assert both.model is target.model
    assert both.draft_model is decoder.draft_model


def test_draft_directory_can_be_pinned(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit draft snapshot is used instead of resolving the model ID again."""
    decoder, target = make_decoders()
    original_load = __import__(
        "pocketserve.serving.speculative", fromlist=["load_weights"]
    ).load_weights
    snapshot = Path("snapshot/draft")
    seen: list[Path] = []

    def load(path: Path, device: torch.device) -> dict[str, Tensor]:
        seen.append(path)
        return original_load(path, device)

    monkeypatch.setattr("pocketserve.serving.speculative.load_weights", load)
    shared = SpeculativeDecoder(
        decoder.config,
        frozenset(),
        model=target.model,
        draft_model_dir=snapshot,
        num_blocks=2,
    )
    assert shared.draft_config.model_id == "draft"
    assert seen == [snapshot]


def test_full_prompt_block_returns_terminal_token(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    """A last token needs no KV slot when no subsequent forward will read it."""
    decoder, _ = make_decoders()
    decoder.target_blocks = BlockManager(1, decoder.config.block_size)
    decoder.draft_blocks = BlockManager(1, decoder.config.block_size)
    result = decoder.generate([[1, 2, 3, 4]], SamplingParams(max_new_tokens=1))
    assert len(result.generations[0].token_ids) == 1
    assert decoder.target_blocks.num_free_blocks == decoder.draft_blocks.num_free_blocks == 1
    assert result.verification_emitted_tokens == 0
    assert result.verification_elapsed_s == 0
    assert result.target_forward_count == 1
    assert result.draft_forward_count == 0
    assert len(result.step_gpu_ms) == 1


def test_terminal_verification_token_needs_no_new_block(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    """The final verification bonus is returned without reserving its KV slot."""
    decoder, _ = make_decoders()
    decoder.target_blocks = BlockManager(1, decoder.config.block_size)
    decoder.draft_blocks = BlockManager(1, decoder.config.block_size)
    result = decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=2))
    assert len(result.generations[0].token_ids) == 2
    assert result.verification_emitted_tokens == 1
    assert result.target_forward_count + result.draft_forward_count == len(result.step_gpu_ms)
    assert decoder.target_blocks.num_free_blocks == decoder.draft_blocks.num_free_blocks == 1


def test_full_prompt_block_stops_on_eos(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    """An EOS token is returned without allocating an unused slot."""
    decoder, target = make_decoders()
    prompt = [1, 2, 3, 4]
    first = target.generate([prompt], SamplingParams(max_new_tokens=1)).generations[0].token_ids[0]
    decoder.eos_ids = frozenset({first})
    decoder.target_blocks = BlockManager(1, decoder.config.block_size)
    decoder.draft_blocks = BlockManager(1, decoder.config.block_size)
    result = decoder.generate([prompt], SamplingParams(max_new_tokens=20))
    assert result.generations[0].token_ids == [first]
    assert result.generations[0].finish_reason == "stop"
    assert result.verification_emitted_tokens == 0


def test_stops_at_end_of_sequence(
    make_decoders: Callable[[], tuple[SpeculativeDecoder, LLMEngine]],
) -> None:
    decoder, target = make_decoders()
    first = (
        target.generate([[1, 2, 3]], SamplingParams(max_new_tokens=1)).generations[0].token_ids[0]
    )
    decoder.eos_ids = frozenset({first})
    result = decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=20)).generations[0]
    assert result.token_ids == [first]
    assert result.finish_reason == "stop"


def test_captured_verification_matches_target(
    make_decoders: Callable[..., tuple[SpeculativeDecoder, LLMEngine]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder, target = make_decoders(graph=True)
    assert decoder.verification_graph is not None
    replay = decoder.verification_graph.run
    calls = 0

    def run(ids: Tensor, positions: Tensor, plan: AttentionPlan) -> Tensor:
        nonlocal calls
        calls += 1
        return replay(ids, positions, plan)

    monkeypatch.setattr(decoder.verification_graph, "run", run)
    prompt = [1, 2, 3]
    params = SamplingParams(max_new_tokens=16)
    actual = decoder.generate([prompt], params, record_logits=True)
    expected = target.generate([prompt], params, return_logits=True)
    actual_tokens = actual.generations[0].token_ids
    expected_tokens = expected.generations[0].token_ids
    actual_logits = actual.step_logits[0]
    expected_logits = expected.step_logits[0]
    max_diff = 0.0
    for index, (token, reference) in enumerate(zip(actual_tokens, expected_tokens, strict=True)):
        max_diff = max(max_diff, (actual_logits[index] - expected_logits[index]).abs().max().item())
        assert max_diff < 1.0
        if token != reference:
            margin = expected_logits[index].topk(2).values.diff().abs().item()
            assert margin <= max_diff
            break
    assert calls > 0


def test_speculative_config_validates() -> None:
    EngineConfig.for_stage("A12").validate()
