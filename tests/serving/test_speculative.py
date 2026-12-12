"""Speculative generation and rejection sampling against small Qwen models."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from nano_infer.config import EngineConfig, ModelConfig
from nano_infer.model.attention import AttentionPlan
from nano_infer.serving.block_manager import BlockManager
from nano_infer.serving.engine import LLMEngine
from nano_infer.serving.sampling import SamplingParams
from nano_infer.serving.speculative import SpeculativeDecoder, _accept, _resample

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
        "nano_infer.serving.speculative.resolve_model_dir", lambda model_id: Path(model_id)
    )
    monkeypatch.setattr(
        "nano_infer.serving.engine.resolve_model_dir", lambda model_id: Path(model_id)
    )
    monkeypatch.setattr(
        ModelConfig, "from_pretrained", lambda path: target if path.name == "target" else draft
    )
    monkeypatch.setattr(
        "nano_infer.serving.speculative.load_weights", lambda path, device: saved[path.name]
    )
    monkeypatch.setattr(
        "nano_infer.serving.engine.load_weights", lambda path, device: saved[path.name]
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
        SpeculativeDecoder(replace(config, cuda_graph=graph), frozenset()),
        LLMEngine(replace(config, spec_decode=False, cuda_graph=graph), frozenset()),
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
) -> None:
    decoder, _ = make_decoders()
    result = decoder.generate([[1, 2, 3]], SamplingParams(max_new_tokens=8))
    assert result.num_draft_tokens > 0
    assert 0 <= result.num_accepted_tokens <= result.num_draft_tokens
    assert result.accepted_per_step
    assert all(0 <= value <= 1 for value in result.accepted_per_step)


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
    actual = decoder.generate([prompt], params).generations[0].token_ids
    expected = target.generate([prompt], params).generations[0].token_ids
    assert actual == expected
    assert calls > 0


def test_speculative_config_validates() -> None:
    EngineConfig.for_stage("A12").validate()
