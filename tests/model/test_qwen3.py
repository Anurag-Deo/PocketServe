"""End-to-end Qwen3 greedy decoding tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import Tensor

from pocketserve.config import ModelConfig
from pocketserve.hub import resolve_model_dir
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import NoKVCache, StaticKVCache
from pocketserve.model.qwen3 import ModelOptions, Qwen3Model
from pocketserve.weights import load_weights

pytestmark = pytest.mark.gpu


@pytest.fixture
def model(serialise_gpu_tests: None) -> Iterator[Qwen3Model]:
    """Load the target model while the GPU lock is held."""
    directory = resolve_model_dir("Qwen/Qwen3-1.7B")
    config = ModelConfig.from_pretrained(directory)
    model = Qwen3Model(config, load_weights(directory, torch.device("cuda")))
    yield model
    # Pytest retains the yielded model until the fixture finalizer returns.
    model.to("meta")
    del model
    torch.cuda.empty_cache()


@torch.inference_mode()
def rollout(
    model: Qwen3Model,
    prompts: list[list[int]],
    steps: int,
    *,
    cached: bool,
    backend: str,
    forced_tokens: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Decode prompts, optionally following a reference continuation, and retain logits."""
    from typing import cast

    from pocketserve.config import AttnBackend

    model.options = ModelOptions(attn_backend=cast(AttnBackend, backend))
    all_tokens, all_logits = [], []
    for prompt_index, prompt in enumerate(prompts):
        ids = list(prompt)
        cache = (
            StaticKVCache(model.config, torch.device("cuda"), 1, len(prompt) + steps)
            if cached
            else NoKVCache()
        )
        generated, logits_list = [], []
        for step in range(steps):
            past = len(ids) - 1 if cached and step else 0
            current = ids[past:]
            input_ids = torch.tensor(current, device="cuda")
            positions = torch.arange(past, len(ids), device="cuda")
            plan = AttentionPlan(
                torch.tensor([past], device="cuda"),
                torch.tensor([len(current)], device="cuda"),
                torch.tensor([0, len(current)], device="cuda"),
                torch.tensor([len(current) - 1], device="cuda"),
                torch.tensor([0], device="cuda") if cached else None,
            )
            logits = model(input_ids, positions, plan, cache)[0]
            token = int(logits.argmax().item())
            ids.append(
                int(forced_tokens[prompt_index, step]) if forced_tokens is not None else token
            )
            generated.append(token)
            logits_list.append(logits.cpu())
        all_tokens.append(torch.tensor(generated))
        all_logits.append(torch.stack(logits_list))
    return torch.stack(all_tokens), torch.stack(all_logits)


@pytest.fixture
def small_model() -> Qwen3Model:
    """Build a small model with a nonstandard attention head dimension."""
    torch.manual_seed(9)
    cfg = ModelConfig("small", 8, 1, 4, 2, 4, 12, 31, 1e-6, 10000.0, False)

    def weight(*shape: int) -> Tensor:
        return (torch.randn(*shape, device="cuda") * 0.1).bfloat16()

    prefix = "model.layers.0."
    weights = {
        "model.embed_tokens.weight": weight(31, 8),
        "lm_head.weight": weight(31, 8),
        "model.norm.weight": torch.ones(8, device="cuda", dtype=torch.bfloat16),
        prefix + "input_layernorm.weight": torch.ones(8, device="cuda", dtype=torch.bfloat16),
        prefix + "post_attention_layernorm.weight": torch.ones(
            8, device="cuda", dtype=torch.bfloat16
        ),
        prefix + "self_attn.q_norm.weight": torch.ones(4, device="cuda", dtype=torch.bfloat16),
        prefix + "self_attn.k_norm.weight": torch.ones(4, device="cuda", dtype=torch.bfloat16),
        prefix + "self_attn.qkv_proj.weight": weight(32, 8),
        prefix + "self_attn.o_proj.weight": weight(8, 16),
        prefix + "mlp.gate_up_proj.weight": weight(24, 8),
        prefix + "mlp.down_proj.weight": weight(8, 12),
    }
    return Qwen3Model(cfg, weights)


def test_nonstandard_head_dimension_decodes_consistently(small_model: Qwen3Model) -> None:
    """A draft-shaped attention projection works with and without caching."""
    prompts = [[1, 2, 3, 4], [8, 7]]
    cached, _ = rollout(small_model, prompts, 5, cached=True, backend="sdpa")
    full, _ = rollout(small_model, prompts, 5, cached=False, backend="sdpa")
    eager, _ = rollout(small_model, prompts, 5, cached=True, backend="eager")
    assert torch.equal(cached, full)
    assert torch.equal(cached, eager)


@torch.inference_mode()
def test_model_decode_graph_replays_tokens_and_lengths(small_model: Qwen3Model) -> None:
    """A captured complete model decode follows live tokens, lengths, and rows."""
    device = torch.device("cuda")
    caches = [StaticKVCache(small_model.config, device, 2, 8) for _ in range(2)]
    prefill = AttentionPlan(
        torch.tensor([0, 0], device=device),
        torch.tensor([3, 3], device=device),
        torch.tensor([0, 3, 6], device=device),
        torch.tensor([2, 5], device=device),
        torch.tensor([0, 1], device=device),
        is_decode=False,
    )
    prefix = torch.tensor([1, 2, 3, 4, 5, 6], device=device)
    positions = torch.tensor([0, 1, 2, 0, 1, 2], device=device)
    for cache in caches:
        small_model(prefix, positions, prefill, cache)
    ids = torch.tensor([7, 8], device=device)
    positions = torch.tensor([3, 3], device=device)
    metadata = AttentionPlan(
        positions,
        torch.tensor([1, 1], device=device),
        torch.tensor([0, 1, 2], device=device),
        torch.tensor([0, 1], device=device),
        torch.tensor([0, 1], device=device),
        is_decode=True,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        small_model(ids, positions, metadata, caches[0])
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.cuda.graph(graph):
            actual = small_model(ids, positions, metadata, caches[0])
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    for step, rows in ((3, [0, 1]), (4, [1, 0])):
        positions.fill_(step)
        ids.copy_(torch.tensor([step + 6, step + 9], device=device))
        assert metadata.cache_rows is not None
        metadata.cache_rows.copy_(torch.tensor(rows, device=device))
        expected = small_model(ids, positions, metadata, caches[1])
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0.01)


@torch.inference_mode()
def test_unfused_projections_match_fused_logits(model: Qwen3Model) -> None:
    """Separate projections preserve all prompt logits and greedy choices."""
    directory = resolve_model_dir("Qwen/Qwen3-1.7B")
    weights = load_weights(directory, torch.device("cuda"), fuse_projections=False)
    for index in range(model.config.num_layers):
        prefix = f"model.layers.{index}."
        for name in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
        ):
            assert prefix + name + ".weight" in weights
    unfused = Qwen3Model(model.config, weights, ModelOptions(fuse_projections=False))
    ids = torch.tensor([1, 42, 17, 8], device="cuda")
    positions = torch.arange(ids.numel(), device="cuda")
    metadata = AttentionPlan(
        torch.tensor([0], device="cuda"),
        torch.tensor([4], device="cuda"),
        torch.tensor([0, 4], device="cuda"),
        positions,
    )
    expected = model(ids, positions, metadata, NoKVCache())
    actual = unfused(ids, positions, metadata, NoKVCache())
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    assert (actual - expected).abs().max().item() < 0.5


@torch.inference_mode()
def test_packed_logit_selection_and_cache_row_routing(small_model: Qwen3Model) -> None:
    """Packed prompts and reversed decode order match independent cache histories."""
    model = small_model
    device = torch.device("cuda")
    prompts = [[1, 23, 14, 8], [24, 3, 19]]
    selections = [[3, 0, 2], [2, 0]]
    tokens = [7, 12]

    def metadata(
        past: list[int], lengths: list[int], logits: list[int], rows: list[int]
    ) -> AttentionPlan:
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        return AttentionPlan(
            torch.tensor(past, device=device),
            torch.tensor(lengths, device=device),
            torch.tensor(offsets, device=device),
            torch.tensor(logits, device=device),
            torch.tensor(rows, device=device),
        )

    singles = []
    decoded = []
    for prompt, selected, token in zip(prompts, selections, tokens, strict=True):
        cache = StaticKVCache(model.config, device, 1, 8)
        ids = torch.tensor(prompt, device=device)
        singles.append(
            model(
                ids,
                torch.arange(len(prompt), device=device),
                metadata([0], [len(prompt)], selected, [0]),
                cache,
            )
        )
        decoded.append(
            model(
                torch.tensor([token], device=device),
                torch.tensor([len(prompt)], device=device),
                metadata([len(prompt)], [1], [0], [0]),
                cache,
            )
        )
    cache = StaticKVCache(model.config, device, 2, 8)
    ids = torch.tensor(prompts[0] + prompts[1], device=device)
    positions = torch.tensor(list(range(4)) + list(range(3)), device=device)
    logits = [6, 3, 4, 0, 2]
    actual = model(ids, positions, metadata([0, 0], [4, 3], logits, [1, 0]), cache)
    expected = torch.stack(
        [singles[1][0], singles[0][0], singles[1][1], singles[0][1], singles[0][2]]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.01)
    actual_decode = model(
        torch.tensor(tokens[::-1], device=device),
        torch.tensor([3, 4], device=device),
        metadata([3, 4], [1, 1], [0, 1], [0, 1]),
        cache,
    )
    torch.testing.assert_close(actual_decode, torch.cat(decoded[::-1]), rtol=0, atol=0.01)


def test_greedy_tokens_match_oracle(model: Qwen3Model) -> None:
    """The SDPA cached model passes the full oracle lossless gate."""
    from pocketserve.eval.correctness import check_lossless, load_oracle

    oracle = load_oracle(Path("results"))
    tokens, logits = rollout(model, oracle.prompts, 64, cached=True, backend="sdpa")
    report = check_lossless(tokens, logits, oracle)
    assert report.passed, report.detail


def test_cache_less_decoding_matches_static_cache(model: Qwen3Model) -> None:
    """Recomputing prefixes and static caching generate identical tokens."""
    from pocketserve.eval.correctness import load_oracle

    prompts = load_oracle(Path("results")).prompts[:2]
    cached, _ = rollout(model, prompts, 32, cached=True, backend="sdpa")
    uncached, _ = rollout(model, prompts, 32, cached=False, backend="sdpa")
    assert torch.equal(cached, uncached)


def test_eager_and_sdpa_agree_except_near_ties(model: Qwen3Model) -> None:
    """Backend disagreements on the same prefixes are bounded by logit differences."""
    from pocketserve.eval.correctness import load_oracle

    prompts = load_oracle(Path("results")).prompts[:3]
    sdpa, sdpa_logits = rollout(model, prompts, 32, cached=True, backend="sdpa")
    eager, eager_logits = rollout(
        model, prompts, 32, cached=True, backend="eager", forced_tokens=sdpa
    )
    difference = (eager_logits - sdpa_logits).abs().amax(dim=-1)
    max_difference = difference.cummax(dim=1).values
    eager_top = eager_logits.topk(2, dim=-1).values
    sdpa_top = sdpa_logits.topk(2, dim=-1).values
    margin = torch.minimum(
        eager_top[..., 0] - eager_top[..., 1], sdpa_top[..., 0] - sdpa_top[..., 1]
    )
    assert torch.all((eager == sdpa) | (margin < max_difference))
    assert difference.max().item() < 1.0
