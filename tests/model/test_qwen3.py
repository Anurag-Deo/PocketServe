"""End-to-end Qwen3 greedy decoding tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import Tensor

from nano_infer.config import ModelConfig
from nano_infer.hub import resolve_model_dir
from nano_infer.model.attention import AttentionPlan
from nano_infer.model.kv_cache import NoKVCache, StaticKVCache
from nano_infer.model.qwen3 import ModelOptions, Qwen3Model
from nano_infer.weights import load_weights

pytestmark = pytest.mark.gpu


@pytest.fixture
def model(serialise_gpu_tests: None) -> Iterator[Qwen3Model]:
    """Load the target model while the GPU lock is held."""
    directory = resolve_model_dir("Qwen/Qwen3-1.7B")
    config = ModelConfig.from_pretrained(directory)
    model = Qwen3Model(config, load_weights(directory, torch.device("cuda")))
    yield model
    del model
    torch.cuda.empty_cache()


@torch.inference_mode()
def rollout(
    model: Qwen3Model, prompts: list[list[int]], steps: int, *, cached: bool, backend: str
) -> tuple[Tensor, Tensor]:
    """Decode prompts and retain each step's logits for correctness gating."""
    from typing import cast

    from nano_infer.config import AttnBackend

    model.options = ModelOptions(attn_backend=cast(AttnBackend, backend))
    all_tokens, all_logits = [], []
    for prompt in prompts:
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
            ids.append(token)
            generated.append(token)
            logits_list.append(logits.cpu())
        all_tokens.append(torch.tensor(generated))
        all_logits.append(torch.stack(logits_list))
    return torch.stack(all_tokens), torch.stack(all_logits)


def test_nonstandard_head_dimension_decodes_consistently() -> None:
    """A draft-shaped attention projection works with and without caching."""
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
    model = Qwen3Model(cfg, weights)
    prompts = [[1, 2, 3, 4], [8, 7]]
    cached, _ = rollout(model, prompts, 5, cached=True, backend="sdpa")
    full, _ = rollout(model, prompts, 5, cached=False, backend="sdpa")
    eager, _ = rollout(model, prompts, 5, cached=True, backend="eager")
    assert torch.equal(cached, full)
    assert torch.equal(cached, eager)


def test_greedy_tokens_match_oracle(model: Qwen3Model) -> None:
    """The SDPA cached model passes the full oracle lossless gate."""
    from nano_infer.eval.correctness import check_lossless, load_oracle

    oracle = load_oracle(Path("results"))
    tokens, logits = rollout(model, oracle.prompts, 64, cached=True, backend="sdpa")
    report = check_lossless(tokens, logits, oracle)
    assert report.passed, report.detail


def test_cache_less_decoding_matches_static_cache(model: Qwen3Model) -> None:
    """Recomputing prefixes and static caching generate identical tokens."""
    from nano_infer.eval.correctness import load_oracle

    prompts = load_oracle(Path("results")).prompts[:2]
    cached, _ = rollout(model, prompts, 32, cached=True, backend="sdpa")
    uncached, _ = rollout(model, prompts, 32, cached=False, backend="sdpa")
    assert torch.equal(cached, uncached)


def test_eager_and_sdpa_choose_same_tokens(model: Qwen3Model) -> None:
    """Eager and SDPA implementations agree on greedy tokens."""
    from nano_infer.eval.correctness import load_oracle

    prompts = load_oracle(Path("results")).prompts[:3]
    eager, _ = rollout(model, prompts, 32, cached=True, backend="eager")
    sdpa, _ = rollout(model, prompts, 32, cached=True, backend="sdpa")
    assert torch.equal(eager, sdpa)
