"""FP8 projection accuracy and real-model quality tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import Tensor

from pocketserve.config import ModelConfig
from pocketserve.eval.correctness import load_oracle
from pocketserve.eval.quality import check_lossy, kl_divergence, perplexity
from pocketserve.hub import resolve_model_dir
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import NoKVCache
from pocketserve.model.layers import Linear
from pocketserve.model.qwen3 import ModelOptions, Qwen3Model
from pocketserve.runtime import gpu_lock
from pocketserve.weights import load_weights

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def models() -> Iterator[tuple[Qwen3Model, Qwen3Model]]:
    """Load the real checkpoint once and construct both execution modes."""
    with gpu_lock():
        directory = resolve_model_dir("Qwen/Qwen3-1.7B")
        config = ModelConfig.from_pretrained(directory)
        weights = load_weights(directory, torch.device("cuda"))
        reference = Qwen3Model(config, weights)
        quantized = Qwen3Model(config, weights, ModelOptions(quant="fp8"))
        del weights
    yield reference, quantized
    with gpu_lock():
        # Pytest retains the yielded tuple until the fixture finalizer returns.
        reference.to("meta")
        quantized.to("meta")
        del reference, quantized
        torch.cuda.empty_cache()


def _forward(model: Qwen3Model, prompts: list[list[int]]) -> Tensor:
    lengths = [len(prompt) for prompt in prompts]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    ids = torch.tensor([token for prompt in prompts for token in prompt], device="cuda")
    positions = torch.tensor([i for prompt in prompts for i in range(len(prompt))], device="cuda")
    plan = AttentionPlan(
        torch.zeros(len(prompts), dtype=torch.long, device="cuda"),
        torch.tensor(lengths, device="cuda"),
        torch.tensor(offsets, device="cuda"),
        torch.arange(ids.numel(), device="cuda"),
        is_decode=False,
    )
    return model(ids, positions, plan, NoKVCache())


def _wikitext_logits(model: Qwen3Model, ids: Tensor) -> Tensor:
    return _forward(model, [ids.flatten().tolist()]).cpu()


@torch.inference_mode()
def test_fp8_linear_matches_bf16() -> None:
    """Row-scaled FP8 handles different magnitudes and zero activation rows."""
    torch.manual_seed(42)
    weight = (torch.rand(64, 128, device="cuda") + 0.1).bfloat16()
    x = torch.stack(
        [
            torch.linspace(1, 30, 128, device="cuda"),
            torch.linspace(30, 1, 128, device="cuda"),
            torch.zeros(128, device="cuda"),
        ]
    ).bfloat16()
    expected = x.float() @ weight.float().T
    linear = Linear(weight)
    linear.quantize("fp8", 128)
    actual = linear(x)
    assert actual.dtype == torch.bfloat16
    assert ((actual[:2].float() - expected[:2]).abs() / expected[:2].abs()).max().item() < 0.1
    assert torch.equal(actual[2].float(), expected[2])


@torch.inference_mode()
def test_fp8_linear_replays_with_new_inputs() -> None:
    """Decode projection can be captured and replayed without a host read."""
    torch.manual_seed(11)
    weight = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    inputs = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    linear = Linear(weight)
    linear.quantize("fp8", 128)
    for _ in range(3):
        linear(inputs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = linear(inputs)
    inputs.copy_(torch.randn_like(inputs))
    graph.replay()
    expected = linear(inputs)
    torch.testing.assert_close(captured, expected)


@torch.inference_mode()
def test_fp8_preserves_logits(models: tuple[Qwen3Model, Qwen3Model]) -> None:
    """Quantized prefill stays close to BF16 on two fixed oracle prompts."""
    reference, quantized = models
    prompts = load_oracle(Path("results")).prompts[:2]
    expected = _forward(reference, prompts)
    actual = _forward(quantized, prompts)
    kl = kl_divergence(expected, actual)
    first_positions = torch.tensor(
        [
            i
            for start, prompt in ((0, prompts[0]), (len(prompts[0]), prompts[1]))
            for i in range(start, start + min(8, len(prompt)))
        ],
        device="cuda",
    )
    agreement = (
        (expected[first_positions].argmax(-1) == actual[first_positions].argmax(-1))
        .float()
        .mean()
        .item()
    )
    print(f"FP8 prefill mean KL={kl:.6f}, first-8 agreement={agreement:.6f}")
    assert kl < 0.5
    assert agreement >= 0.9


@torch.inference_mode()
def test_fp8_passes_the_lossy_gate(models: tuple[Qwen3Model, Qwen3Model]) -> None:
    """Gate against BF16 on the same eight independent WikiText windows."""
    reference, quantized = models
    oracle = load_oracle(Path("results"))
    expected = _forward(reference, oracle.prompts[:2])
    actual = _forward(quantized, oracle.prompts[:2])
    kl = kl_divergence(expected, actual)
    del expected, actual
    tokens = oracle.wikitext_tokens[: 8 * 2048]
    assert tokens.numel() == 8 * 2048
    baseline_ppl = perplexity(lambda ids: _wikitext_logits(reference, ids), tokens)
    fp8_ppl = perplexity(lambda ids: _wikitext_logits(quantized, ids), tokens)
    print(f"FP8 perplexity={fp8_ppl:.6f}, BF16 perplexity={baseline_ppl:.6f}, mean KL={kl:.6f}")
    report = check_lossy(fp8_ppl, kl, baseline_ppl)
    assert report.passed, report.detail


def test_bytes_per_decode_token_drops_with_fp8(models: tuple[Qwen3Model, Qwen3Model]) -> None:
    """FP8 storage is reflected in the model's decode traffic estimate."""
    reference, quantized = models
    assert quantized.bytes_per_decode_token() < reference.bytes_per_decode_token() * 0.65
