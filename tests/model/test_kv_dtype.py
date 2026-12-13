"""Correctness of quantised paged KV storage and attention."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from pocketserve.config import ModelConfig
from pocketserve.eval.correctness import load_oracle
from pocketserve.eval.quality import check_lossy, kl_divergence, perplexity
from pocketserve.hub import resolve_model_dir
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.paged_cache import PagedKVCache
from pocketserve.model.qwen3 import ModelOptions, Qwen3Model
from pocketserve.runtime import gpu_lock
from pocketserve.weights import load_weights

pytestmark = pytest.mark.gpu


def _config() -> ModelConfig:
    return ModelConfig("test", 32, 2, 4, 2, 8, 64, 128, 1e-6, 10000.0, True)


def _plan(past: int, length: int, *, decode: bool = False) -> AttentionPlan:
    device = "cuda"
    # Both the slot mapping and block table are noncontiguous views.
    slots = torch.full((length * 2,), -1, device=device, dtype=torch.int64)
    positions = torch.arange(past, past + length, device=device)
    slots[::2] = torch.where(positions < 16, positions + 16, positions - 16)
    table = torch.tensor([[1, 0, 0, 0]], device=device, dtype=torch.int32)[:, ::2]
    return AttentionPlan(
        torch.tensor([past], device=device),
        torch.tensor([length], device=device),
        torch.tensor([0, length], device=device),
        torch.arange(length, device=device),
        block_tables=table,
        slot_mapping=slots[::2],
        is_decode=decode,
    )


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int8])
def test_pool_bytes_halve(dtype: torch.dtype) -> None:
    """At head dimension 128, scales add at most 2% to half the BF16 pool."""
    config = replace(_config(), head_dim=128)
    base = PagedKVCache(config, torch.device("cuda"), 2)
    quant = PagedKVCache(config, torch.device("cuda"), 2, dtype=dtype)
    base_bytes = base.pool.numel() * base.pool.element_size()
    assert quant.scales is not None
    quant_bytes = quant.pool.numel() * quant.pool.element_size()
    quant_bytes += quant.scales.numel() * quant.scales.element_size()
    assert quant.allocated_kv_bytes == quant_bytes
    assert quant_bytes == base_bytes // 2 + quant.scales.numel() * 2
    assert base_bytes / 2 <= quant_bytes <= base_bytes / 2 * 1.02


def _round_trip(dtype: torch.dtype, lower: float) -> float:
    cache = PagedKVCache(_config(), torch.device("cuda"), 2, dtype=dtype)
    values = torch.linspace(lower, 30, 64, device="cuda").reshape(4, 2, 8)
    values[::2] *= -1
    cache.store(1, values, values * 0.5, _plan(0, 4))
    result = cache.pool[1, :, 1, :4].float()
    assert cache.scales is not None
    result *= cache.scales[1, :, 1, :4, :, None].float()
    expected = torch.stack((values, values * 0.5))
    return ((result - expected).abs() / expected.abs()).max().item()


def test_fp8_round_trip_relative_error() -> None:
    """FP8 retains values in the specified magnitude range."""
    assert _round_trip(torch.float8_e4m3fn, 1) < 0.1


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("magnitude", [1000.0, 0.001])
def test_scaled_extreme_values_and_attention(dtype: torch.dtype, magnitude: float) -> None:
    """Both attention paths reconstruct values beyond FP8's direct range."""
    cache = PagedKVCache(_config(), torch.device("cuda"), 2, dtype=dtype)
    values = torch.linspace(0.5, 1.0, 32, device="cuda").reshape(2, 2, 8) * magnitude
    keys = values * 0.5
    cache.store(0, keys, values, _plan(0, 2))
    assert cache.scales is not None
    actual = cache.pool[0, :, 1, :2].float() * cache.scales[0, :, 1, :2, :, None].float()
    reference = torch.stack((keys, values))
    assert (actual - reference).abs().max().item() / reference.abs().max().item() < 0.08
    query = torch.zeros((2, 4, 8), device="cuda")
    prefill = cache.attention(query, keys, values, 0, _plan(0, 2), "triton")
    decode = cache.attention(query[:1], keys[:1], values[:1], 0, _plan(1, 1, decode=True), "triton")
    expected = torch.stack((values[0], values.mean(dim=0))).repeat_interleave(2, dim=1)
    assert (prefill - expected).abs().max().item() / expected.abs().max().item() < 0.08
    assert (decode[0] - expected[1]).abs().max().item() / expected.abs().max().item() < 0.08


def test_int8_per_head_round_trip_relative_error() -> None:
    """Symmetric INT8 uses independent key and value scales per head."""
    assert _round_trip(torch.int8, 8) < 0.02


def test_int8_later_writes_preserve_previous_slots() -> None:
    """Larger later values must not alter the stored scale of earlier tokens."""
    cache = PagedKVCache(_config(), torch.device("cuda"), 2, dtype=torch.int8)
    first = torch.full((1, 2, 8), 1.0, device="cuda")
    cache.store(0, first, first * 2, _plan(0, 1))
    second = first * 5
    cache.store(0, second, second * 2, _plan(1, 1, decode=True))
    assert cache.scales is not None
    actual = cache.pool[0, :, 1, :2].float() * cache.scales[0, :, 1, :2, :, None].float()
    expected = torch.stack((torch.cat((first, second)), torch.cat((first * 2, second * 2))))
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int8])
def test_quantised_cache_matches_bf16_attention(dtype: torch.dtype) -> None:
    """Relative error reflects FP8's 6.25% step and INT8's finer resolution."""
    torch.manual_seed(11)
    bf16 = PagedKVCache(_config(), torch.device("cuda"), 2)
    quant = PagedKVCache(_config(), torch.device("cuda"), 2, dtype=dtype)
    keys = torch.randn((19, 2, 8), device="cuda", dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    query = torch.randn((19, 4, 8), device="cuda", dtype=torch.bfloat16)
    largest_error = 0.0
    largest_reference = 0.0
    for start, length, decode in [(0, 12, False), (12, 6, False), (18, 1, True)]:
        plan = _plan(start, length, decode=decode)
        k, v, q = (
            keys[start : start + length],
            values[start : start + length],
            query[start : start + length],
        )
        for cache in (bf16, quant):
            cache.store(0, k, v, plan)
        expected = bf16.attention(q, k, v, 0, plan, "triton")
        actual = quant.attention(q, k, v, 0, plan, "triton")
        largest_error = max(largest_error, (actual.float() - expected.float()).abs().max().item())
        largest_reference = max(largest_reference, expected.float().abs().max().item())
    relative_error = largest_error / largest_reference
    print(f"{dtype} attention relative max error: {relative_error:.8f}")
    assert relative_error < (0.08 if dtype == torch.float8_e4m3fn else 0.03)


@pytest.fixture(scope="module")
def checkpoint() -> Iterator[Qwen3Model]:
    """Load the real checkpoint once while holding the shared GPU lock."""
    with gpu_lock():
        directory = resolve_model_dir("Qwen/Qwen3-1.7B")
        config = ModelConfig.from_pretrained(directory)
        model = Qwen3Model(
            config,
            load_weights(directory, torch.device("cuda")),
            ModelOptions(attn_backend="triton"),
        ).eval()
    yield model
    with gpu_lock():
        # Pytest retains the yielded model until the fixture finalizer returns.
        model.to("meta")
        del model
        torch.cuda.empty_cache()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int8])
@torch.inference_mode()
def test_quantised_cache_passes_lossy_quality_gate(
    dtype: torch.dtype, checkpoint: Qwen3Model
) -> None:
    """Gate KL and WikiText perplexity instead of argmaxes distorted by BF16 ties."""
    model = checkpoint
    oracle = load_oracle(Path("results"))

    def logits(ids: Tensor, storage: torch.dtype) -> Tensor:
        ids = ids.flatten().to("cuda")
        length = ids.numel()
        blocks = (length + 15) // 16
        plan = AttentionPlan(
            torch.tensor([0], device="cuda"),
            torch.tensor([length], device="cuda"),
            torch.tensor([0, length], device="cuda"),
            torch.arange(length, device="cuda"),
            block_tables=torch.arange(blocks, device="cuda", dtype=torch.int32).unsqueeze(0),
            slot_mapping=torch.arange(length, device="cuda"),
            is_decode=length == 1,
        )
        cache = PagedKVCache(model.config, torch.device("cuda"), blocks, dtype=storage)
        return model(ids, torch.arange(length, device="cuda"), plan, cache).cpu()

    baseline = torch.cat([logits(torch.tensor(p), torch.bfloat16) for p in oracle.prompts[:2]])
    quantised = torch.cat([logits(torch.tensor(p), dtype) for p in oracle.prompts[:2]])
    kl = kl_divergence(baseline, quantised)
    agreement = (baseline.argmax(-1) == quantised.argmax(-1)).float().mean().item()
    # Eight short independent windows keep the real-model GPU test bounded.
    tokens = oracle.wikitext_tokens[: 8 * 64]
    bf16_ppl = perplexity(lambda ids: logits(ids, torch.bfloat16), tokens, window=64)
    quant_ppl = perplexity(lambda ids: logits(ids, dtype), tokens, window=64)
    report = check_lossy(quant_ppl, kl, bf16_ppl)
    print(
        f"{dtype} KL={kl:.8f}, BF16 perplexity={bf16_ppl:.6f}, "
        f"quantised perplexity={quant_ppl:.6f}, prefill argmax agreement={agreement:.6f}"
    )
    assert report.passed, report.detail
