"""Tests for lossless oracle comparisons."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

import pocketserve.eval.correctness as correctness
import pocketserve.eval.quality as quality
from pocketserve.eval.correctness import Oracle, check_lossless


def _oracle(margin: float = 5.0) -> Oracle:
    logits = torch.cat((torch.tensor([margin, 0.0]), torch.full((14,), -2.0)))
    return Oracle(
        prompts=[[1]],
        prefill_logits=logits.unsqueeze(0),
        greedy_tokens=torch.zeros((1, 64), dtype=torch.int64),
        step_top_ids=torch.arange(16).expand(1, 64, 16).clone(),
        step_top_logits=logits.expand(1, 64, 16).clone(),
        wikitext_ppl=1.0,
        wikitext_tokens=torch.tensor([0, 1]),
    )


def test_oracle_builder_uses_argmax_for_tied_decode_logits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Tied BF16 logits use argmax's first-ID tie break on all steps."""

    class FakeModel:
        def to(self, device: str) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

        def __call__(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                logits=torch.ones((1, 1, 16), dtype=torch.bfloat16), past_key_values=None
            )

    dataset: Any = ModuleType("datasets")
    dataset.load_dataset = lambda *args, **kwargs: {"text": ["text"]}
    transformers: Any = ModuleType("transformers")
    transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: FakeModel()
    )
    monkeypatch.setitem(sys.modules, "datasets", dataset)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(correctness, "resolve_model_dir", lambda model_id: tmp_path)
    monkeypatch.setattr(
        correctness,
        "load_tokenizer",
        lambda path: SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[0])),
    )
    monkeypatch.setattr(correctness, "gpu_lock", nullcontext)
    monkeypatch.setattr(quality, "perplexity", lambda *args: 1.0)
    tensor = torch.tensor

    def cpu_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    oracle = correctness.build_oracle("fake", tmp_path)
    assert torch.equal(oracle.greedy_tokens, torch.zeros_like(oracle.greedy_tokens))


def test_matching_tokens_pass() -> None:
    """Matching greedy sequences pass without any near ties."""
    oracle = _oracle()
    report = check_lossless(oracle.greedy_tokens.clone(), oracle.step_top_logits.clone(), oracle)
    assert report.passed
    assert report.exact_match_pct == 100.0
    assert report.max_logit_diff == 0.0
    assert report.near_ties == 0


def test_near_tie_is_recorded_not_failed() -> None:
    """A matching-prefix noise greater than the margin excuses the first divergence."""
    oracle = _oracle(0.3)
    tokens = oracle.greedy_tokens.clone()
    tokens[0, 3] = 1
    logits = oracle.step_top_logits.clone()
    logits[0, 2, 0] -= 0.5
    report = check_lossless(tokens, logits, oracle)
    assert report.passed
    assert report.near_ties == 1
    assert report.max_logit_diff == 0.5
    assert "0.3" in report.detail and "0.5" in report.detail


def test_divergence_with_large_margin_fails() -> None:
    """A divergence with a margin greater than prefix noise fails."""
    oracle = _oracle()
    tokens = oracle.greedy_tokens.clone()
    tokens[0, 3] = 1
    logits = oracle.step_top_logits.clone()
    logits[0, 2, 0] -= 0.5
    report = check_lossless(tokens, logits, oracle)
    assert not report.passed
    assert report.exact_match_pct == 100 * 63 / 64


def test_shorter_token_sequence_is_compared_on_its_length() -> None:
    """Short sequences are judged only on the requested prefix."""
    oracle = _oracle()
    report = check_lossless(oracle.greedy_tokens[:, :4], oracle.step_top_logits[:, :4], oracle)
    assert report.passed
    assert report.exact_match_pct == 100.0


def test_noise_after_divergence_does_not_justify_near_tie() -> None:
    """Noise after divergence cannot excuse an earlier mismatch."""
    oracle = _oracle(0.3)
    tokens = oracle.greedy_tokens.clone()
    tokens[0, 3] = 1
    logits = oracle.step_top_logits.clone()
    logits[0, 4, 0] -= 0.5
    report = check_lossless(tokens, logits, oracle)
    assert not report.passed
    assert report.near_ties == 0
    assert report.max_logit_diff == 0.5


def test_noise_gathers_oracle_top_token_ids() -> None:
    """Stage logits are compared at the oracle's top token IDs."""
    oracle = _oracle(0.3)
    ids = oracle.step_top_ids.clone().flip(-1)
    values = oracle.step_top_logits.clone()
    oracle = Oracle(
        oracle.prompts,
        oracle.prefill_logits.flip(-1),
        oracle.greedy_tokens,
        ids,
        values,
        oracle.wikitext_ppl,
        oracle.wikitext_tokens,
    )
    tokens = oracle.greedy_tokens.clone()
    tokens[0, 1] = 1
    logits = torch.empty_like(values).scatter(-1, ids, values)
    logits[0, 1, 15] -= 0.5
    report = check_lossless(tokens, logits, oracle)
    assert report.passed
    assert report.max_logit_diff == 0.5
    identical = torch.empty_like(values).scatter(-1, ids, values)
    assert check_lossless(oracle.greedy_tokens, identical, oracle).max_logit_diff == 0.0


def test_infinite_divergent_logit_fails_gate() -> None:
    oracle = _oracle(0.3)
    tokens = oracle.greedy_tokens.clone()
    tokens[0, 1] = 1
    logits = oracle.step_top_logits.clone()
    logits[0, 1, 1] = float("inf")
    report = check_lossless(tokens, logits, oracle)
    assert not report.passed
    assert report.near_ties == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_prefill_logit_fails_even_with_matching_tokens(value: float) -> None:
    oracle = _oracle()
    logits = oracle.step_top_logits.clone()
    logits[0, 0, 5] = value
    report = check_lossless(oracle.greedy_tokens, logits, oracle)
    assert not report.passed
    assert "Non-finite" in report.detail


def test_prefill_difference_includes_outside_top_16() -> None:
    oracle = _oracle()
    prefill = torch.cat([oracle.prefill_logits, torch.tensor([[-10.0]])], dim=-1)
    oracle = Oracle(
        oracle.prompts,
        prefill,
        oracle.greedy_tokens,
        oracle.step_top_ids,
        oracle.step_top_logits,
        oracle.wikitext_ppl,
        oracle.wikitext_tokens,
    )
    logits = torch.cat([oracle.step_top_logits, torch.full((1, 64, 1), -10.0)], dim=-1)
    logits[0, 0, 16] = -7.0
    assert check_lossless(oracle.greedy_tokens, logits, oracle).max_logit_diff == 3.0
