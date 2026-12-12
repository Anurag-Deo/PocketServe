"""Tests for lossless oracle comparisons."""

import torch

from nano_infer.eval.correctness import Oracle, check_lossless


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
        oracle.prefill_logits,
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
    assert check_lossless(tokens, logits, oracle).passed
