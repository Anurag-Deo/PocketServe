"""Tests for perplexity, distribution divergence, and quality gates."""

import math

import pytest
import torch
from torch import Tensor

from pocketserve.eval.quality import check_lossy, kl_divergence, perplexity


def test_perplexity_of_zero_logits_is_vocabulary_size() -> None:
    """Uniform predictions have perplexity equal to vocabulary size."""

    def model(ids: Tensor) -> Tensor:
        return torch.zeros((ids.shape[1], 1000))

    assert perplexity(model, torch.zeros(5000, dtype=torch.int64)) == pytest.approx(1000, abs=1e-3)


def test_perplexity_ignores_the_first_token_of_each_window() -> None:
    """Each independent window predicts only its subsequent tokens."""

    def model(ids: Tensor) -> Tensor:
        return torch.tensor([[0.0, math.log(3.0)]]).repeat(ids.shape[1], 1)

    tokens = torch.tensor([0, 1, 1, 0, 1, 1])
    assert perplexity(model, tokens, window=3) == pytest.approx(4 / 3)


def test_kl_of_equal_distributions_is_zero() -> None:
    """Identical distributions have zero KL divergence."""
    logits = torch.tensor([[1.0, 2.0], [-2.0, 3.0]])
    assert kl_divergence(logits, logits) == pytest.approx(0.0, abs=1e-7)


def test_kl_matches_manual_formula() -> None:
    """KL agrees with a hand-calculated asymmetric example."""
    p = torch.log(torch.tensor([[0.75, 0.25]]))
    q = torch.log(torch.tensor([[0.5, 0.5]]))
    expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert kl_divergence(p, q) == pytest.approx(expected, abs=1e-7)


def test_lossy_gate_bounds() -> None:
    """Both lossy quality thresholds are strict."""
    assert check_lossy(19.0, 0.99, 10.0).passed
    assert not check_lossy(20.0, 0.99, 10.0).passed
    assert not check_lossy(19.0, 1.0, 10.0).passed
