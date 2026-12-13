"""Sampling distributions and reproducibility."""

import pytest
import torch

from pocketserve.serving.sampling import SamplingParams, probabilities, sample

pytestmark = pytest.mark.gpu


def test_temperature_zero_is_greedy() -> None:
    logits = torch.tensor([[1.0, 3.0, 2.0]], device="cuda")
    assert sample(logits, SamplingParams(), torch.Generator(device="cuda")).item() == 1
    assert probabilities(logits, SamplingParams()).tolist() == [[0.0, 1.0, 0.0]]


def test_top_k_zero_keeps_all_tokens() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0]], device="cuda")
    actual = probabilities(logits, SamplingParams(temperature=1.0, top_k=0))
    torch.testing.assert_close(actual, logits.softmax(-1))


def test_top_p_keeps_smallest_prefix_above_p() -> None:
    logits = torch.log(torch.tensor([[0.4, 0.3, 0.2, 0.1]], device="cuda"))
    actual = probabilities(logits, SamplingParams(temperature=1.0, top_p=0.65))
    torch.testing.assert_close(actual, torch.tensor([[4 / 7, 3 / 7, 0, 0]], device="cuda"))


def test_same_seed_repeats() -> None:
    logits = torch.zeros((100, 8), device="cuda")
    params = SamplingParams(temperature=1.0, top_k=4)
    a = sample(logits, params, torch.Generator(device="cuda").manual_seed(7))
    b = sample(logits, params, torch.Generator(device="cuda").manual_seed(7))
    assert torch.equal(a, b)
