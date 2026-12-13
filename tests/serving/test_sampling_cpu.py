"""CPU checks for batched greedy sampling and mixed sampling parameters."""

import torch

from pocketserve.serving.sampling import SamplingParams, sample, sample_many


def test_sample_many_preserves_mixed_greedy_and_stochastic_results() -> None:
    """Batching greedy rows must not change token IDs or stochastic RNG order."""
    logits = torch.tensor([[1.0, 4.0, 2.0], [0.2, 0.8, 0.1], [5.0, 1.0, 0.0], [0.1, 0.3, 0.9]])
    params = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=2),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.7, top_p=0.9),
    ]
    expected_generator = torch.Generator().manual_seed(19)
    expected = [
        sample(logits[index : index + 1], param, expected_generator).item()
        for index, param in enumerate(params)
    ]
    actual = sample_many(logits, params, torch.Generator().manual_seed(19))
    assert actual == expected


def test_sample_many_handles_no_ready_requests() -> None:
    assert sample_many(torch.empty((0, 4)), [], torch.Generator()) == []
