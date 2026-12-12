"""CPU coverage for the batch-invariance logit comparison."""

import pytest
import torch

from benchmarks.batch_invariance import compare_outputs, validate_finite_logits


def test_comparison_stops_after_first_divergent_token() -> None:
    alone_logits = torch.tensor([[5.0, 1.0, 0.0], [0.0, 4.0, 3.0], [100.0, 0.0, 0.0]])
    batch_logits = torch.tensor([[5.5, 1.0, 0.0], [0.0, 3.5, 4.0], [0.0, 100.0, 0.0]])
    result = compare_outputs([0, 1, 0], alone_logits, [0, 2, 1], batch_logits)

    assert result["max_logit_diff"] == pytest.approx(1.0)
    assert result["compared_positions"] == 2
    assert result["first_divergence"] == {
        "step": 1,
        "alone_token_id": 1,
        "batch_token_id": 2,
        "alone_margin": 1.0,
        "batch_margin": 0.5,
    }


def test_comparison_without_divergence_includes_all_positions() -> None:
    alone_logits = torch.tensor([[3.0, 1.0], [0.0, 4.0]])
    batch_logits = torch.tensor([[3.25, 1.0], [0.0, 5.0]])
    result = compare_outputs([0, 1], alone_logits, [0, 1], batch_logits)

    assert result["max_logit_diff"] == pytest.approx(1.0)
    assert result["compared_positions"] == 2
    assert result["first_divergence"] is None


def test_comparison_rejects_nonfinite_logits_after_divergence() -> None:
    alone_logits = torch.tensor([[2.0, 1.0], [float("nan"), 0.0]])
    batch_logits = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        compare_outputs([0, 0], alone_logits, [1, 1], batch_logits)


def test_nonfinite_logits_in_other_batch_rows_are_rejected() -> None:
    logits = {7: torch.tensor([[1.0, 2.0]]), 0: torch.tensor([[float("inf"), 0.0]])}
    with pytest.raises(ValueError, match="finite"):
        validate_finite_logits(logits)
