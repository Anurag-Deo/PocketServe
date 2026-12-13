"""Quality metrics for lossy inference stages."""

import math
from collections.abc import Callable

from torch import Tensor

from pocketserve.eval.correctness import GateReport


def perplexity(model_fn: Callable[[Tensor], Tensor], tokens: Tensor, window: int = 2048) -> float:
    """Compute next-token perplexity over independent, non-overlapping windows."""
    if tokens.ndim != 1 or window < 2:
        raise ValueError("tokens must be one-dimensional and window must be at least 2")
    total_nll = 0.0
    count = 0
    for start in range(0, tokens.numel(), window):
        ids = tokens[start : start + window]
        if ids.numel() < 2:
            continue
        log_probs = model_fn(ids.unsqueeze(0)).log_softmax(dim=-1)
        targets = ids[1:].to(log_probs.device)
        total_nll -= log_probs[:-1].gather(1, targets.unsqueeze(1)).sum().item()
        count += targets.numel()
    if count == 0:
        raise ValueError("at least two tokens must be predicted in a window")
    return math.exp(total_nll / count)


def kl_divergence(logits_p: Tensor, logits_q: Tensor) -> float:
    """Return the mean row-wise KL divergence from p to q."""
    if logits_p.shape != logits_q.shape or logits_p.ndim != 2:
        raise ValueError("logits must be two-dimensional tensors of the same shape")
    log_p = logits_p.float().log_softmax(dim=-1)
    log_q = logits_q.float().log_softmax(dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()


def check_lossy(ppl: float, kl: float, oracle_ppl: float) -> GateReport:
    """Gate a lossy stage on perplexity and mean KL divergence."""
    passed = ppl < 2 * oracle_ppl and kl < 1.0
    return GateReport(
        passed=passed,
        exact_match_pct=0.0,
        max_logit_diff=0.0,
        near_ties=0,
        detail=(
            f"Perplexity {ppl:.4g} must be below twice the oracle's {oracle_ppl:.4g}; "
            f"mean KL divergence {kl:.4g} must be below 1."
        ),
    )
