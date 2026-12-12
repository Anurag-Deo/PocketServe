"""Greedy and truncated categorical token sampling."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingParams:
    """Sampling controls and the maximum number of generated tokens."""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 256

    def __post_init__(self) -> None:
        if self.temperature < 0 or self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("temperature and top_k must be nonnegative; top_p must be in (0, 1]")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")


def probabilities(logits: Tensor, params: SamplingParams) -> Tensor:
    """Return normalized probabilities after temperature, top-k and nucleus filtering."""
    if params.temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
    scores = logits.float() / params.temperature
    if 0 < params.top_k < scores.shape[-1]:
        values, indices = scores.topk(params.top_k, dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    if params.top_p < 1:
        sorted_scores, indices = scores.sort(dim=-1, descending=True)
        probs = sorted_scores.softmax(dim=-1)
        remove = probs.cumsum(dim=-1) - probs >= params.top_p
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, sorted_scores)
    return scores.softmax(dim=-1)


def sample(logits: Tensor, params: SamplingParams, generator: torch.Generator) -> Tensor:
    """Draw one token per row, or select the maximum when temperature is zero."""
    if params.temperature == 0:
        return logits.argmax(dim=-1)
    return torch.multinomial(probabilities(logits, params), 1, generator=generator).squeeze(-1)


def sample_many(
    logits: Tensor, params: Sequence[SamplingParams], generator: torch.Generator
) -> list[int]:
    """Batch greedy reductions, retaining the existing stochastic path and RNG order."""
    if not params:
        return []
    tokens = [0] * len(params)
    greedy = [index for index, param in enumerate(params) if param.temperature == 0]
    if greedy:
        greedy_tokens = logits[greedy].argmax(dim=-1).tolist()
        for index, token in zip(greedy, greedy_tokens, strict=True):
            tokens[index] = token
    for index, param in enumerate(params):
        if param.temperature != 0:
            tokens[index] = int(sample(logits[index : index + 1], param, generator).item())
    return tokens
