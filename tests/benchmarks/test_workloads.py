"""Behavioral tests for seeded benchmark workloads."""

import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from benchmarks.workloads import (
    interruption,
    shared_prefix_mix,
    speculative_domain,
    track_a_prompt,
    variable_mix,
)


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, Tokenizer]:
    """Build a small deterministic local conversation corpus and tokenizer."""
    words = [f"word{i}" for i in range(10000)]
    data = [{"conversations": [{"value": " ".join(words)}]}]
    path = tmp_path / "sharegpt.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="word0")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return path, tokenizer


@pytest.mark.parametrize("length", [128, 1024, 4096])
def test_track_a_prompt_has_requested_length(corpus: tuple[Path, Tokenizer], length: int) -> None:
    path, tokenizer = corpus
    assert len(track_a_prompt(length, tokenizer, seed=7, data_path=path)) == length


@pytest.mark.parametrize("domain", ["code", "qa", "creative"])
def test_speculative_domain_has_tokenized_requests(
    corpus: tuple[Path, Tokenizer], domain: str
) -> None:
    _, tokenizer = corpus
    requests = speculative_domain(tokenizer, domain)
    assert len(requests) == 8
    assert all(request.prompt_token_ids and request.max_new_tokens >= 300 for request in requests)


def test_workloads_are_reproducible(corpus: tuple[Path, Tokenizer]) -> None:
    path, tokenizer = corpus
    assert variable_mix(tokenizer, seed=42, data_path=path) == variable_mix(
        tokenizer, seed=42, data_path=path
    )


def test_variable_mix_lengths_are_within_bounds(corpus: tuple[Path, Tokenizer]) -> None:
    path, tokenizer = corpus
    requests = variable_mix(tokenizer, seed=1, data_path=path)
    assert len(requests) == 32
    assert all(
        64 <= len(request.prompt_token_ids) <= 1024 and 32 <= request.max_new_tokens <= 512
        for request in requests
    )


def test_shared_prefix_mix_shares_prefix(corpus: tuple[Path, Tokenizer]) -> None:
    path, tokenizer = corpus
    requests = shared_prefix_mix(tokenizer, seed=3, data_path=path)
    assert len(requests) == 32
    assert all(len(request.prompt_token_ids) == 1628 for request in requests)
    assert all(
        request.prompt_token_ids[:1500] == requests[0].prompt_token_ids[:1500]
        for request in requests
    )
    assert len({request.prompt_token_ids[1500] for request in requests}) == len(requests)


def test_short_conversations_are_not_joined_into_a_prompt(corpus: tuple[Path, Tokenizer]) -> None:
    path, tokenizer = corpus
    path.write_text(
        json.dumps(
            [
                {"conversations": [{"value": " ".join(["word1"] * 100)}]},
                {"conversations": [{"value": " ".join(["word2"] * 100)}]},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="128"):
        track_a_prompt(128, tokenizer, seed=2, data_path=path)


def test_interruption_arrives_at_step_80(corpus: tuple[Path, Tokenizer]) -> None:
    path, tokenizer = corpus
    requests = interruption(tokenizer, seed=5, data_path=path)
    assert len(requests) == 9
    assert all(request.arrival_step == 0 for request in requests[:8])
    assert requests[-1].arrival_step == 80
    assert len(requests[-1].prompt_token_ids) == 4096
