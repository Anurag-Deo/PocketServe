"""Behavioral tests for seeded benchmark workloads."""

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from benchmarks.workloads import (
    SHAREGPT_REVISION,
    download_sharegpt,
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


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("operation is not supported", True),
        ("dtype unsupported", True),
        ("CUDA out of memory", False),
        ("invalid argument", False),
    ],
)
def test_probe_classifies_runtime_errors(message: str, expected: bool) -> None:
    from benchmarks.hardware_roofline import _is_unsupported

    assert _is_unsupported(RuntimeError(message)) is expected


def test_sdpa_probe_uses_engine_prefill_and_decode_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from benchmarks import hardware_roofline

    shapes: list[tuple[int, int]] = []
    calls: list[dict[str, object]] = []

    def inputs(query: int, context: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shapes.append((query, context))
        q = torch.zeros((2, 16, query, 2))
        k = torch.zeros((2, 8, context, 2))
        return q, k, torch.zeros_like(k)

    def attention(*args: object, **kwargs: object) -> None:
        calls.append(kwargs)

    class Profiler:
        def __enter__(self) -> "Profiler":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def events(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="kernel", device_type=SimpleNamespace(name="CUDA"))]

    monkeypatch.setattr(hardware_roofline, "_attention_inputs", inputs)
    monkeypatch.setattr(hardware_roofline, "sdpa_kernel", lambda *_: nullcontext())
    monkeypatch.setattr(hardware_roofline.F, "scaled_dot_product_attention", attention)
    monkeypatch.setattr(hardware_roofline.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(hardware_roofline, "profile", lambda **_: Profiler())
    backends, prefill, decode = hardware_roofline._sdpa_probe()
    assert shapes == [(128, 128), (1, 4096)]
    assert len(calls) == 10
    assert all(call["is_causal"] is True and call["attn_mask"] is None for call in calls[:5])
    for call in calls[5:]:
        mask = call["attn_mask"]
        assert call["is_causal"] is False
        assert isinstance(mask, torch.Tensor)
        assert mask.shape == (2, 1, 1, 4096) and mask.dtype == torch.bool
        assert mask.all()
    assert len(backends) == 4 and prefill == "kernel" and "kernel" in decode


def test_microbench_rows_record_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    from benchmarks import microbench_ops

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(microbench_ops, "gpu_lock", lambda: nullcontext())
    monkeypatch.setattr(microbench_ops.torch.cuda, "get_device_name", lambda: "Test GPU")
    monkeypatch.setattr(microbench_ops.torch, "compile", lambda fn: fn)
    monkeypatch.setattr(microbench_ops.torch, "randn", lambda *args, **kwargs: object())
    monkeypatch.setattr(microbench_ops.torch, "randn_like", lambda *args, **kwargs: object())
    monkeypatch.setattr(microbench_ops.torch, "arange", lambda *args, **kwargs: object())
    monkeypatch.setattr(microbench_ops, "_measure", lambda fn: (1.0, 2.0))
    microbench_ops.main()
    rows = [
        json.loads(line)
        for line in (tmp_path / "results/microbench.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 18 and all(row["gpu_name"] == "Test GPU" for row in rows)


def test_sdpa_probe_propagates_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    from benchmarks import hardware_roofline

    monkeypatch.setattr(hardware_roofline, "_attention_inputs", lambda *_: (None, None, None))
    monkeypatch.setattr(hardware_roofline, "sdpa_kernel", lambda *_: nullcontext())

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(hardware_roofline.F, "scaled_dot_product_attention", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        hardware_roofline._sdpa_probe()


@pytest.mark.parametrize("length", [128, 1024, 4096, 8192])
def test_track_a_prompt_has_requested_length(monkeypatch: pytest.MonkeyPatch, length: int) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    prompt = track_a_prompt(length)
    assert len(prompt) == length
    assert prompt == track_a_prompt(length)
    assert all(0 <= token < 151936 for token in prompt)


def test_track_a_prompt_rejects_unlisted_length() -> None:
    with pytest.raises(ValueError):
        track_a_prompt(129)


def test_download_records_pinned_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def download(
        repo_id: str, filename: str, *, repo_type: str, revision: str, local_dir: Path
    ) -> str:
        assert revision == SHAREGPT_REVISION
        (local_dir / filename).write_text("[]", encoding="utf-8")
        return str(local_dir / filename)

    monkeypatch.setattr("benchmarks.workloads.hf_hub_download", download)
    download_sharegpt(tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text())["revision"] == SHAREGPT_REVISION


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
    with pytest.raises(ValueError, match="1024"):
        variable_mix(tokenizer, seed=2, data_path=path)


def test_interruption_arrives_at_step_80(corpus: tuple[Path, Tokenizer]) -> None:
    path, tokenizer = corpus
    requests = interruption(tokenizer, seed=5, data_path=path)
    assert len(requests) == 9
    assert all(request.arrival_step == 0 for request in requests[:8])
    assert requests[-1].arrival_step == 80
    assert len(requests[-1].prompt_token_ids) == 4096
