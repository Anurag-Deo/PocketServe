"""Regression coverage for offline vLLM streaming measurements."""

import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

from benchmarks import external_vllm


def test_streaming_records_arrival_and_each_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step outputs retain arrival, first-token and inter-token timing."""

    class Engine:
        """Emit cumulative token outputs over two engine steps."""

        def __init__(self) -> None:
            self.count = 0
            self.vllm_config = SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=128)
            )

        def add_request(self, *_args: object) -> None:
            self.count = 0

        def has_unfinished_requests(self) -> bool:
            return self.count < 2

        def step(self) -> list[object]:
            self.count += 1
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=list(range(self.count)))])]

    class LLM:
        """Provide the offline engine and the warm-up interface."""

        def __init__(self, **kwargs: object) -> None:
            assert "max_num_batched_tokens" not in kwargs
            self.llm_engine = Engine()

        def generate(self, *_args: object, **_kwargs: object) -> list[object]:
            return []

        def reset_prefix_cache(self) -> bool:
            return True

        def get_metrics(self) -> list[object]:
            # Metrics polling consumes time after each output.
            next(stamps)
            return []

    modules = {
        "torch": SimpleNamespace(
            __version__="t", cuda=SimpleNamespace(get_device_name=lambda: "gpu")
        ),
        "vllm": SimpleNamespace(__version__="0.35.0", LLM=LLM, SamplingParams=lambda **kw: kw),
        "triton": SimpleNamespace(__version__="tr"),
    }
    monkeypatch.setattr(external_vllm.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(external_vllm, "_driver_version", lambda: "driver")
    stamps = iter([1.0, 2.0, 2.1, 2.2, 2.3, 2.9, 3.0])
    monkeypatch.setattr(external_vllm.time, "perf_counter", lambda: next(stamps))
    args = Namespace(
        model="m",
        enforce_eager=False,
        gpu_memory_utilization=0.8,
        concurrency=None,
        max_num_batched_tokens=None,
        per_sequence=True,
        streaming=True,
        workload_kind="variable",
    )
    result = external_vllm._run(
        args, [{"prompt_ids": [1, 2, 3], "max_new_tokens": 2, "temperature": 0.0}]
    )
    row = result["per_request"][0]
    assert row["arrival_time_s"] == 2.0
    assert row["token_times_s"] == pytest.approx([2.1, 2.3])
    assert row["ttft_ms"] == pytest.approx(100)
    assert row["per_token_times_ms"] == pytest.approx([200])
    assert row["wall_time_s"] == pytest.approx(0.3)
    assert result["arrival_policy"] == "serial_service"
    assert result["workload_kind"] == "variable"
    assert len(result["workload_sha256"]) == 64
    assert result["total_tok_s"] == pytest.approx(2.5)
    assert result["max_num_batched_tokens"] == 2048
    assert result["max_num_seqs"] == 128
    assert "max_concurrent_requests" not in result
    assert "Running concurrency was unavailable" in result["notes"]


def test_batched_streaming_measures_interleaved_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Submission time counts even when the engine can run while requests are being added."""
    clock = 10.0

    class Engine:
        def __init__(self) -> None:
            self.ids: list[str] = []
            self.count = 0
            self.vllm_config = SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_batched_tokens=512, max_num_seqs=4)
            )

        def add_request(self, request_id: str, *_args: object) -> str:
            nonlocal clock
            clock += 0.25
            self.ids.append(request_id)
            return request_id + "-internal"

        def has_unfinished_requests(self) -> bool:
            return self.count < 3

        def step(self) -> list[object]:
            nonlocal clock
            clock += 1.0
            assert len(self.ids) == 2 and len(set(self.ids)) == 2
            self.count += 1
            first, second = self.ids
            samples = [
                [(second, [7], False), (first, [1], False)],
                [(first, [1, 2], True), (second, [7, 8], False)],
                [(second, [7, 8, 9], True)],
            ]
            return [
                SimpleNamespace(
                    request_id=key,
                    finished=finished,
                    outputs=[SimpleNamespace(token_ids=tokens)],
                )
                for key, tokens, finished in samples[self.count - 1]
            ]

    class LLM:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["disable_log_stats"] is False
            assert kwargs["max_num_batched_tokens"] == 512
            self.llm_engine = Engine()

        def generate(self, *_args: object, **_kwargs: object) -> list[object]:
            return []

        def reset_prefix_cache(self) -> bool:
            return True

        def get_metrics(self) -> list[object]:
            return [
                SimpleNamespace(
                    name="vllm:num_requests_running",
                    value=[2, 1, 0][self.llm_engine.count - 1],
                )
            ]

    modules = {
        "torch": SimpleNamespace(
            __version__="t", cuda=SimpleNamespace(get_device_name=lambda: "gpu")
        ),
        "vllm": SimpleNamespace(__version__="0.35.0", LLM=LLM, SamplingParams=lambda **kw: kw),
        "triton": SimpleNamespace(__version__="tr"),
    }
    monkeypatch.setattr(external_vllm.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(external_vllm, "_driver_version", lambda: "driver")
    monkeypatch.setattr(external_vllm.time, "perf_counter", lambda: clock)
    args = Namespace(
        model="m",
        enforce_eager=False,
        gpu_memory_utilization=0.8,
        concurrency=4,
        max_num_batched_tokens=512,
        per_sequence=False,
        streaming=True,
    )
    result = external_vllm._run(
        args,
        [
            {"prompt_ids": [1, 2], "max_new_tokens": 2, "temperature": 0.0},
            {"prompt_ids": [3], "max_new_tokens": 3, "temperature": 0.0},
        ],
    )
    first, second = result["per_request"]
    assert first["arrival_time_s"] == second["arrival_time_s"] == 10.0
    assert first["token_times_s"] == [11.5, 12.5]
    assert second["token_times_s"] == [11.5, 12.5, 13.5]
    assert first["wall_time_s"] == 2.5 and second["wall_time_s"] == 3.5
    assert first["ttft_ms"] == second["ttft_ms"] == 1500.0
    assert result["arrival_policy"] == "burst_before_submission"
    assert "PocketServe" in result["notes"] and "after enqueue" in result["notes"]
    assert first["per_token_times_ms"] == [1000.0]
    assert second["per_token_times_ms"] == [1000.0, 1000.0]
    assert result["max_concurrent_requests"] == 2
    assert result["max_num_batched_tokens"] == 512
    assert result["max_num_seqs"] == 4
    assert result["output_tok_s"] == pytest.approx(5 / 3.5)
    assert result["total_tok_s"] == pytest.approx(8 / 3.5)


@pytest.mark.parametrize(
    ("extra_args", "expected"), [([], None), (["--max-num-batched-tokens", "512"], 512)]
)
def test_streaming_cli_does_not_require_per_sequence(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch, extra_args: list[str], expected: int | None
) -> None:
    """Concurrent streaming is accepted with either the default or explicit token budget."""
    from contextlib import nullcontext
    from pathlib import Path

    path = Path(str(tmp_path))
    source = path / "workload.json"
    source.write_text('[{"prompt_ids": [1], "max_new_tokens": 1, "temperature": 0}]')
    monkeypatch.setattr(external_vllm, "_gpu_lock", nullcontext)
    monkeypatch.setattr(
        external_vllm,
        "_run",
        lambda args, requests: {
            "streaming": args.streaming,
            "max_num_batched_tokens": args.max_num_batched_tokens,
        },
    )
    output = path / "result.json"
    external_vllm.main(
        ["--input", str(source), "--output", str(output), "--streaming", *extra_args]
    )
    assert json.loads(output.read_text()) == {
        "streaming": True,
        "max_num_batched_tokens": expected,
    }


@pytest.mark.parametrize("value", ["0", "-1"])
def test_cli_rejects_nonpositive_max_num_batched_tokens(value: str) -> None:
    with pytest.raises(SystemExit) as exc:
        external_vllm.main(
            ["--input", "unused.json", "--output", "unused.json", "--max-num-batched-tokens", value]
        )
    assert exc.value.code == 2


def test_workload_hash_ignores_metadata_and_normalizes_temperature(tmp_path: object) -> None:
    from pathlib import Path

    path = Path(str(tmp_path)) / "workload.json"
    path.write_text('[{"prompt_ids":[1,2],"max_new_tokens":3,"temperature":0,"stage":"A6"}]')
    first, _ = external_vllm._load_workload(path)
    path.write_text(
        '[{"workload_kind":"variable","temperature":0.0,"max_new_tokens":3,"prompt_ids":[1,2]}]'
    )
    second, kind = external_vllm._load_workload(path)
    assert kind == "variable"
    assert external_vllm._workload_sha256(first) == external_vllm._workload_sha256(second)
    second[0]["prompt_ids"] = [1, 3]
    assert external_vllm._workload_sha256(first) != external_vllm._workload_sha256(second)
