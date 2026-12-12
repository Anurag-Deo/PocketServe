"""Regression coverage for offline vLLM streaming measurements."""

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

        def add_request(self, *_args: object) -> None:
            self.count = 0

        def has_unfinished_requests(self) -> bool:
            return self.count < 2

        def step(self) -> list[object]:
            self.count += 1
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=list(range(self.count)))])]

    class LLM:
        """Provide the offline engine and the warm-up interface."""

        def __init__(self, **_kwargs: object) -> None:
            self.llm_engine = Engine()

        def generate(self, *_args: object, **_kwargs: object) -> list[object]:
            return []

        def reset_prefix_cache(self) -> bool:
            return True

    modules = {
        "torch": SimpleNamespace(
            __version__="t", cuda=SimpleNamespace(get_device_name=lambda: "gpu")
        ),
        "vllm": SimpleNamespace(__version__="0.35.0", LLM=LLM, SamplingParams=lambda **kw: kw),
        "triton": SimpleNamespace(__version__="tr"),
    }
    monkeypatch.setattr(external_vllm.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(external_vllm, "_driver_version", lambda: "driver")
    stamps = iter([1.0, 2.0, 2.1, 2.3, 2.4, 3.0])
    monkeypatch.setattr(external_vllm.time, "perf_counter", lambda: next(stamps))
    args = Namespace(
        model="m",
        enforce_eager=False,
        gpu_memory_utilization=0.8,
        concurrency=None,
        per_sequence=True,
        streaming=True,
    )
    result = external_vllm._run(
        args, [{"prompt_ids": [1, 2, 3], "max_new_tokens": 2, "temperature": 0.0}]
    )
    row = result["per_request"][0]
    assert row["arrival_time_s"] == 2.0
    assert row["token_times_s"] == pytest.approx([2.1, 2.3])
    assert row["ttft_ms"] == pytest.approx(100)
    assert row["per_token_times_ms"] == pytest.approx([200])
    assert result["total_tok_s"] == pytest.approx(2.5)
