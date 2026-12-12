"""Tests for result serialization, telemetry and the GPU lock."""

import json
import multiprocessing
from dataclasses import asdict
from fcntl import LOCK_EX, LOCK_NB, flock
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Literal

import pynvml
import pytest

from nano_infer.config import EngineConfig, ModelConfig
from nano_infer.runtime import ResultLine, gpu_lock, sample_gpu, write_result


def _line(track: Literal["A", "B"]) -> ResultLine:
    return ResultLine(
        stage_id="A0",
        track=track,
        config_flags={},
        cumulative=True,
        run_id="run",
        timestamp="now",
        gpu_name="gpu",
        driver_version="driver",
        torch_version="torch",
        triton_version="triton",
    )


def _hold_lock(ready: Connection, release: Connection, path: Path) -> None:
    """Hold the GPU lock until the parent says so."""
    with gpu_lock(path):
        ready.send(True)
        release.recv()


def test_bf16_weight_bytes_counts_tied_embedding_once() -> None:
    from benchmarks.hardware_roofline import weight_bytes

    config = ModelConfig(
        model_id="test",
        hidden_size=256,
        num_layers=3,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=512,
        vocab_size=1000,
        rms_norm_eps=1e-6,
        rope_theta=10000,
        tie_word_embeddings=True,
    )
    q, kv, h, intermediate = 4 * 64, 2 * 64, 256, 512
    per_layer = h * (q + 2 * kv) + q * h + 3 * h * intermediate + 2 * h + 2 * 64
    expected = 2 * (1000 * h + 3 * per_layer + h)
    bf16, int4 = weight_bytes(config)
    assert bf16 == expected == 4_055_296
    linear_elements = 3 * (h * (q + 2 * kv) + q * h + 3 * h * intermediate)
    unquantised_elements = 1000 * h + 3 * (2 * h + 2 * 64) + h
    assert (
        int4
        == linear_elements // 8 * 4 + linear_elements // 128 * 4 + unquantised_elements * 2
        == 1_456_384
    )


def test_result_line_omits_empty_fields() -> None:
    result = _line("A").to_dict()
    assert "prompt_len" not in result
    assert "e2e_p99_ms" not in result
    assert result["throttled"] is False
    assert result["notes"] == ""


def test_result_flags_clock_drop_over_ten_percent() -> None:
    line = _line("A")
    line.gpu_clock_mhz = {"before": 2000, "after": 1799}
    assert line.to_dict()["throttled"] is True
    line.gpu_clock_mhz = {"before": 2000, "after": 1800}
    assert line.to_dict()["throttled"] is False


def test_write_result_appends_to_track_file(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write_result(_line("A"), results)
    write_result(_line("A"), results)
    write_result(_line("B"), results)
    assert len((results / "track_a.jsonl").read_text().splitlines()) == 2
    assert json.loads((results / "track_b.jsonl").read_text())["track"] == "B"


def test_result_round_trip_with_engine_config(tmp_path: Path) -> None:
    line = _line("B")
    line.config_flags = asdict(EngineConfig(triton_fusions=frozenset({"swiglu", "rmsnorm"})))
    line.e2e_p99_ms = 23.5
    path = write_result(line, tmp_path)
    data = json.loads(path.read_text())
    assert data["config_flags"]["triton_fusions"] == ["rmsnorm", "swiglu"]
    assert data["e2e_p99_ms"] == 23.5


def _can_take_lock_now(path: Path) -> bool:
    """Try to take the GPU lock without waiting."""
    with path.open("w") as handle:
        try:
            flock(handle, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return False
    return True


def test_gpu_lock_is_exclusive(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    # A one-way pipe is returned as (receiving end, sending end).
    release_child, release = context.Pipe(duplex=False)
    process = context.Process(target=_hold_lock, args=(child, release_child, path))
    process.start()
    try:
        assert parent.poll(60), "the helper process did not take the lock"
        assert parent.recv() is True
        assert not _can_take_lock_now(path)
        release.send(True)
        process.join(60)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
        process.join()
        child.close()
        release.close()
        release_child.close()
    assert _can_take_lock_now(path)


def test_sample_gpu_reads_clock_power_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda index: index)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetClockInfo", lambda handle, kind: 1800)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetPowerUsage", lambda handle: 65000)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetTemperature", lambda handle, kind: 72)
    monkeypatch.setattr(
        pynvml, "nvmlDeviceGetMemoryInfo", lambda handle: type("Memory", (), {"used": 3145728})()
    )
    sample = sample_gpu()
    assert (sample.clock_mhz, sample.power_w, sample.temp_c, sample.used_memory_mib) == (
        1800,
        65.0,
        72,
        3,
    )


def test_gpu_lock_is_reentrant_within_one_process(tmp_path: Path) -> None:
    with gpu_lock(tmp_path / "lock") as outer:
        assert outer is None
        with gpu_lock(tmp_path / "lock"):
            assert (tmp_path / "lock").exists()
