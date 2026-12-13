"""Measurement infrastructure: exclusive GPU use, telemetry, timing, result files."""

import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fcntl import LOCK_EX, flock
from pathlib import Path
from typing import IO, Any, Literal, TypeVar

import pynvml
import torch

LOCK_PATH = Path.home() / ".cache" / "pocketserve" / "gpu.lock"

_path_locks: dict[Path, threading.RLock] = {}
_registry_lock = threading.Lock()
_held_locks: dict[tuple[Path, int, int], tuple[int, IO[str]]] = {}


def _reset_locks_after_fork() -> None:
    global _path_locks, _registry_lock, _held_locks
    # Inherited file descriptions otherwise keep the parent's flock alive in the child.
    for _, handle in _held_locks.values():
        handle.close()
    _path_locks = {}
    _registry_lock = threading.Lock()
    _held_locks = {}


os.register_at_fork(after_in_child=_reset_locks_after_fork)


@contextmanager
def gpu_lock(lock_path: Path = LOCK_PATH) -> Iterator[None]:
    """Hold an exclusive file lock, re-enterable only by its owning thread."""
    lock_path = lock_path.resolve()
    pid = os.getpid()
    owner = (lock_path, pid, threading.get_ident())
    with _registry_lock:
        mutex = _path_locks.setdefault(lock_path, threading.RLock())
    mutex.acquire()
    try:
        held = _held_locks.get(owner)
        if held is None:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            handle = lock_path.open("w")
            try:
                flock(handle, LOCK_EX)
            except BaseException:
                handle.close()
                raise
            _held_locks[owner] = (1, handle)
        else:
            depth, handle = held
            _held_locks[owner] = (depth + 1, handle)
        try:
            yield
        finally:
            if os.getpid() == pid:
                depth, handle = _held_locks[owner]
                if depth == 1:
                    del _held_locks[owner]
                    handle.close()
                else:
                    _held_locks[owner] = (depth - 1, handle)
    finally:
        if os.getpid() == pid:
            mutex.release()


@dataclass(frozen=True)
class GpuSample:
    """A point-in-time reading of the first GPU's operating conditions."""

    clock_mhz: int
    power_w: float
    temp_c: int
    used_memory_mib: int


def sample_gpu() -> GpuSample:
    """Read GPU clock, power, temperature, and used memory through NVML."""
    pynvml.nvmlInit()
    try:
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        return GpuSample(
            clock_mhz=int(pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_SM)),
            power_w=float(pynvml.nvmlDeviceGetPowerUsage(gpu)) / 1000,
            temp_c=int(pynvml.nvmlDeviceGetTemperature(gpu, pynvml.NVML_TEMPERATURE_GPU)),
            used_memory_mib=int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used) // (1024 * 1024),
        )
    finally:
        pynvml.nvmlShutdown()


@dataclass
class ResultLine:
    """One benchmark result; an absent gate result means it was not evaluated."""

    stage_id: str
    track: Literal["A", "B"]
    config_flags: dict[str, object]
    cumulative: bool
    run_id: str
    timestamp: str
    gpu_name: str
    driver_version: str
    torch_version: str
    triton_version: str
    sdpa_backend: str | None = None
    prompt_len: int | None = None
    gen_len: int | None = None
    batch_size: int | None = None
    num_requests: int | None = None
    ttft_ms: float | None = None
    e2e_p99_ms: float | None = None  # Arrival to completion.
    first_to_last_p99_ms: float | None = None
    tpot_p50_ms: float | None = None
    tpot_p99_ms: float | None = None
    itl_p99_ms: float | None = None
    decode_tok_s: float | None = None
    output_tok_s: float | None = None  # Generated tokens over workload wall time.
    total_tok_s: float | None = None  # Prompt and generated tokens over workload wall time.
    mbu_pct: float | None = None
    peak_vram_mb: float | None = None
    weights_mb: float | None = None
    kv_cache_mb: float | None = None
    kv_live_mb: float | None = None
    wasted_kv_pct: float | None = None
    max_concurrent_requests: int | None = None
    cpu_sched_p50_ms: float | None = None
    cpu_sched_p99_ms: float | None = None
    compile_time_s: float | None = None
    gpu_clock_mhz: dict[str, int] | None = None
    gpu_power_w: float | None = None
    gpu_temp_c: int | None = None
    throttled: bool | None = False
    wikitext_ppl: float | None = None
    wikitext_ppl_scope: Literal["full_stream", "quick_32_windows"] | None = None
    kl_to_oracle: float | None = None
    exact_match_pct: float | None = None
    near_ties: int | None = None
    spec_acceptance_rate: float | None = None
    prefix_cache_hit_pct: float | None = None
    num_kv_blocks: int | None = None
    pool_free_vram_mb: float | None = None
    variant: dict[str, object] | None = None
    itl_timeline_ms: list[tuple[int, float]] | None = None
    arrival_step: int | None = None
    status: Literal["measured", "capacity", "unsupported", "gate_failed"] = "measured"
    passed_gate: bool | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        """Return JSON-ready fields, omitting measurements that were not taken."""
        result = {
            key: _json_ready(value) for key, value in asdict(self).items() if value is not None
        }
        if self.gpu_clock_mhz is not None:
            before = self.gpu_clock_mhz.get("before")
            after = self.gpu_clock_mhz.get("after")
            if before is not None and after is not None:
                result["throttled"] = self.throttled or after < before * 0.9
        return result


def _json_ready(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(_json_ready(item) for item in value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def new_run_id() -> str:
    """Generate a unique ID for joining measurements from a run."""
    return uuid.uuid4().hex


def write_result(line: ResultLine, results_dir: Path) -> Path:
    """Append a result to its track's JSON-lines file and return its path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"track_{line.track.lower()}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line.to_dict()) + "\n")
    return path


@dataclass(frozen=True)
class Hardware:
    """Measured hardware ceilings and available attention implementations."""

    gpu_name: str
    copy_bandwidth_gbs: float
    bf16_tflops: float
    fp8_tflops: float | None
    scaled_mm_supported: bool
    sdpa_backends: list[str]
    sdpa_default_kernel: str
    triton_version: str
    bf16_weight_bytes: int
    int4_weight_bytes: int
    roofline_bf16_tok_s: float
    roofline_int4_tok_s: float
    sdpa_decode_kernel: str = ""
    gpu_memory_bytes: int | None = None


def load_hardware(results_dir: Path) -> Hardware:
    """Read the hardware roofline measured for this machine."""
    with (results_dir / "hardware.json").open(encoding="utf-8") as handle:
        return Hardware(**json.load(handle))


T = TypeVar("T")
T2 = TypeVar("T2")


class StepTimer:
    """Measure host scheduling and GPU work independently for each step."""

    def __init__(self) -> None:
        self._host_ms: list[float] = []
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def measure(
        self,
        host_fn: Callable[[], T],
        gpu_fn: Callable[[], T2],
        prepare_fn: Callable[[], object] | None = None,
    ) -> tuple[T, T2]:
        """Time host and GPU callbacks, excluding optional input staging from both."""
        start_ns = time.perf_counter_ns()
        host_result = host_fn()
        self._host_ms.append((time.perf_counter_ns() - start_ns) / 1_000_000)
        if prepare_fn is not None:
            prepare_fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        gpu_result = gpu_fn()
        end.record()
        self._events.append((start, end))
        return host_result, gpu_result

    def gpu_ms(self) -> list[float]:
        """Return elapsed CUDA event times, waiting for queued work to finish."""
        if self._events:
            self._events[-1][1].synchronize()
        return [start.elapsed_time(end) for start, end in self._events]

    def host_ms(self) -> list[float]:
        """Return host scheduling times in milliseconds."""
        return self._host_ms.copy()
