"""Measurement infrastructure: exclusive GPU use, telemetry, timing, result files."""

from collections.abc import Iterator
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from pathlib import Path

LOCK_PATH = Path.home() / ".cache" / "nano-infer" / "gpu.lock"


@contextmanager
def gpu_lock() -> Iterator[None]:
    """Hold the GPU exclusively, so concurrent work never distorts a measurement.

    The lock file lives in the Linux home directory, where file locking is reliable.
    """
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Closing the file releases the lock.
    with LOCK_PATH.open("w") as handle:
        flock(handle, LOCK_EX)
        yield
