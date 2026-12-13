"""Fixtures shared by every test."""

from collections.abc import Iterator

import pytest

from pocketserve.runtime import gpu_lock


@pytest.fixture(autouse=True, scope="session")
def serialise_gpu_tests() -> Iterator[None]:
    """Hold the GPU lock for the whole test session.

    A loaded model stays on the GPU between tests, so a lock taken per test would let two processes
    each keep a model resident while only one of them runs.
    """
    with gpu_lock():
        yield
