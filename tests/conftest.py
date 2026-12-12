"""Fixtures shared by every test."""

from collections.abc import Iterator

import pytest

from nano_infer.runtime import gpu_lock


@pytest.fixture(autouse=True)
def serialise_gpu_tests(request: pytest.FixtureRequest) -> Iterator[None]:
    """Hold the GPU lock for every test marked `gpu`."""
    if "gpu" not in request.node.keywords:
        yield
        return
    with gpu_lock():
        yield
