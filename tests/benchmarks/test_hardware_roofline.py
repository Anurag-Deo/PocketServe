"""Regression coverage for hardware probes used by the benchmark runner."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from benchmarks import hardware_roofline


def test_sdpa_decode_probe_uses_boolean_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reported decode kernel must describe the static-cache masked call."""
    monkeypatch.setattr(
        hardware_roofline,
        "_attention_inputs",
        lambda q, k: (
            torch.zeros((1, 16, q, 1)),
            torch.zeros((1, 8, k, 1)),
            torch.zeros((1, 8, k, 1)),
        ),
    )
    calls = []

    def attention(q: torch.Tensor, _k: torch.Tensor, _v: torch.Tensor, **kwargs: object) -> None:
        calls.append((q.shape[2], kwargs))

    class Profiler:
        """Return one synthetic CUDA kernel event."""

        def __enter__(self) -> "Profiler":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def events(self) -> list[object]:
            return [SimpleNamespace(name="kernel", device_type=SimpleNamespace(name="CUDA"))]

    monkeypatch.setattr(hardware_roofline.F, "scaled_dot_product_attention", attention)
    monkeypatch.setattr(hardware_roofline, "sdpa_kernel", lambda *_args: nullcontext())
    monkeypatch.setattr(hardware_roofline, "profile", lambda **_kwargs: Profiler())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    _, _, label = hardware_roofline._sdpa_probe()
    decode = [kwargs for length, kwargs in calls if length == 1]
    assert decode and all(isinstance(c["attn_mask"], torch.Tensor) for c in decode)
    assert all(c["attn_mask"].dtype == torch.bool for c in decode)  # type: ignore[union-attr]
    assert "Boolean mask" in label


@pytest.mark.parametrize("default_available", [False, True])
@pytest.mark.parametrize("query_length", [1, 128])
def test_sdpa_probe_records_unavailable_masked_backends(
    monkeypatch: pytest.MonkeyPatch, default_available: bool, query_length: int
) -> None:
    """Record no-kernel failures, while reporting math when default dispatch selects it."""
    monkeypatch.setattr(
        hardware_roofline,
        "_attention_inputs",
        lambda q, k: (
            torch.zeros((1, 16, q, 1)),
            torch.zeros((1, 8, k, 1)),
            torch.zeros((1, 8, k, 1)),
        ),
    )
    active: list[object | None] = [None]

    @contextmanager
    def backend_context(backend: object) -> Iterator[None]:
        active[0] = backend
        try:
            yield
        finally:
            active[0] = None

    def attention(q: torch.Tensor, _k: torch.Tensor, _v: torch.Tensor, **_kwargs: object) -> None:
        if q.shape[2] == query_length and not (
            active[0] == hardware_roofline.SDPBackend.MATH
            or (active[0] is None and default_available)
        ):
            raise RuntimeError("No available kernel. Aborting execution.")

    class Profiler:
        """Expose the kernel selected by default dispatch."""

        def __enter__(self) -> "Profiler":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def events(self) -> list[object]:
            return [
                SimpleNamespace(
                    name="aten::_scaled_dot_product_attention_math",
                    device_type=SimpleNamespace(name="CPU"),
                ),
                SimpleNamespace(name="math_kernel", device_type=SimpleNamespace(name="CUDA")),
            ]

    monkeypatch.setattr(hardware_roofline, "sdpa_kernel", backend_context)
    monkeypatch.setattr(hardware_roofline.F, "scaled_dot_product_attention", attention)
    monkeypatch.setattr(hardware_roofline, "profile", lambda **_kwargs: Profiler())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    _, prefill, decode = hardware_roofline._sdpa_probe()
    label = decode if query_length == 1 else prefill
    assert "No available kernel" in label
    assert "FLASH_ATTENTION" in label
    if query_length == 1:
        assert "MATH" in label
    if default_available:
        assert label.startswith("MATH: math_kernel")
    else:
        assert label.startswith("unsupported: No available kernel")


def test_fp8_probe_matches_row_scales_for_prefill_and_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scalar-scale BF16-output probe cannot establish engine FP8 support."""

    class FakeTensor:
        """Track tensor shapes without allocating GPU memory."""

        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def __getitem__(self, index: slice) -> "FakeTensor":
            return FakeTensor((index.stop, self.shape[1]))  # type: ignore[arg-type]

        def t(self) -> "FakeTensor":
            return FakeTensor((self.shape[1], self.shape[0]))

        def contiguous(self) -> "FakeTensor":
            return self

        def to(self, _dtype: torch.dtype) -> "FakeTensor":
            return self

    monkeypatch.setattr(torch, "randn", lambda shape, **_kwargs: FakeTensor(shape))
    monkeypatch.setattr(torch, "ones", lambda shape, **_kwargs: FakeTensor(shape))
    calls = []
    monkeypatch.setattr(torch, "_scaled_mm", lambda a, b, **kw: calls.append((a, b, kw)))
    count = 0

    def elapsed(fn: object, _iterations: int = 200) -> float:
        nonlocal count
        count += 1
        if count > 1:
            fn()  # type: ignore[operator]
        return 1.0

    monkeypatch.setattr(hardware_roofline, "_elapsed_ms", elapsed)
    _, _, supported = hardware_roofline._matmul_throughput()
    assert supported and [call[0].shape[0] for call in calls] == [1, 4096]
    assert [call[2]["scale_a"].shape for call in calls] == [(1, 1), (4096, 1)]
    assert all(call[2]["scale_b"].shape == (1, 4096) for call in calls)
    assert all(call[2]["out_dtype"] == torch.float32 for call in calls)
