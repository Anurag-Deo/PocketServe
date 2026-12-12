"""Regression coverage for hardware probes used by the benchmark runner."""

from contextlib import nullcontext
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
