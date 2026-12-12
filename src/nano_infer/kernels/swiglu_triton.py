"""Fused SwiGLU with one program per token and a power-of-two block.

Eight warps were fastest among 1, 4 and 8 for both 1 and 512 tokens in
CUDA-event measurements on the RTX 5070 Laptop.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _swiglu_kernel(
    gate_up, output, input_stride: tl.constexpr, width: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    mask = col < width
    gate = tl.load(gate_up + row * input_stride + col, mask=mask, other=0).to(tl.float32)
    up = tl.load(gate_up + row * input_stride + width + col, mask=mask, other=0).to(tl.float32)
    silu = (gate * tl.sigmoid(gate)).to(gate_up.dtype.element_ty).to(tl.float32)
    tl.store(output + row * width + col, silu * up, mask=mask)


def swiglu_fused(gate_up: Tensor) -> Tensor:
    """Apply SiLU to the gate half and multiply by the up half."""
    if gate_up.ndim != 2 or gate_up.shape[1] == 0 or gate_up.shape[1] % 2:
        raise ValueError("gate_up must have shape [T, 2 * intermediate]")
    if gate_up.stride(1) != 1:
        raise ValueError("the intermediate dimension must be contiguous")
    width = gate_up.shape[1] // 2
    output = torch.empty((gate_up.shape[0], width), dtype=gate_up.dtype, device=gate_up.device)
    if gate_up.shape[0]:
        _swiglu_kernel[(gate_up.shape[0],)](
            gate_up,
            output,
            gate_up.stride(0),
            width,
            triton.next_power_of_2(width),
            num_warps=8,  # pyright: ignore[reportCallIssue]
        )
    return output
