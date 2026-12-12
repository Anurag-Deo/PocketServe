"""Row-scaled FP8 projections using CUDA's scaled matrix multiplication."""

import torch
from torch import Tensor, nn


class FP8Linear(nn.Module):
    """Store an FP8 weight matrix and a float32 scale per output row."""

    def __init__(self, weight: Tensor) -> None:
        """Quantize a BF16 checkpoint matrix once on the GPU."""
        super().__init__()
        if weight.ndim != 2 or not weight.is_cuda:
            raise ValueError("FP8 linear requires a two-dimensional CUDA weight")
        fp = weight.float()
        maxima = fp.abs().amax(dim=1, keepdim=True)
        scales = torch.where(maxima > 0, maxima / 448.0, 1.0)
        self.register_buffer("weight", (fp / scales).to(torch.float8_e4m3fn))
        self.register_buffer("scales", scales.T.contiguous())
        self.weight: Tensor
        self.scales: Tensor

    def forward(self, x: Tensor) -> Tensor:
        """Quantize each token row and return the FP32 product in BF16."""
        shape = x.shape[:-1]
        fp = x.reshape(-1, x.shape[-1]).float()
        maxima = fp.abs().amax(dim=1, keepdim=True)
        scales = torch.where(maxima > 0, maxima / 448.0, 1.0)
        activations = (fp / scales).to(torch.float8_e4m3fn)
        result = torch._scaled_mm(  # pyright: ignore[reportPrivateImportUsage]
            activations,
            self.weight.T,
            scale_a=scales,
            scale_b=self.scales,
            out_dtype=torch.float32,
            use_fast_accum=False,
        )
        return result.to(torch.bfloat16).reshape(*shape, -1)
