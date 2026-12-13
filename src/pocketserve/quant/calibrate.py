"""Collect representative linear inputs for activation-aware quantization."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import NoKVCache
from pocketserve.model.qwen3 import Qwen3Model


@torch.inference_mode()
def collect_linear_activations(
    model: Qwen3Model, prompts: Sequence[Sequence[int]]
) -> dict[str, Tensor]:
    """Record up to 512 input rows per transformer projection on the model device."""
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("calibration requires nonempty prompts")
    rows: dict[str, list[Tensor]] = {}
    counts: dict[str, int] = {}
    handles = []

    def hook_for(name: str) -> Callable[[nn.Module, tuple[Tensor, ...]], None]:
        def record(_module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            remaining = 512 - counts[name]
            if remaining > 0:
                x = inputs[0].reshape(-1, inputs[0].shape[-1])[:remaining].detach().clone()
                rows[name].append(x)
                counts[name] += x.shape[0]

        return record

    for name, linear in [*model.linears(), ("lm_head.weight", model.lm_head)]:
        rows[name] = []
        counts[name] = 0
        handles.append(linear.register_forward_pre_hook(hook_for(name)))
    device = model.embedding.weight.device
    try:
        for prompt in prompts:
            ids = torch.tensor(prompt, dtype=torch.long, device=device)
            positions = torch.arange(len(prompt), device=device)
            plan = AttentionPlan(
                torch.zeros(1, dtype=torch.long, device=device),
                torch.tensor([len(prompt)], device=device),
                torch.tensor([0, len(prompt)], device=device),
                torch.tensor([len(prompt) - 1], device=device),
                is_decode=False,
            )
            model(ids, positions, plan, NoKVCache())
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(chunks, dim=0) for name, chunks in rows.items()}
