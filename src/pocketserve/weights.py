"""Load and fuse Qwen checkpoint weights from safetensors files."""

from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from pocketserve.config import ModelConfig


def load_weights(
    model_dir: Path, device: torch.device, fuse_projections: bool = True
) -> dict[str, Tensor]:
    """Load BF16 tensors onto device, optionally fusing projections."""
    config = ModelConfig.from_pretrained(model_dir)
    weights: dict[str, Tensor] = {}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors files in {model_dir}")
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in shard.keys():  # noqa: SIM118
                weights[key] = shard.get_tensor(key).to(device=device, dtype=torch.bfloat16)
    if fuse_projections:
        for layer in range(config.num_layers):
            attention = f"model.layers.{layer}.self_attn."
            mlp = f"model.layers.{layer}.mlp."
            weights[attention + "qkv_proj.weight"] = torch.cat(
                [
                    weights.pop(attention + name + ".weight")
                    for name in ("q_proj", "k_proj", "v_proj")
                ],
                dim=0,
            )
            weights[mlp + "gate_up_proj.weight"] = torch.cat(
                [weights.pop(mlp + name + ".weight") for name in ("gate_proj", "up_proj")],
                dim=0,
            )
    if config.tie_word_embeddings:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    return weights
