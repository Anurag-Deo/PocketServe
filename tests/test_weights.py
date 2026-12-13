"""Checkpoint loading and projection fusion tests."""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from pocketserve.config import ModelConfig
from pocketserve.hub import resolve_model_dir
from pocketserve.weights import load_weights


def test_load_synthetic_checkpoint_with_tied_output(tmp_path: Path) -> None:
    """Fuse checkpoint rows and reuse a tied output embedding on CPU."""
    config = {
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 3,
        "vocab_size": 5,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "tie_word_embeddings": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    prefix = "model.layers.0."
    tensors = {
        "model.embed_tokens.weight": torch.arange(20, dtype=torch.float32).reshape(5, 4),
        prefix + "self_attn.q_proj.weight": torch.full((8, 4), 1.0),
        prefix + "self_attn.k_proj.weight": torch.full((4, 4), 2.0),
        prefix + "self_attn.v_proj.weight": torch.full((4, 4), 3.0),
        prefix + "mlp.gate_proj.weight": torch.full((3, 4), 4.0),
        prefix + "mlp.up_proj.weight": torch.full((3, 4), 5.0),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    weights = load_weights(tmp_path, torch.device("cpu"))
    qkv = weights[prefix + "self_attn.qkv_proj.weight"]
    assert torch.equal(qkv[:, 0], torch.tensor([1] * 8 + [2] * 4 + [3] * 4, dtype=torch.bfloat16))
    gate_up = weights[prefix + "mlp.gate_up_proj.weight"]
    assert torch.equal(gate_up[:, 0], torch.tensor([4] * 3 + [5] * 3, dtype=torch.bfloat16))
    assert weights["lm_head.weight"].data_ptr() == weights["model.embed_tokens.weight"].data_ptr()
    assert all(t.dtype == torch.bfloat16 and t.device.type == "cpu" for t in weights.values())
    separate = load_weights(tmp_path, torch.device("cpu"), fuse_projections=False)
    for key in tensors:
        assert torch.equal(separate[key], tensors[key].bfloat16())
    assert prefix + "self_attn.qkv_proj.weight" not in separate
    assert prefix + "mlp.gate_up_proj.weight" not in separate


@pytest.fixture(scope="module", params=["Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"])
def checkpoint(request: pytest.FixtureRequest) -> tuple[Path, dict[str, Tensor]]:
    """Load each model once on CPU."""
    directory = resolve_model_dir(request.param)
    return directory, load_weights(directory, torch.device("cpu"))


def original(directory: Path, key: str) -> Tensor:
    """Read an individual original tensor from its checkpoint shard."""
    for path in directory.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as shard:
            if key in shard.keys():  # noqa: SIM118
                return shard.get_tensor(key)
    raise KeyError(key)


def test_fused_qkv_rows(checkpoint: tuple[Path, dict[str, Tensor]]) -> None:
    """The fused attention matrix preserves query, key, value row order."""
    directory, weights = checkpoint
    prefix = "model.layers.0.self_attn."
    expected = torch.cat(
        [original(directory, prefix + name + ".weight") for name in ("q_proj", "k_proj", "v_proj")]
    )
    assert torch.equal(weights[prefix + "qkv_proj.weight"], expected)


def test_fused_gate_up_rows(checkpoint: tuple[Path, dict[str, Tensor]]) -> None:
    """The fused MLP matrix preserves gate and up row order."""
    directory, weights = checkpoint
    prefix = "model.layers.0.mlp."
    expected = torch.cat(
        [original(directory, prefix + name + ".weight") for name in ("gate_proj", "up_proj")]
    )
    assert torch.equal(weights[prefix + "gate_up_proj.weight"], expected)


def test_tied_lm_head_shares_storage_with_embedding(
    checkpoint: tuple[Path, dict[str, Tensor]],
) -> None:
    """Tied output weights do not allocate a second embedding matrix."""
    directory, weights = checkpoint
    tied = ModelConfig.from_pretrained(directory).tie_word_embeddings
    shared = weights["lm_head.weight"].data_ptr() == weights["model.embed_tokens.weight"].data_ptr()
    assert shared == tied
