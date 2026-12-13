"""Tests for model and ablation configuration."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pocketserve.config import EngineConfig, KvDtype, KVMode, ModelConfig
from pocketserve.hub import resolve_model_dir


def test_model_id_from_hub_snapshot(tmp_path: Path) -> None:
    """Preserve the repository ID when config.json lacks a name."""
    directory = tmp_path / "models--Qwen--Qwen3-1.7B" / "snapshots" / "revision"
    directory.mkdir(parents=True)
    data = {
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": 10,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "tie_word_embeddings": True,
    }
    (directory / "config.json").write_text(json.dumps(data))
    cfg = ModelConfig.from_pretrained(directory)
    assert cfg.model_id == "Qwen/Qwen3-1.7B"
    assert cfg.head_dim == 4


def test_model_config_matches_qwen3_1_7b() -> None:
    """Read the target model's actual dimensions."""
    cfg = ModelConfig.from_pretrained(resolve_model_dir("Qwen/Qwen3-1.7B"))
    assert (cfg.num_layers, cfg.hidden_size, cfg.num_query_heads, cfg.num_kv_heads) == (
        28,
        2048,
        16,
        8,
    )
    assert (cfg.head_dim, cfg.intermediate_size, cfg.vocab_size, cfg.tie_word_embeddings) == (
        128,
        6144,
        151936,
        True,
    )
    assert cfg.kv_bytes_per_token == 114688


def test_draft_head_dim_is_not_hidden_over_heads() -> None:
    """Honor an explicit head dimension independent of hidden size."""
    cfg = ModelConfig.from_pretrained(resolve_model_dir("Qwen/Qwen3-0.6B"))
    assert (cfg.hidden_size, cfg.num_query_heads, cfg.head_dim) == (1024, 16, 128)


def test_every_stage_id_has_a_config() -> None:
    """Every documented stage resolves to a valid configuration."""
    for stage in [
        "A0",
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
        "A5A",
        "A5B",
        "A5C",
        "A6n",
        "A6",
        "A6c",
        "A7",
        "A6p",
        "A12",
        "B8",
        "B9",
        "B10",
        "B11a",
        "B11b",
        "BMAX",
    ]:
        EngineConfig.for_stage(stage).validate()
    cfg = EngineConfig.for_stage("A4")
    assert cfg.compile == "inductor" and cfg.cuda_graph


def test_unknown_backend_is_rejected() -> None:
    """Reject backend names that do not select an implementation."""
    config = replace(EngineConfig(), attn_backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="attn_backend"):
        config.validate()


@pytest.mark.parametrize("cache", ["none", "static", "static_cat"])
def test_triton_attention_requires_paged_cache(cache: str) -> None:
    """Reject reference caches with the paged-only attention backend."""
    with pytest.raises(ValueError, match=r"attn_backend.*kv_cache|kv_cache.*attn_backend"):
        replace(EngineConfig(), kv_cache=cache, attn_backend="triton").validate()  # type: ignore[arg-type]


@pytest.mark.parametrize("cache", ["none", "static", "static_cat"])
def test_paged_flash_requires_paged_cache(cache: KVMode) -> None:
    """Flash prefill must not be selected for reference caches."""
    with pytest.raises(ValueError, match=r"attn_backend.*kv_cache|kv_cache.*attn_backend"):
        replace(EngineConfig(), kv_cache=cache, attn_backend="paged_flash").validate()


@pytest.mark.parametrize("block_size", [0, -256, 16, 255, 257])
def test_paged_flash_rejects_invalid_block_size(block_size: int) -> None:
    """Torch's paged FlashAttention requires positive 256-token multiples."""
    with pytest.raises(ValueError, match="block_size"):
        replace(
            EngineConfig(), kv_cache="paged", attn_backend="paged_flash", block_size=block_size
        ).validate()


@pytest.mark.parametrize("kv_dtype", ["fp8", "int8"])
def test_paged_flash_rejects_quantized_kv(kv_dtype: KvDtype) -> None:
    """Flash prefill reads BF16 pages, not quantized pages and scales."""
    with pytest.raises(ValueError, match="kv_dtype"):
        replace(
            EngineConfig(),
            kv_cache="paged",
            attn_backend="paged_flash",
            block_size=256,
            kv_dtype=kv_dtype,
        ).validate()


def test_paged_flash_rejects_speculative_decoding() -> None:
    """Speculative verification captures a prefill graph that cannot sync lengths."""
    with pytest.raises(ValueError, match="spec_decode"):
        replace(
            EngineConfig(),
            kv_cache="paged",
            attn_backend="paged_flash",
            block_size=256,
            spec_decode=True,
        ).validate()


@pytest.mark.parametrize("block_size", [256, 512])
def test_paged_flash_accepts_supported_configuration(block_size: int) -> None:
    """Supported paged configurations retain the other engine flags."""
    replace(
        EngineConfig(),
        kv_cache="paged",
        attn_backend="paged_flash",
        block_size=block_size,
        scheduler="continuous",
        chunked_prefill=True,
        prefix_cache=True,
        cuda_graph=True,
    ).validate()


def test_stage_resources_do_not_depend_on_module_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed stage tables remain available outside the checkout."""
    import pocketserve.config as config_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module, "__file__", str(tmp_path / "installed" / "config.py"))
    assert EngineConfig.for_stage("A0").kv_cache == "none"


@pytest.mark.parametrize(
    "flags",
    [
        {"kv_cache": "none", "scheduler": "static"},
        {"scheduler": "continuous"},
        {"spec_decode": True},
        {"chunked_prefill": True},
        {"prefix_cache": True},
        {"kv_cache": "paged"},
        {"kv_dtype": "fp8"},
        {"kv_cache": "paged", "attn_backend": "triton", "chunked_prefill": True},
        {"compile": "inductor", "attn_backend": "eager"},
        {"compile": "inductor", "quant": "int4_naive"},
        {"spec_k": 0},
    ],
)
def test_invalid_flag_combinations_are_rejected(flags: dict[str, object]) -> None:
    """Reject unsupported combinations instead of silently changing them."""
    with pytest.raises(ValueError):
        replace(EngineConfig(), **flags).validate()  # type: ignore[arg-type]
