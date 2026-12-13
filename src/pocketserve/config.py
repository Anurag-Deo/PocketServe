"""Model dimensions and validated inference stage configurations."""

import json
from dataclasses import dataclass, fields
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Literal, cast, get_args

import yaml

KVMode = Literal["none", "static", "static_cat", "paged"]
AttnBackend = Literal["eager", "sdpa", "triton", "paged_flash"]
QuantMode = Literal["bf16", "int4_naive", "int4_triton", "fp8"]
KvDtype = Literal["bf16", "fp8", "int8"]
Fusion = Literal["rmsnorm", "qknorm_rope", "swiglu"]
SchedulerKind = Literal["single", "static", "continuous"]


@dataclass(frozen=True)
class ModelConfig:
    """Dimensions and numerical parameters from a Qwen checkpoint."""

    model_id: str
    hidden_size: int
    num_layers: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @classmethod
    def from_pretrained(cls, model_dir: Path) -> "ModelConfig":
        """Read dimensions directly from the checkpoint's config.json."""
        data = json.loads((model_dir / "config.json").read_text())
        cache_name = model_dir.parent.parent.name
        if model_dir.parent.name == "snapshots" and cache_name.startswith("models--"):
            default_id = cache_name.removeprefix("models--").replace("--", "/")
        else:
            default_id = model_dir.name
        return cls(
            model_id=data.get("_name_or_path") or default_id,
            hidden_size=data["hidden_size"],
            num_layers=data["num_hidden_layers"],
            num_query_heads=data["num_attention_heads"],
            num_kv_heads=data["num_key_value_heads"],
            head_dim=data.get("head_dim", data["hidden_size"] // data["num_attention_heads"]),
            intermediate_size=data["intermediate_size"],
            vocab_size=data["vocab_size"],
            rms_norm_eps=data["rms_norm_eps"],
            rope_theta=data["rope_theta"],
            tie_word_embeddings=data["tie_word_embeddings"],
        )

    @property
    def kv_bytes_per_token(self) -> int:
        """Return BF16 key and value storage for one token across layers."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * 2


@dataclass(frozen=True)
class EngineConfig:
    """Flags selecting the behavior of one inference engine."""

    model_id: str = "Qwen/Qwen3-1.7B"
    kv_cache: KVMode = "static"
    attn_backend: AttnBackend = "sdpa"
    compile: Literal["none", "inductor"] = "none"
    cuda_graph: bool = False
    triton_fusions: frozenset[Fusion] = frozenset()
    quant: QuantMode = "bf16"
    int4_group_size: int = 128
    int4_method: Literal["rtn", "awq"] = "rtn"
    kv_dtype: KvDtype = "bf16"
    block_size: int = 16
    scheduler: SchedulerKind = "single"
    prefix_cache: bool = False
    chunked_prefill: bool = False
    max_num_batched_tokens: int = 512
    spec_decode: bool = False
    draft_model_id: str = "Qwen/Qwen3-0.6B"
    spec_k: int = 4
    max_batch_size: int = 32
    max_seq_len: int = 4096
    kv_pool_fraction: float = 0.85

    def validate(self) -> None:
        """Reject incompatible flags with an explanation of each conflict."""
        choices = {
            "kv_cache": get_args(KVMode),
            "attn_backend": get_args(AttnBackend),
            "compile": ("none", "inductor"),
            "quant": get_args(QuantMode),
            "int4_method": ("rtn", "awq"),
            "kv_dtype": get_args(KvDtype),
            "scheduler": get_args(SchedulerKind),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"Unsupported {name}: {getattr(self, name)}")
        if not self.triton_fusions.issubset(get_args(Fusion)):
            raise ValueError(f"Unsupported triton_fusions: {self.triton_fusions}")
        if self.kv_cache == "none" and self.scheduler != "single":
            raise ValueError("kv_cache=none requires scheduler=single")
        for name in ("spec_decode", "chunked_prefill", "prefix_cache"):
            if getattr(self, name) and self.kv_cache != "paged":
                raise ValueError(f"{name} requires kv_cache=paged")
        if self.scheduler == "continuous" and self.kv_cache != "paged":
            raise ValueError("scheduler=continuous requires kv_cache=paged")
        if self.kv_cache == "paged" and self.attn_backend not in ("triton", "paged_flash"):
            raise ValueError("kv_cache=paged requires attn_backend=triton or paged_flash")
        if self.attn_backend in ("triton", "paged_flash") and self.kv_cache != "paged":
            raise ValueError(f"attn_backend={self.attn_backend} requires kv_cache=paged")
        if self.attn_backend == "paged_flash":
            if self.kv_dtype != "bf16":
                raise ValueError("attn_backend=paged_flash requires kv_dtype=bf16")
            if self.block_size <= 0 or self.block_size % 256:
                raise ValueError(
                    "attn_backend=paged_flash requires positive block_size divisible by 256"
                )
            if self.spec_decode:
                raise ValueError("attn_backend=paged_flash excludes spec_decode")
        if self.kv_dtype != "bf16" and self.kv_cache != "paged":
            raise ValueError("kv_dtype != bf16 requires kv_cache=paged")
        if self.chunked_prefill and self.scheduler != "continuous":
            raise ValueError("chunked_prefill requires scheduler=continuous")
        if self.compile != "none" and self.attn_backend == "eager":
            raise ValueError("compile excludes attn_backend=eager")
        if self.compile != "none" and self.quant == "int4_naive":
            raise ValueError("compile excludes quant=int4_naive")
        if self.spec_k < 1:
            raise ValueError("spec_k must be at least 1")

    @classmethod
    def for_stage(cls, stage_id: str) -> "EngineConfig":
        """Load the named stage from the packaged ablation tables."""
        stages = _load_stage_configs(files("pocketserve").joinpath("configs"))
        try:
            return stages[stage_id]
        except KeyError:
            raise ValueError(f"Unknown stage_id: {stage_id}") from None


def load_stage_configs(configs_dir: Path) -> dict[str, EngineConfig]:
    """Read and validate external stage mappings in both ablation tables."""
    return _load_stage_configs(configs_dir)


def _load_stage_configs(configs_dir: Traversable) -> dict[str, EngineConfig]:
    """Read stage tables from filesystem paths or package resources."""
    stages: dict[str, EngineConfig] = {}
    valid_fields = {field.name for field in fields(EngineConfig)}
    for filename in ("ablations_track_a.yaml", "ablations_track_b.yaml"):
        data = yaml.safe_load(configs_dir.joinpath(filename).read_text(encoding="utf-8"))
        for stage, values in data.items():
            if stage in stages:
                raise ValueError(f"Duplicate stage_id: {stage}")
            unknown = set(values) - valid_fields
            if unknown:
                raise ValueError(f"Unknown flags for {stage}: {sorted(unknown)}")
            if "triton_fusions" in values:
                values["triton_fusions"] = frozenset(values["triton_fusions"])
            cfg = EngineConfig(**values)
            cfg.validate()
            stages[cast(str, stage)] = cfg
    return stages
