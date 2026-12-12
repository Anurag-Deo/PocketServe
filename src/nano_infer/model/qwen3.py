"""Qwen3 inference model with packed causal attention."""

from dataclasses import dataclass, replace

import torch.nn.functional as F
from torch import Tensor, nn

from nano_infer.config import AttnBackend, EngineConfig, Fusion, ModelConfig, QuantMode
from nano_infer.model.attention import AttentionPlan
from nano_infer.model.kv_cache import KVCache
from nano_infer.model.layers import Linear, qk_norm_rope, rms_norm, swiglu


@dataclass(frozen=True)
class ModelOptions:
    """Execution options for the model's projections and attention."""

    fusions: frozenset[Fusion] = frozenset()
    quant: QuantMode = "bf16"
    int4_group_size: int = 128
    attn_backend: AttnBackend = "sdpa"
    fuse_projections: bool = True

    @classmethod
    def from_engine(cls, config: EngineConfig) -> "ModelOptions":
        """Select model execution flags from an engine configuration."""
        return cls(config.triton_fusions, config.quant, config.int4_group_size, config.attn_backend)


class _QwenLayer(nn.Module):
    """One Qwen3 transformer layer."""

    def __init__(
        self, config: ModelConfig, weights: dict[str, Tensor], index: int, fuse: bool
    ) -> None:
        super().__init__()
        self.config = config
        prefix = f"model.layers.{index}."
        self.fuse_projections = fuse
        if fuse:
            self.qkv = Linear(weights[prefix + "self_attn.qkv_proj.weight"])
            self.gate_up = Linear(weights[prefix + "mlp.gate_up_proj.weight"])
        else:
            self.q_proj = Linear(weights[prefix + "self_attn.q_proj.weight"])
            self.k_proj = Linear(weights[prefix + "self_attn.k_proj.weight"])
            self.v_proj = Linear(weights[prefix + "self_attn.v_proj.weight"])
            self.gate_proj = Linear(weights[prefix + "mlp.gate_proj.weight"])
            self.up_proj = Linear(weights[prefix + "mlp.up_proj.weight"])
        self.out = Linear(weights[prefix + "self_attn.o_proj.weight"])
        self.down = Linear(weights[prefix + "mlp.down_proj.weight"])
        self.input_norm = nn.Parameter(
            weights[prefix + "input_layernorm.weight"], requires_grad=False
        )
        self.post_norm = nn.Parameter(
            weights[prefix + "post_attention_layernorm.weight"], requires_grad=False
        )
        qw = weights.get(prefix + "self_attn.q_norm.weight")
        kw = weights.get(prefix + "self_attn.k_norm.weight")
        self.q_norm = nn.Parameter(qw, requires_grad=False) if qw is not None else None
        self.k_norm = nn.Parameter(kw, requires_grad=False) if kw is not None else None

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        plan: AttentionPlan,
        kv: KVCache,
        layer: int,
        backend: AttnBackend,
    ) -> Tensor:
        """Run normalized attention and MLP with residual connections."""
        cfg = self.config
        residual = x
        x = rms_norm(x, self.input_norm, cfg.rms_norm_eps)
        q_size = cfg.num_query_heads * cfg.head_dim
        kv_size = cfg.num_kv_heads * cfg.head_dim
        if self.fuse_projections:
            q, k, v = self.qkv(x).split((q_size, kv_size, kv_size), dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.reshape(-1, cfg.num_query_heads, cfg.head_dim)
        k = k.reshape(-1, cfg.num_kv_heads, cfg.head_dim)
        v = v.reshape(-1, cfg.num_kv_heads, cfg.head_dim)
        q, k = qk_norm_rope(
            q, k, self.q_norm, self.k_norm, positions, cfg.rope_theta, cfg.rms_norm_eps
        )
        kv.store(layer, k, v, plan)
        attended = kv.attention(q, k, v, layer, plan, backend)
        x = residual + self.out(attended.reshape(-1, q_size))
        residual = x
        x = rms_norm(x, self.post_norm, cfg.rms_norm_eps)
        if self.fuse_projections:
            activated = swiglu(self.gate_up(x))
        else:
            activated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return residual + self.down(activated)


class Qwen3Model(nn.Module):
    """Inference-only Qwen3 with interchangeable cache and attention paths."""

    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, Tensor],
        options: ModelOptions = ModelOptions(),
    ) -> None:
        """Construct the model from already loaded checkpoint tensors."""
        super().__init__()
        if options.quant != "bf16":
            raise ValueError(f"Unsupported model quantization: {options.quant}")
        if options.fusions:
            raise ValueError(f"Unsupported model fusions: {sorted(options.fusions)}")
        self.config = config
        self.options = options
        self.embedding = nn.Embedding.from_pretrained(
            weights["model.embed_tokens.weight"], freeze=True
        )
        self.layers = nn.ModuleList(
            [
                _QwenLayer(config, weights, i, options.fuse_projections)
                for i in range(config.num_layers)
            ]
        )
        self.norm = nn.Parameter(weights["model.norm.weight"], requires_grad=False)
        self.lm_head = Linear(weights["lm_head.weight"])

    def forward(
        self, input_ids: Tensor, positions: Tensor, plan: AttentionPlan, kv: KVCache
    ) -> Tensor:
        """Return float32 logits at the requested packed token positions."""
        if plan.is_decode is None:
            is_decode = input_ids.numel() == plan.tok_lens.numel() and bool(
                (plan.tok_lens == 1).all().item()
            )
            plan = replace(plan, is_decode=is_decode)
        x = self.embedding(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, positions, plan, kv, i, self.options.attn_backend)
        x = rms_norm(x[plan.logit_positions], self.norm, self.config.rms_norm_eps)
        return F.linear(x, self.lm_head.weight).float()

    def bytes_per_decode_token(self) -> int:
        """Estimate weight bytes read for a single decoded token."""
        layer_bytes = sum(
            p.numel() * p.element_size() for layer in self.layers for p in layer.parameters()
        )
        return (
            layer_bytes
            + self.norm.numel() * self.norm.element_size()
            + self.lm_head.weight.numel() * self.lm_head.weight.element_size()
            + self.config.hidden_size * self.embedding.weight.element_size()
        )
