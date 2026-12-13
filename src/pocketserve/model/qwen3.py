"""Qwen3 inference model with packed causal attention."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from time import perf_counter
from typing import Literal, cast

import torch
from torch import Tensor, nn

from pocketserve.config import AttnBackend, EngineConfig, Fusion, ModelConfig, QuantMode
from pocketserve.kernels.qknorm_rope_triton import qknorm_rope_fused
from pocketserve.kernels.rmsnorm_triton import fused_add_rmsnorm
from pocketserve.kernels.swiglu_triton import swiglu_fused
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import KVCache
from pocketserve.model.layers import Linear, qk_norm_rope, rms_norm, swiglu
from pocketserve.quant.pack_int4 import PackedInt4, awq_search_scale


@dataclass(frozen=True)
class ModelOptions:
    """Execution options for the model's projections and attention."""

    fusions: frozenset[Fusion] = frozenset()
    quant: QuantMode = "bf16"
    int4_group_size: int = 128
    attn_backend: AttnBackend = "sdpa"
    fuse_projections: bool = True
    int4_method: Literal["rtn", "awq"] = "rtn"
    calibration_prompts: tuple[Sequence[int], ...] = ()
    compile: Literal["none", "inductor"] = "none"

    @classmethod
    def from_engine(cls, config: EngineConfig) -> "ModelOptions":
        """Select model execution flags from an engine configuration."""
        return cls(
            fusions=config.triton_fusions,
            quant=config.quant,
            int4_group_size=config.int4_group_size,
            attn_backend=config.attn_backend,
            int4_method=config.int4_method,
            compile=config.compile,
        )


class _QwenLayer(nn.Module):
    """One Qwen3 transformer layer."""

    qkv: Linear
    q_proj: Linear
    k_proj: Linear
    v_proj: Linear
    gate_up: Linear
    gate_proj: Linear
    up_proj: Linear
    out: Linear
    down: Linear

    def __init__(
        self, config: ModelConfig, weights: dict[str, Tensor], index: int, fuse: bool
    ) -> None:
        super().__init__()
        self.config = config
        prefix = f"model.layers.{index}."
        self.fuse_projections = fuse
        self.linear_names: dict[str, str] = {}

        def add(attribute: str, name: str) -> None:
            key = prefix + name + ".weight"
            setattr(self, attribute, Linear(weights[key]))
            self.linear_names[attribute] = key

        if fuse:
            add("qkv", "self_attn.qkv_proj")
            add("gate_up", "mlp.gate_up_proj")
        else:
            add("q_proj", "self_attn.q_proj")
            add("k_proj", "self_attn.k_proj")
            add("v_proj", "self_attn.v_proj")
            add("gate_proj", "mlp.gate_proj")
            add("up_proj", "mlp.up_proj")
        add("out", "self_attn.o_proj")
        add("down", "mlp.down_proj")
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
        self._compiled_inputs: Callable[..., tuple[Tensor, Tensor, Tensor, Tensor]] | None = None
        self._compiled_output: Callable[..., Tensor] | None = None

    def linears(self) -> list[tuple[str, Linear]]:
        """Return projections with their checkpoint weight names."""
        return [
            (name, cast(Linear, getattr(self, attr))) for attr, name in self.linear_names.items()
        ]

    def _attention_inputs(
        self, x: Tensor, positions: Tensor, fusions: frozenset[Fusion]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        cfg = self.config
        if "rmsnorm" in fusions:
            normalized, residual = fused_add_rmsnorm(
                x, torch.zeros_like(x), self.input_norm, cfg.rms_norm_eps
            )
        else:
            residual = x
            normalized = rms_norm(x, self.input_norm, cfg.rms_norm_eps)
        q_size = cfg.num_query_heads * cfg.head_dim
        kv_size = cfg.num_kv_heads * cfg.head_dim
        if self.fuse_projections:
            q, k, v = self.qkv(normalized).split((q_size, kv_size, kv_size), dim=-1)
        else:
            q, k, v = self.q_proj(normalized), self.k_proj(normalized), self.v_proj(normalized)
        q = q.reshape(-1, cfg.num_query_heads, cfg.head_dim)
        k = k.reshape(-1, cfg.num_kv_heads, cfg.head_dim)
        v = v.reshape(-1, cfg.num_kv_heads, cfg.head_dim)
        rope = qknorm_rope_fused if "qknorm_rope" in fusions else qk_norm_rope
        q, k = rope(q, k, self.q_norm, self.k_norm, positions, cfg.rope_theta, cfg.rms_norm_eps)
        return residual, q, k, v

    def _output(self, residual: Tensor, attended: Tensor, fusions: frozenset[Fusion]) -> Tensor:
        cfg = self.config
        projected = self.out(attended.reshape(-1, cfg.num_query_heads * cfg.head_dim))
        if "rmsnorm" in fusions:
            normalized, residual = fused_add_rmsnorm(
                projected, residual, self.post_norm, cfg.rms_norm_eps
            )
        else:
            residual = residual + projected
            normalized = rms_norm(residual, self.post_norm, cfg.rms_norm_eps)
        if self.fuse_projections:
            gate_up = self.gate_up(normalized)
        else:
            gate_up = torch.cat((self.gate_proj(normalized), self.up_proj(normalized)), dim=-1)
        activated = swiglu_fused(gate_up) if "swiglu" in fusions else swiglu(gate_up)
        return residual + self.down(activated)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        plan: AttentionPlan,
        kv: KVCache,
        layer: int,
        backend: AttnBackend,
        fusions: frozenset[Fusion],
        compile: bool,
    ) -> Tensor:
        """Run attention and MLP while keeping cache writes outside compiled regions."""
        if compile and self._compiled_inputs is None:
            self._compiled_inputs = torch.compile(self._attention_inputs, backend="inductor")
            self._compiled_output = torch.compile(self._output, backend="inductor")
        inputs = self._compiled_inputs if compile else self._attention_inputs
        output = self._compiled_output if compile else self._output
        assert inputs is not None and output is not None
        residual, q, k, v = inputs(x, positions, fusions)
        kv.store(layer, k, v, plan)
        attended = kv.attention(q, k, v, layer, plan, backend)
        return output(residual, attended, fusions)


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
        if options.quant not in ("bf16", "int4_naive", "int4_triton", "fp8"):
            raise ValueError(f"Unsupported model quantization: {options.quant}")
        if options.int4_method not in ("rtn", "awq"):
            raise ValueError(f"Unsupported INT4 method: {options.int4_method}")
        if options.compile not in ("none", "inductor"):
            raise ValueError(f"Unsupported compile mode: {options.compile}")
        if options.compile == "inductor" and (
            options.quant == "int4_naive" or options.attn_backend == "eager"
        ):
            raise ValueError("compile=inductor excludes int4_naive and eager attention")
        if not options.fusions.issubset({"rmsnorm", "qknorm_rope", "swiglu"}):
            raise ValueError(f"Unsupported model fusions: {sorted(options.fusions)}")
        self.config = config
        self.options = options
        self.compile_time_s: float | None = None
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
        if options.quant != "bf16":
            activations: dict[str, Tensor] = {}
            if options.quant != "fp8" and options.int4_method == "awq":
                if not options.calibration_prompts or any(
                    not p for p in options.calibration_prompts
                ):
                    raise ValueError("int4_method=awq requires nonempty calibration_prompts")
                from pocketserve.quant.calibrate import collect_linear_activations

                original_options = self.options
                self.options = replace(options, quant="bf16", attn_backend="sdpa", compile="none")
                try:
                    activations = collect_linear_activations(self, options.calibration_prompts)
                finally:
                    self.options = original_options
            for name, linear in self.linears():
                scale = None
                if options.quant != "fp8" and options.int4_method == "awq":
                    assert isinstance(linear.weight, Tensor)
                    scale = awq_search_scale(
                        linear.weight, activations.pop(name), options.int4_group_size
                    )
                linear.quantize(options.quant, options.int4_group_size, scale)

    def linears(self) -> list[tuple[str, Linear]]:
        """Return quantizable projections keyed by checkpoint weight name."""
        return [pair for layer in self.layers for pair in cast(_QwenLayer, layer).linears()]

    def forward(
        self, input_ids: Tensor, positions: Tensor, plan: AttentionPlan, kv: KVCache
    ) -> Tensor:
        """Return float32 logits at the requested packed token positions."""
        if self.options.compile == "inductor":
            with torch._dynamo.config.patch(
                recompile_limit=128,
                accumulated_recompile_limit=1024,
                fail_on_recompile_limit_hit=True,
            ):
                return self._forward(input_ids, positions, plan, kv)
        return self._forward(input_ids, positions, plan, kv)

    def _forward(
        self, input_ids: Tensor, positions: Tensor, plan: AttentionPlan, kv: KVCache
    ) -> Tensor:
        if plan.is_decode is None:
            # Graph callers must provide the flag; a paged prefill is the safe fallback.
            capturing = input_ids.is_cuda and torch.cuda.is_current_stream_capturing()
            is_decode = (
                not capturing
                and input_ids.numel() == plan.tok_lens.numel()
                and bool((plan.tok_lens == 1).all().item())
            )
            plan = replace(plan, is_decode=is_decode)
        compiling = self.options.compile == "inductor"
        start = perf_counter() if compiling and self.compile_time_s is None else None
        x = self.embedding(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                positions,
                plan,
                kv,
                i,
                self.options.attn_backend,
                self.options.fusions,
                compiling,
            )
        x = rms_norm(x[plan.logit_positions], self.norm, self.config.rms_norm_eps)
        logits = self.lm_head(x).float()
        if start is not None:
            self.compile_time_s = perf_counter() - start
        return logits

    def bytes_per_decode_token(self) -> int:
        """Estimate weight bytes read for a single decoded token."""
        layer_bytes = sum(
            tensor.numel() * tensor.element_size()
            for layer in self.layers
            for tensor in chain(layer.parameters(), layer.buffers())
        )
        for _, linear in self.linears():
            if isinstance(linear.weight, PackedInt4):
                packed = linear.weight
                for tensor in (
                    packed.packed,
                    packed.scales,
                    packed.zero_points,
                    packed.activation_scale,
                ):
                    if tensor is not None:
                        layer_bytes += tensor.numel() * tensor.element_size()
        assert isinstance(self.lm_head.weight, Tensor)
        return (
            layer_bytes
            + self.norm.numel() * self.norm.element_size()
            + self.lm_head.weight.numel() * self.lm_head.weight.element_size()
            + self.config.hidden_size * self.embedding.weight.element_size()
        )
