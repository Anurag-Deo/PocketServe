"""Single-stream speculative decoding with independent paged KV caches."""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor

from pocketserve.config import EngineConfig, ModelConfig
from pocketserve.hub import resolve_model_dir
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.paged_cache import PagedKVCache
from pocketserve.model.qwen3 import ModelOptions, Qwen3Model
from pocketserve.runtime import StepTimer
from pocketserve.serving.block_manager import BlockManager
from pocketserve.serving.cuda_graph import DecodeGraphRunner
from pocketserve.serving.engine import (
    Generation,
    KvStats,
    _validate_model,
    default_calibration_prompts,
)
from pocketserve.serving.sampling import SamplingParams, probabilities, sample
from pocketserve.weights import load_weights

_DEFAULT_SAMPLING = SamplingParams()

# The two model shapes and variable prefill lengths share Dynamo's code cache.
# Exhausting its default limit silently executes later shapes without compilation.
_COMPILE_CACHE_LIMITS = {
    "recompile_limit": 128,
    "accumulated_recompile_limit": 1024,
    "fail_on_recompile_limit_hit": True,
}


@dataclass(frozen=True)
class SpecResult:
    """Generated sequences, timing, cache occupancy and draft acceptance counts."""

    generations: list[Generation]
    step_gpu_ms: list[float]
    scheduler_ms: list[float]
    peak_memory_bytes: int
    kv: KvStats
    accepted_per_step: list[float]
    num_draft_tokens: int
    num_accepted_tokens: int
    verification_elapsed_s: float
    verification_emitted_tokens: int
    step_logits: dict[int, Tensor]
    target_forward_count: int
    draft_forward_count: int
    decode_target_forward_count: int
    decode_draft_forward_count: int
    decode_gpu_ms: float


def _accept(target: Tensor, draft: Tensor, tokens: Tensor, generator: torch.Generator) -> Tensor:
    p = target.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    q = draft.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return torch.rand(p.shape, device=p.device, generator=generator) < (p / q).clamp(max=1)


def _resample(target: Tensor, draft: Tensor, generator: torch.Generator) -> Tensor:
    remainder = (target - draft).clamp_min(0)
    return torch.multinomial(remainder, 1, generator=generator).squeeze(-1)


class _VerificationGraph:
    """Replay full-width target verification with mutable paged-cache metadata."""

    def __init__(
        self,
        model: Qwen3Model,
        cache: PagedKVCache,
        width: int,
        max_blocks: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.cache = cache
        self.width = width
        self.device = device
        self.ids = torch.zeros(width, dtype=torch.int64, device=device)
        self.positions = torch.arange(width, dtype=torch.int64, device=device)
        self.plan = AttentionPlan(
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.tensor([width], dtype=torch.int64, device=device),
            torch.tensor([0, width], dtype=torch.int64, device=device),
            torch.arange(width, dtype=torch.int64, device=device),
            block_tables=torch.zeros((1, max_blocks), dtype=torch.int32, device=device),
            slot_mapping=torch.full((width,), -1, dtype=torch.int64, device=device),
            is_decode=False,
        )
        self.graph: torch.cuda.CUDAGraph | None = None
        self.output: Tensor | None = None

    def run(self, ids: Tensor, positions: Tensor, plan: AttentionPlan) -> Tensor:
        """Replay one K+1-token prefill pass without reading GPU values on the host."""
        if self.graph is None:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream), torch.inference_mode():
                self.model(self.ids, self.positions, self.plan, self.cache)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self.graph):
                self.output = self.model(self.ids, self.positions, self.plan, self.cache)
        assert self.plan.block_tables is not None and self.plan.slot_mapping is not None
        assert plan.block_tables is not None and plan.slot_mapping is not None
        assert self.output is not None
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        self.plan.past_lens.copy_(plan.past_lens)
        self.plan.block_tables.zero_()
        self.plan.block_tables[:, : plan.block_tables.shape[1]].copy_(plan.block_tables)
        self.plan.slot_mapping.copy_(plan.slot_mapping)
        self.graph.replay()
        return self.output


class SpeculativeDecoder:
    """Generate with a draft Qwen model and target verification on paged caches."""

    @torch._dynamo.config.patch(_COMPILE_CACHE_LIMITS)
    def __init__(
        self,
        config: EngineConfig,
        eos_ids: frozenset[int],
        device: torch.device | None = None,
        *,
        model: Qwen3Model | None = None,
        num_blocks: int | None = None,
        draft_model: Qwen3Model | None = None,
        draft_model_dir: Path | None = None,
    ) -> None:
        config.validate()
        if not config.spec_decode or config.kv_cache != "paged":
            raise ValueError("SpeculativeDecoder requires spec_decode and kv_cache=paged")
        if config.scheduler != "single" or config.chunked_prefill:
            raise ValueError(
                "speculative decoding requires scheduler=single without chunked_prefill"
            )
        if config.kv_dtype != "bf16":
            raise ValueError("speculative decoding requires kv_dtype=bf16")
        if config.max_seq_len < 1 or config.block_size < 1 or not 0 < config.kv_pool_fraction <= 1:
            raise ValueError("max_seq_len, block_size and kv_pool_fraction must be positive")
        self.config = config
        self.eos_ids = eos_ids
        self.device = device or torch.device("cuda")
        if self.device.type != "cuda":
            raise ValueError("SpeculativeDecoder requires a CUDA device")
        if model is not None:
            _validate_model(model, config, config.model_id)
        if draft_model is not None:
            _validate_model(draft_model, config, config.draft_model_id)
        options = ModelOptions.from_engine(config)
        if (
            (model is None or draft_model is None)
            and config.int4_method == "awq"
            and config.quant.startswith("int4")
        ):
            options = replace(options, calibration_prompts=default_calibration_prompts())
        if model is None:
            target_dir = resolve_model_dir(config.model_id)
            self.model_config = ModelConfig.from_pretrained(target_dir)
            weights = load_weights(target_dir, self.device)
            self.model = Qwen3Model(self.model_config, weights, options).eval()
            del weights
        else:
            self.model = model.eval()
            self.model_config = model.config
        draft_dir = None
        if draft_model is None:
            draft_dir = draft_model_dir or resolve_model_dir(config.draft_model_id)
            self.draft_config = ModelConfig.from_pretrained(draft_dir)
        else:
            self.draft_config = draft_model.config
        if self.model_config.vocab_size != self.draft_config.vocab_size:
            raise ValueError("target and draft vocabularies must have the same size")
        if draft_model is None:
            assert draft_dir is not None
            weights = load_weights(draft_dir, self.device)
            self.draft_model = Qwen3Model(self.draft_config, weights, options).eval()
            del weights
        else:
            self.draft_model = draft_model.eval()
        self._warmup(self.model, self.model_config)
        self._warmup(self.draft_model, self.draft_config)
        torch.cuda.synchronize(self.device)
        free, _ = torch.cuda.mem_get_info(self.device)
        self.pool_free_vram_mb = free / (1024 * 1024)
        block_bytes = (
            self.model_config.kv_bytes_per_token + self.draft_config.kv_bytes_per_token
        ) * config.block_size
        if num_blocks is None:
            num_blocks = int(free * config.kv_pool_fraction) // block_bytes
        if num_blocks < 1:
            raise ValueError("kv_pool_fraction leaves no room for both KV caches")
        self.target_cache = PagedKVCache(
            self.model_config, self.device, num_blocks, block_size=config.block_size
        )
        self.draft_cache = PagedKVCache(
            self.draft_config, self.device, num_blocks, block_size=config.block_size
        )
        self.target_blocks = BlockManager(num_blocks, config.block_size, config.prefix_cache)
        self.draft_blocks = BlockManager(num_blocks, config.block_size, config.prefix_cache)
        self.draft_graph: DecodeGraphRunner | None = None
        self.verification_graph: _VerificationGraph | None = None
        if config.cuda_graph:
            self.verification_graph = _VerificationGraph(
                self.model,
                self.target_cache,
                config.spec_k + 1,
                math.ceil(config.max_seq_len / config.block_size),
                self.device,
            )
            self.draft_graph = DecodeGraphRunner(
                self.draft_model,
                self.draft_cache,
                1,
                math.ceil(config.max_seq_len / config.block_size),
                self.device,
            )
            self.draft_graph.capture_all()

    def _warmup(self, model: Qwen3Model, model_config: ModelConfig) -> None:
        length = self.config.max_seq_len
        block_size = self.config.block_size
        num_blocks = math.ceil(length / block_size)
        cache = PagedKVCache(model_config, self.device, num_blocks, block_size=block_size)
        ids = torch.zeros(length, device=self.device, dtype=torch.int64)
        plan = AttentionPlan(
            torch.tensor([0], device=self.device),
            torch.tensor([length], device=self.device),
            torch.tensor([0, length], device=self.device),
            torch.tensor([length - 1], device=self.device),
            block_tables=torch.arange(num_blocks, device=self.device, dtype=torch.int32).unsqueeze(
                0
            ),
            slot_mapping=torch.arange(length, device=self.device),
            is_decode=False,
        )
        with torch.inference_mode():
            model(ids, torch.arange(length, device=self.device), plan, cache)
        torch.cuda.synchronize(self.device)

    def _forward(
        self,
        model: Qwen3Model,
        cache: PagedKVCache,
        blocks: BlockManager,
        seq_id: int,
        tokens: list[int],
        start: int,
        first_logit: int,
        timer: StepTimer,
        force_prefill: bool = False,
    ) -> Tensor:
        count = len(tokens) - start
        slots: list[int] = []
        table: list[int] = []

        def host() -> None:
            nonlocal slots, table
            slots = blocks.writable_slot_mapping(seq_id, start, count)
            table = blocks.block_table(seq_id)

        prepared: tuple[Tensor, Tensor, AttentionPlan] | None = None

        def prepare() -> None:
            nonlocal prepared
            # Device copies can wait for GPU work, so exclude them from both timers.
            ids = torch.tensor(tokens[start:], device=self.device, dtype=torch.int64)
            positions = torch.arange(start, len(tokens), device=self.device, dtype=torch.int64)
            plan = AttentionPlan(
                torch.tensor([start], device=self.device),
                torch.tensor([count], device=self.device),
                torch.tensor([0, count], device=self.device),
                torch.arange(first_logit - start, count, device=self.device),
                block_tables=torch.tensor([table], device=self.device, dtype=torch.int32),
                slot_mapping=torch.tensor(slots, device=self.device),
                is_decode=count == 1 and not force_prefill,
            )
            prepared = ids, positions, plan

        def forward() -> Tensor:
            assert prepared is not None
            ids, positions, plan = prepared
            if model is self.draft_model and plan.is_decode and self.draft_graph is not None:
                return self.draft_graph.run(ids, positions, plan)
            if (
                model is self.model
                and self.verification_graph is not None
                and ids.numel() == self.verification_graph.width
                and first_logit == start
            ):
                return self.verification_graph.run(ids, positions, plan)
            return model(ids, positions, plan, cache)

        _, logits = timer.measure(host, forward, prepare_fn=prepare)
        if model is self.model:
            self._target_forward_count += 1
        else:
            self._draft_forward_count += 1
        blocks.mark_computed(seq_id, len(tokens))
        return logits

    @torch.inference_mode()
    @torch._dynamo.config.patch(_COMPILE_CACHE_LIMITS)
    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams | Sequence[SamplingParams] = _DEFAULT_SAMPLING,
        *,
        record_logits: bool = False,
    ) -> SpecResult:
        """Generate each prompt, stopping at EOS or its requested length."""
        parameters = [params] * len(prompts) if isinstance(params, SamplingParams) else list(params)
        if len(parameters) != len(prompts):
            raise ValueError("params must match prompts")
        if any(not prompt or len(prompt) > self.config.max_seq_len for prompt in prompts):
            raise ValueError("prompts must be nonempty and fit max_seq_len")
        generator = torch.Generator(device=self.device).manual_seed(0)
        timer = StepTimer()
        generations: list[Generation] = []
        rates: list[float] = []
        total_draft = total_accepted = peak_slots = peak_live = 0
        verification_elapsed_ns = verification_emitted = 0
        decode_target_count = decode_draft_count = 0
        decode_indices: list[int] = []
        arrival_time = time.perf_counter_ns()
        self._target_forward_count = self._draft_forward_count = 0
        step_logits: dict[int, Tensor] = {}
        initial = self.target_blocks.cache_stats()
        torch.cuda.reset_peak_memory_stats(self.device)
        for seq_id, (prompt, param) in enumerate(zip(prompts, parameters, strict=True)):
            tokens = list(prompt)
            output: list[int] = []
            times: list[int] = []
            recorded: list[Tensor] = []
            target_allocated = draft_allocated = False
            try:
                self.target_blocks.allocate(seq_id, tokens)
                target_allocated = True
                self.draft_blocks.allocate(seq_id, tokens)
                draft_allocated = True
                target_done = min(self.target_blocks.computed_prefix(seq_id), len(tokens) - 1)
                draft_done = min(self.draft_blocks.computed_prefix(seq_id), len(tokens) - 1)
                reason = "length"
                verification_started: int | None = None
                if param.max_new_tokens > 0 and len(tokens) < self.config.max_seq_len:
                    logits = self._forward(
                        self.model,
                        self.target_cache,
                        self.target_blocks,
                        seq_id,
                        tokens,
                        target_done,
                        len(tokens) - 1,
                        timer,
                        force_prefill=True,
                    )
                    target_done = len(tokens)
                    first = int(sample(logits[:1], param, generator).item())
                    if record_logits:
                        recorded.append(logits[0].detach().clone())
                    output.append(first)
                    times.append(time.perf_counter_ns())
                    if first in self.eos_ids:
                        reason = "stop"
                    elif (
                        len(output) < param.max_new_tokens
                        and len(tokens) + 1 < self.config.max_seq_len
                    ):
                        # Prefill both models before starting the decode-only wall clock.
                        self._forward(
                            self.draft_model,
                            self.draft_cache,
                            self.draft_blocks,
                            seq_id,
                            tokens,
                            draft_done,
                            len(tokens) - 1,
                            timer,
                            force_prefill=True,
                        )
                        draft_done = len(tokens)
                        tokens.append(first)
                        self.target_blocks.append_tokens(seq_id, [first])
                        self.draft_blocks.append_tokens(seq_id, [first])
                        # The draft prefill is asynchronous; its GPU work is not decode time.
                        torch.cuda.synchronize(self.device)
                        verification_started = time.perf_counter_ns()
                slots = self.target_blocks.allocated_slots()
                live = self.target_blocks.live_tokens()
                peak_slots = max(peak_slots, slots)
                peak_live = max(peak_live, live)
                while (
                    verification_started is not None
                    and len(output) < param.max_new_tokens
                    and len(tokens) < self.config.max_seq_len
                ):
                    remaining = min(
                        param.max_new_tokens - len(output), self.config.max_seq_len - len(tokens)
                    )
                    proposed: list[int] = []
                    distributions: list[Tensor] = []
                    for _ in range(min(self.config.spec_k, remaining - 1)):
                        before = self._target_forward_count + self._draft_forward_count
                        logits = self._forward(
                            self.draft_model,
                            self.draft_cache,
                            self.draft_blocks,
                            seq_id,
                            tokens,
                            draft_done,
                            len(tokens) - 1,
                            timer,
                        )
                        decode_indices.extend(
                            range(before, self._target_forward_count + self._draft_forward_count)
                        )
                        decode_draft_count += 1
                        draft_done = len(tokens)
                        if param.temperature == 0:
                            token = int(logits[0].argmax().item())
                        else:
                            probs = probabilities(logits[0], param)
                            distributions.append(probs)
                            token = int(torch.multinomial(probs, 1, generator=generator).item())
                        proposed.append(token)
                        tokens.append(token)
                        self.draft_blocks.append_tokens(seq_id, [token], cacheable=False)
                        self.target_blocks.append_tokens(seq_id, [token], cacheable=False)
                        if token in self.eos_ids:
                            break
                    prefix_len = len(tokens) - len(proposed)
                    before = len(timer.host_ms())
                    logits = self._forward(
                        self.model,
                        self.target_cache,
                        self.target_blocks,
                        seq_id,
                        tokens,
                        target_done,
                        prefix_len - 1,
                        timer,
                        force_prefill=True,
                    )
                    decode_indices.extend(range(before, len(timer.host_ms())))
                    decode_target_count += 1
                    target_done = len(tokens)
                    total_draft += len(proposed)
                    accepted = 0
                    chosen: int | None = None
                    for index, token in enumerate(proposed):
                        if param.temperature == 0:
                            target_token = int(logits[index].argmax().item())
                            if token != target_token:
                                chosen = target_token
                                break
                        else:
                            p = probabilities(logits[index], param)
                            accepted_token = bool(
                                _accept(
                                    p,
                                    distributions[index],
                                    torch.tensor(token, device=self.device),
                                    generator,
                                ).item()
                            )
                            if not accepted_token:
                                chosen = int(_resample(p, distributions[index], generator).item())
                                break
                        accepted += 1
                        if token in self.eos_ids:
                            reason = "stop"
                            break
                    total_accepted += accepted
                    if proposed:
                        rates.append(accepted / len(proposed))
                    kept = prefix_len + accepted
                    self.target_blocks.truncate(seq_id, kept)
                    self.draft_blocks.truncate(seq_id, kept)
                    del tokens[kept:]
                    target_done = min(target_done, kept)
                    draft_done = min(draft_done, kept)
                    self.target_blocks.commit(seq_id, kept)
                    self.draft_blocks.commit(seq_id, kept)
                    stamp = time.perf_counter_ns()
                    output.extend(proposed[:accepted])
                    times.extend([stamp] * accepted)
                    if record_logits:
                        recorded.extend(logits[index].detach().clone() for index in range(accepted))
                    if reason != "stop":
                        if chosen is None:
                            chosen = int(
                                sample(
                                    logits[len(proposed) : len(proposed) + 1], param, generator
                                ).item()
                            )
                        output.append(chosen)
                        times.append(time.perf_counter_ns())
                        if record_logits:
                            recorded.append(logits[accepted].detach().clone())
                        if chosen in self.eos_ids:
                            reason = "stop"
                        elif (
                            len(output) < param.max_new_tokens
                            and len(tokens) + 1 < self.config.max_seq_len
                        ):
                            tokens.append(chosen)
                            self.target_blocks.append_tokens(seq_id, [chosen])
                            self.draft_blocks.append_tokens(seq_id, [chosen])
                        else:
                            break
                    slots = self.target_blocks.allocated_slots()
                    live = self.target_blocks.live_tokens()
                    peak_slots = max(peak_slots, slots)
                    peak_live = max(peak_live, live)
                    if reason == "stop":
                        break
                if verification_started is not None:
                    verification_elapsed_ns += time.perf_counter_ns() - verification_started
                    verification_emitted += len(output) - 1
                if record_logits:
                    step_logits[seq_id] = (
                        torch.stack(recorded).float().cpu()
                        if recorded
                        else torch.empty((0, self.model_config.vocab_size), dtype=torch.float32)
                    )
                gaps = [(b - a) / 1e6 for a, b in pairwise(times)]
                generations.append(
                    Generation(
                        seq_id,
                        output,
                        reason,
                        (times[0] - arrival_time) / 1e6 if times else 0.0,
                        gaps,
                    )
                )
            finally:
                if target_allocated:
                    self.target_blocks.free(seq_id)
                if draft_allocated:
                    self.draft_blocks.free(seq_id)
        stats = self.target_blocks.cache_stats()
        queries = stats.queried_blocks - initial.queried_blocks
        hits = stats.hit_blocks - initial.hit_blocks
        kv = KvStats(
            self.target_cache.num_blocks,
            peak_slots,
            peak_live,
            100 * (peak_slots - peak_live) / peak_slots if peak_slots else 0.0,
            100 * hits / queries if queries else None,
        )
        gpu_ms = timer.gpu_ms()
        return SpecResult(
            generations,
            gpu_ms,
            timer.host_ms(),
            torch.cuda.max_memory_allocated(self.device),
            kv,
            rates,
            total_draft,
            total_accepted,
            verification_elapsed_ns / 1e9,
            verification_emitted,
            step_logits,
            self._target_forward_count,
            self._draft_forward_count,
            decode_target_count,
            decode_draft_count,
            sum(gpu_ms[index] for index in decode_indices),
        )
