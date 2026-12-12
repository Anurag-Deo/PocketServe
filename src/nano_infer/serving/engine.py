"""Inference engine joining request scheduling, KV caches, and model execution."""

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from importlib.resources import files
from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor

from nano_infer.config import EngineConfig, ModelConfig
from nano_infer.hub import resolve_model_dir
from nano_infer.model.attention import AttentionPlan
from nano_infer.model.kv_cache import KVCache, NoKVCache, StaticKVCache
from nano_infer.model.paged_cache import PagedKVCache
from nano_infer.model.qwen3 import ModelOptions, Qwen3Model
from nano_infer.runtime import StepTimer
from nano_infer.serving.block_manager import BlockManager
from nano_infer.serving.cuda_graph import DecodeGraphRunner
from nano_infer.serving.request import Request
from nano_infer.serving.sampling import SamplingParams, sample_many
from nano_infer.serving.scheduler import Scheduler
from nano_infer.weights import load_weights

_DEFAULT_SAMPLING = SamplingParams()


def _validate_model(model: Qwen3Model, config: EngineConfig, model_id: str) -> None:
    """Reject supplied models whose identity or execution options differ."""
    if model.config.model_id != model_id:
        raise ValueError(f"model_id mismatch: expected {model_id}, got {model.config.model_id}")
    expected = ModelOptions.from_engine(config)
    for name in (
        "fusions",
        "quant",
        "int4_group_size",
        "attn_backend",
        "fuse_projections",
        "int4_method",
        "compile",
    ):
        if getattr(model.options, name) != getattr(expected, name):
            raise ValueError(f"model option {name} does not match engine configuration")


def default_calibration_prompts() -> tuple[Sequence[int], ...]:
    """Load three calibration prompts disjoint from the eight gate prompts."""
    text = (
        files("nano_infer.configs").joinpath("calibration_prompts.json").read_text(encoding="utf-8")
    )
    return tuple(json.loads(text))


@dataclass(frozen=True)
class Generation:
    """Generated tokens and request-local latency measurements."""

    request_id: int
    token_ids: list[int]
    finish_reason: str
    ttft_ms: float
    itl_ms: list[float]
    token_steps: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class KvStats:
    """Peak live KV allocation and prefix-cache lookup statistics."""

    num_blocks: int
    allocated_slots: int
    live_tokens: int
    wasted_pct: float
    cache_hit_pct: float | None
    allocated_bytes: int = 0


@dataclass(frozen=True)
class RunResult:
    """One generation run and its timing and memory measurements."""

    generations: list[Generation]
    step_gpu_ms: list[float]
    scheduler_ms: list[float]
    peak_memory_bytes: int
    kv: KvStats
    num_waiting_at_end: int
    e2e_p99_ms: float = 0.0
    pool_free_vram_mb: float | None = None
    step_logits: dict[int, Tensor] = field(default_factory=dict)
    decode_step_gpu_ms: list[float] = field(default_factory=list)
    prefill_step_gpu_ms: list[float] = field(default_factory=list)
    decode_step_indices: list[int] = field(default_factory=list)
    peak_concurrent_requests: int = 0
    decode_elapsed_s: float = 0.0
    decode_emitted_tokens: int = 0


@dataclass
class _HostStep:
    requests: list[Request]
    ids: list[int]
    positions: list[int]
    pasts: list[int]
    lengths: list[int]
    offsets: list[int]
    logit_positions: list[int]
    slots: list[int]
    tables: list[list[int]]
    end_positions: list[int]
    padding_rows: list[int]
    cache_rows: list[int]
    decode: bool


@dataclass
class _Step:
    requests: list[Request]
    input_ids: Tensor
    positions: Tensor
    plan: AttentionPlan
    end_positions: list[int]
    padding_rows: list[int]


class LLMEngine:
    """Load one model and execute requests with the configured scheduler."""

    def __init__(
        self,
        config: EngineConfig,
        eos_ids: frozenset[int],
        device: torch.device | None = None,
        calibration_prompts: Sequence[Sequence[int]] | None = None,
        *,
        model: Qwen3Model | None = None,
        model_dir: Path | None = None,
        num_blocks: int | None = None,
        warmup_lengths: Sequence[Sequence[int]] | None = None,
    ) -> None:
        config.validate()
        if config.spec_decode:
            raise ValueError("spec_decode requires its dedicated implementation")
        if config.chunked_prefill and config.max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be positive for chunked_prefill")
        if (
            config.max_batch_size < 1
            or config.max_seq_len < 1
            or config.block_size < 1
            or not 0 < config.kv_pool_fraction <= 1
        ):
            raise ValueError(
                "max_batch_size, max_seq_len, block_size, and kv_pool_fraction must be positive"
            )
        self.config = config
        self.kv_dtype = {
            "bf16": torch.bfloat16,
            "fp8": torch.float8_e4m3fn,
            "int8": torch.int8,
        }[config.kv_dtype]
        self.eos_ids = eos_ids
        self.device = device or torch.device("cuda")
        if self.device.type != "cuda":
            raise ValueError("LLMEngine requires a CUDA device")
        if model is None:
            model_dir = model_dir if model_dir is not None else resolve_model_dir(config.model_id)
            self.model_config = ModelConfig.from_pretrained(model_dir)
            weights = load_weights(model_dir, self.device)
            options = ModelOptions.from_engine(config)
            if config.int4_method == "awq" and config.quant.startswith("int4"):
                prompts = (
                    default_calibration_prompts()
                    if calibration_prompts is None
                    else calibration_prompts
                )
                options = replace(options, calibration_prompts=tuple(prompts))
            self.model = Qwen3Model(self.model_config, weights, options).eval()
            del weights
        else:
            _validate_model(model, config, config.model_id)
            self.model_config = model.config
            self.model = model.eval()
        self.pool_free_vram_mb: float | None = None
        self.blocks: BlockManager | None = None
        if config.kv_cache == "paged":
            self._warmup_paged(warmup_lengths)
            torch.cuda.synchronize(self.device)
            free, _ = torch.cuda.mem_get_info(self.device)
            self.pool_free_vram_mb = free / (1024 * 1024)
            bytes_per_head = self.model_config.head_dim * (
                2 if config.kv_dtype == "bf16" else 1
            ) + (2 if config.kv_dtype in ("fp8", "int8") else 0)
            per_block = (
                self.model_config.num_layers
                * 2
                * config.block_size
                * self.model_config.num_kv_heads
                * bytes_per_head
            )
            requested = int(free * config.kv_pool_fraction)
            num_blocks = requested // per_block if num_blocks is None else num_blocks
            if num_blocks < 1:
                raise ValueError(
                    f"kv_pool_fraction leaves no room for a KV block: free {free} bytes, "
                    f"requested {requested} bytes, block {per_block} bytes"
                )
            self.cache: KVCache = PagedKVCache(
                self.model_config,
                self.device,
                num_blocks,
                dtype=self.kv_dtype,
                block_size=config.block_size,
            )
            self.blocks = BlockManager(num_blocks, config.block_size, config.prefix_cache)
        elif config.kv_cache in ("static", "static_cat"):
            self.cache = StaticKVCache(
                self.model_config,
                self.device,
                config.max_batch_size,
                config.max_seq_len,
                concat=config.kv_cache == "static_cat",
            )
        else:
            self.cache = NoKVCache()
        self.graph: DecodeGraphRunner | None = None
        if config.cuda_graph:
            if config.kv_cache in ("none", "static_cat"):
                raise ValueError("cuda_graph requires a preallocated static or paged cache")
            self.graph = DecodeGraphRunner(
                self.model,
                self.cache,
                config.max_batch_size,
                math.ceil(config.max_seq_len / config.block_size),
                self.device,
            )
            self.graph.capture_all()
            self.cache.reset()

    def _warmup_paged(self, batches: Sequence[Sequence[int]] | None) -> None:
        """Initialize kernels with each workload batch before sizing the pool."""
        if batches is not None:
            if not batches:
                raise ValueError("warmup_lengths must contain at least one batch")
            for batch in batches:
                if (
                    not batch
                    or len(batch) > self.config.max_batch_size
                    or any(length < 1 or length > self.config.max_seq_len for length in batch)
                ):
                    raise ValueError(
                        "warmup_lengths must fit the configured batch and sequence sizes"
                    )
                if self.config.scheduler == "single" and len(batch) != 1:
                    raise ValueError("single scheduler warmup requires one sequence")
                if self.config.chunked_prefill and sum(batch) > self.config.max_num_batched_tokens:
                    raise ValueError("warmup_lengths exceed max_num_batched_tokens")
                lengths = (
                    ([max(batch)] * len(batch))
                    if self.config.scheduler == "static"
                    else list(batch)
                )
                self._warmup_paged_batch(lengths)
            return
        if self.config.chunked_prefill:
            decoders = min(self.config.max_batch_size - 1, self.config.max_num_batched_tokens - 1)
            prefill = min(self.config.max_seq_len, self.config.max_num_batched_tokens - decoders)
            lengths = [prefill, *([1] * decoders)]
        elif self.config.scheduler == "static":
            lengths = [self.config.max_seq_len] * self.config.max_batch_size
        else:
            rows = 1 if self.config.scheduler == "single" else self.config.max_batch_size
            lengths = [self.config.max_seq_len, *([1] * (rows - 1))]
        self._warmup_paged_batch(lengths)

    def _warmup_paged_batch(self, lengths: Sequence[int]) -> None:
        size = len(lengths)
        count = sum(lengths)
        blocks_per_row = [math.ceil(length / self.config.block_size) for length in lengths]
        width = max(blocks_per_row)
        tables: list[list[int]] = []
        slots: list[int] = []
        positions: list[int] = []
        offsets = [0]
        next_block = 0
        for length, num_blocks in zip(lengths, blocks_per_row, strict=True):
            table = list(range(next_block, next_block + num_blocks))
            tables.append(table + [0] * (width - num_blocks))
            slots.extend(next_block * self.config.block_size + index for index in range(length))
            positions.extend(range(length))
            offsets.append(offsets[-1] + length)
            next_block += num_blocks
        cache = PagedKVCache(
            self.model_config,
            self.device,
            next_block,
            dtype=self.kv_dtype,
            block_size=self.config.block_size,
        )
        ids = torch.zeros(count, dtype=torch.int64, device=self.device)
        plan = AttentionPlan(
            torch.zeros(size, dtype=torch.int64, device=self.device),
            torch.tensor(lengths, dtype=torch.int64, device=self.device),
            torch.tensor(offsets, dtype=torch.int64, device=self.device),
            torch.tensor(
                [offset - 1 for offset in offsets[1:]], dtype=torch.int64, device=self.device
            ),
            block_tables=torch.tensor(tables, dtype=torch.int32, device=self.device),
            slot_mapping=torch.tensor(slots, dtype=torch.int64, device=self.device),
            is_decode=all(length == 1 for length in lengths),
        )
        with torch.inference_mode():
            self.model(
                ids, torch.tensor(positions, dtype=torch.int64, device=self.device), plan, cache
            )
        torch.cuda.synchronize(self.device)

    def _prepare(self, requests: list[Request]) -> _Step:
        return self._stage(self._prepare_host(requests))

    def _prepare_host(self, requests: list[Request]) -> _HostStep:
        ids: list[int] = []
        positions: list[int] = []
        pasts: list[int] = []
        lengths: list[int] = []
        offsets = [0]
        logit_positions: list[int] = []
        slots: list[int] = []
        tables: list[list[int]] = []
        end_positions: list[int] = []
        pad_width = 0
        if self.config.scheduler == "static":
            pad_width = max(
                len(request.prompt_ids) + len(request.output_ids) - request.computed_tokens
                for request in requests
            )
        max_context = max(
            self.config.max_seq_len,
            max(request.computed_tokens + pad_width for request in requests),
        )
        table_width = math.ceil(max_context / self.config.block_size)
        decoders = {
            r.request_id
            for r in requests
            if r.output_ids and r.computed_tokens == len(r.prompt_ids) + len(r.output_ids) - 1
        }
        remaining = self.config.max_num_batched_tokens - len(decoders)
        selected: list[Request] = []
        for request in requests:
            tokens = request.prompt_ids + request.output_ids
            start = 0 if self.config.kv_cache == "none" else request.computed_tokens
            count = len(tokens) - start
            if count <= 0:
                raise RuntimeError("scheduled request has no uncomputed tokens")
            if self.config.chunked_prefill and request.request_id not in decoders:
                count = min(count, remaining)
                remaining -= count
                if count == 0:
                    continue
            end = start + count
            new = tokens[start:end]
            selected.append(request)
            ids.extend(new)
            positions.extend(range(start, end))
            if end == len(tokens):
                logit_positions.append(len(ids) - 1)
            padding = max(0, pad_width - len(new))
            ids.extend([0] * padding)
            positions.extend([0] * padding)
            pasts.append(start)
            lengths.append(len(new) + padding)
            offsets.append(len(ids))
            end_positions.append(end)
            if self.blocks is not None:
                slots.extend(self.blocks.writable_slot_mapping(request.request_id, start, len(new)))
                slots.extend([-1] * padding)
                table = self.blocks.block_table(request.request_id)
                tables.append(table + [0] * (table_width - len(table)))

        decode = all(r.request_id in decoders for r in selected) and self.config.kv_cache != "none"
        used_rows = {r.cache_row for r in selected}
        padding_rows = [row for row in range(self.config.max_batch_size) if row not in used_rows]
        return _HostStep(
            selected,
            ids,
            positions,
            pasts,
            lengths,
            offsets,
            logit_positions,
            slots,
            tables,
            end_positions,
            padding_rows,
            [r.cache_row for r in selected],
            decode,
        )

    def _stage(self, host: _HostStep) -> _Step:
        def tensor(values: list[int], dtype: torch.dtype = torch.int64) -> Tensor:
            return torch.tensor(values, dtype=dtype, device=self.device)

        plan = AttentionPlan(
            tensor(host.pasts),
            tensor(host.lengths),
            tensor(host.offsets),
            tensor(host.logit_positions),
            cache_rows=tensor(host.cache_rows) if isinstance(self.cache, StaticKVCache) else None,
            block_tables=torch.tensor(host.tables, dtype=torch.int32, device=self.device)
            if self.blocks is not None
            else None,
            slot_mapping=tensor(host.slots) if self.blocks is not None else None,
            is_decode=host.decode,
        )
        return _Step(
            host.requests,
            tensor(host.ids),
            tensor(host.positions),
            plan,
            host.end_positions,
            host.padding_rows,
        )

    def _timed_step(
        self, scheduler: Scheduler, step: int, timer: StepTimer
    ) -> tuple[_Step | None, Tensor | None]:
        prepared: _Step | None = None

        running: list[Request] = []
        host_step: _HostStep | None = None

        def host() -> None:
            nonlocal running, host_step
            running = scheduler.schedule(step)
            for request in running.copy():
                if len(request.prompt_ids) + len(request.output_ids) >= self.config.max_seq_len:
                    request.finish_reason = "length"
                    scheduler.finish(request)
                    running.remove(request)
            host_step = self._prepare_host(running) if running else None

        def stage() -> None:
            nonlocal prepared
            prepared = self._stage(host_step) if host_step is not None else None

        def forward() -> Tensor | None:
            if prepared is None:
                return None
            if (
                self.graph is not None
                and prepared.plan.is_decode
                and self.graph.buckets
                and len(prepared.requests) <= max(self.graph.buckets)
            ):
                return self.graph.run(
                    prepared.input_ids, prepared.positions, prepared.plan, prepared.padding_rows
                )
            return self.model(prepared.input_ids, prepared.positions, prepared.plan, self.cache)

        _, logits = timer.measure(host, forward, prepare_fn=stage)
        return prepared, logits

    @torch.inference_mode()
    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams | Sequence[SamplingParams] = _DEFAULT_SAMPLING,
        arrival_steps: Sequence[int] | None = None,
        warmup_steps: int = 0,
        return_logits: bool = False,
        max_concurrency: int | None = None,
    ) -> RunResult:
        """Generate responses for arrival-ordered prompts and return measurements."""
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative")
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        if warmup_steps and prompts:
            self.generate([prompts[0]], SamplingParams(max_new_tokens=warmup_steps))
        parameters = [params] * len(prompts) if isinstance(params, SamplingParams) else list(params)
        arrivals = [0] * len(prompts) if arrival_steps is None else list(arrival_steps)
        if len(parameters) != len(prompts) or len(arrivals) != len(prompts):
            raise ValueError("params and arrival_steps must match prompts")
        scheduler_config = self.config
        if max_concurrency is not None:
            scheduler_config = replace(
                self.config, max_batch_size=min(max_concurrency, self.config.max_batch_size)
            )
        scheduler = Scheduler(self.blocks, scheduler_config)
        initial_stats = self.blocks.cache_stats() if self.blocks is not None else None
        requests = [
            Request(i, list(prompt), parameters[i], arrivals[i]) for i, prompt in enumerate(prompts)
        ]
        for request in requests:
            scheduler.add(request)
        self.cache.reset() if self.blocks is None else None
        timer = StepTimer()
        generator = torch.Generator(device=self.device)
        generator.manual_seed(0)
        token_times: dict[int, list[int]] = {r.request_id: [] for r in requests}
        recorded_logits: dict[int, list[Tensor]] = (
            {r.request_id: [] for r in requests} if return_logits else {}
        )
        decode_steps: list[int] = []
        prefill_steps: list[int] = []
        arrival_times: dict[int, int] = {}
        peak_allocated = peak_live = peak_concurrent = 0
        peak_allocated_bytes = self.cache.allocated_kv_bytes
        torch.cuda.reset_peak_memory_stats(self.device)
        step = 0
        while scheduler.waiting or scheduler.running:
            now = time.perf_counter_ns()
            for request in requests:
                if request.arrival_step <= step and request.request_id not in arrival_times:
                    arrival_times[request.request_id] = now

            prepared, logits = self._timed_step(scheduler, step, timer)
            peak_concurrent = max(peak_concurrent, len(scheduler.running))
            if prepared is None or logits is None:
                step += 1
                continue
            if prepared.plan.is_decode or (
                self.config.kv_cache == "none" and all(r.output_ids for r in prepared.requests)
            ):
                decode_steps.append(step)
            else:
                prefill_steps.append(step)
            if self.blocks is not None:
                for request, end in zip(prepared.requests, prepared.end_positions, strict=True):
                    self.blocks.mark_computed(request.request_id, end)
                allocated = self.blocks.allocated_slots()
                live = self.blocks.live_tokens([r.request_id for r in scheduler.running])
            elif isinstance(self.cache, StaticKVCache):
                allocated = self.cache.allocated_kv_bytes // self.model_config.kv_bytes_per_token
                live = sum(r.computed_tokens for r in scheduler.running) + sum(
                    end - request.computed_tokens
                    for request, end in zip(prepared.requests, prepared.end_positions, strict=True)
                )
            else:
                allocated = live = 0
            peak_allocated_bytes = max(peak_allocated_bytes, self.cache.allocated_kv_bytes)
            peak_allocated = max(peak_allocated, allocated)
            peak_live = max(peak_live, live)
            ready = [
                request
                for request, end in zip(prepared.requests, prepared.end_positions, strict=True)
                if end == len(request.prompt_ids) + len(request.output_ids)
            ]
            samples = [
                sample(logits[i : i + 1], request.params, generator)
                for i, request in enumerate(ready)
            ]
            tokens = torch.cat(samples).tolist() if samples else []
            if return_logits and ready:
                cpu_logits = logits.detach().cpu()
                for i, request in enumerate(ready):
                    recorded_logits[request.request_id].append(cpu_logits[i])
            stamp = time.perf_counter_ns()
            for request, end in zip(prepared.requests, prepared.end_positions, strict=True):
                request.computed_tokens = end
            for request, token in zip(ready, tokens, strict=True):
                request.output_ids.append(token)
                request.token_steps.append(step)
                token_times[request.request_id].append(stamp)
                if token in self.eos_ids:
                    request.finish_reason = "stop"
                elif (
                    len(request.output_ids) >= request.params.max_new_tokens
                    or len(request.prompt_ids) + len(request.output_ids) >= self.config.max_seq_len
                ):
                    request.finish_reason = "length"
                if request.finish_reason is not None:
                    scheduler.finish(request)
            step += 1
        scheduler.release_batch()
        gpu_ms = timer.gpu_ms()
        generations = []
        latencies = []
        for request in requests:
            times = token_times[request.request_id]
            gaps = [(b - a) / 1e6 for a, b in pairwise(times)]
            ttft = (times[0] - arrival_times[request.request_id]) / 1e6 if times else 0.0
            generations.append(
                Generation(
                    request.request_id,
                    request.output_ids,
                    request.finish_reason or "length",
                    ttft,
                    gaps,
                    request.token_steps.copy(),
                )
            )
            latencies.append(sum(gaps))
        stats = self.blocks.cache_stats() if self.blocks is not None else None
        queries = (
            stats.queried_blocks - initial_stats.queried_blocks
            if stats is not None and initial_stats is not None
            else 0
        )
        hits = (
            stats.hit_blocks - initial_stats.hit_blocks
            if stats is not None and initial_stats is not None
            else 0
        )
        hit_pct = 100 * hits / queries if queries else None
        kv = KvStats(
            self.cache.num_blocks if isinstance(self.cache, PagedKVCache) else 0,
            peak_allocated,
            peak_live,
            100 * (peak_allocated - peak_live) / peak_allocated if peak_allocated else 0.0,
            hit_pct,
            peak_allocated_bytes,
        )
        latencies.sort()
        rank = (len(latencies) - 1) * 0.99
        lower = math.floor(rank)
        e2e = (
            latencies[lower] + (latencies[math.ceil(rank)] - latencies[lower]) * (rank - lower)
            if latencies
            else 0.0
        )
        return RunResult(
            generations,
            gpu_ms,
            timer.host_ms(),
            torch.cuda.max_memory_allocated(self.device),
            kv,
            len(scheduler.waiting),
            e2e,
            self.pool_free_vram_mb,
            {
                request_id: torch.stack(rows)
                if rows
                else torch.empty((0, self.model_config.vocab_size))
                for request_id, rows in recorded_logits.items()
            }
            if return_logits
            else {},
            [gpu_ms[index] for index in decode_steps],
            [gpu_ms[index] for index in prefill_steps],
            decode_steps,
            peak_concurrent,
            (token_times[0][-1] - token_times[0][0]) / 1e9
            if len(requests) == 1 and len(token_times[0]) > 1
            else 0.0,
            max(0, len(token_times[0]) - 1) if len(requests) == 1 else 0,
        )

    def max_concurrent_requests(self, prompt_len: int, gen_len: int) -> int:
        """Return physical cache capacity for sequences of the specified lengths."""
        if prompt_len < 1 or gen_len < 0 or prompt_len + gen_len > self.config.max_seq_len:
            raise ValueError("requested sequence length is outside max_seq_len")
        if isinstance(self.cache, StaticKVCache):
            return self.cache.max_batch_size
        if self.blocks is None:
            return 1
        blocks_per_request = math.ceil((prompt_len + gen_len) / self.config.block_size)
        assert isinstance(self.cache, PagedKVCache)
        return self.cache.num_blocks // blocks_per_request
