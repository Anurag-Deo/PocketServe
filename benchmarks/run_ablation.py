"""Run reproducible ablations and append measured, correctness-gated results."""

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

import pynvml
import torch
import triton
import yaml
from torch import Tensor

from nano_infer.config import EngineConfig
from nano_infer.eval.correctness import GateReport, Oracle, check_lossless, load_oracle
from nano_infer.eval.quality import check_lossy, kl_divergence, perplexity
from nano_infer.hub import load_tokenizer, resolve_model_dir
from nano_infer.model.attention import AttentionPlan
from nano_infer.model.kv_cache import StaticKVCache
from nano_infer.model.paged_cache import PagedKVCache
from nano_infer.runtime import (
    ResultLine,
    gpu_lock,
    load_hardware,
    new_run_id,
    sample_gpu,
    write_result,
)
from nano_infer.serving.block_manager import BlockManager
from nano_infer.serving.engine import LLMEngine, RunResult
from nano_infer.serving.sampling import SamplingParams

if __package__:
    from benchmarks.stages import STAGES
    from benchmarks.workloads import (
        WorkloadRequest,
        interruption,
        shared_prefix_mix,
        speculative_domain,
        track_a_prompt,
        variable_mix,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from stages import STAGES
    from workloads import (
        WorkloadRequest,
        interruption,
        shared_prefix_mix,
        speculative_domain,
        track_a_prompt,
        variable_mix,
    )

RESULTS = Path("results")
MIB = 1024 * 1024


def parse_overrides(values: list[str]) -> dict[str, Any]:
    """Parse and validate YAML-valued EngineConfig command-line assignments."""
    valid = {field.name for field in fields(EngineConfig)}
    result: dict[str, Any] = {}
    for assignment in values:
        name, separator, value = assignment.partition("=")
        if not separator or not name or not value:
            raise ValueError(f"Expected flag=value, got {assignment!r}")
        if name not in valid:
            raise ValueError(f"unknown EngineConfig field: {name}")
        result[name] = yaml.safe_load(value)
    return result


def _configure(stage_id: str, overrides: dict[str, Any], **defaults: Any) -> EngineConfig:
    values = {**defaults, **overrides}
    if "triton_fusions" in values:
        if not isinstance(values["triton_fusions"], (list, set, frozenset)):
            raise ValueError("triton_fusions must be a YAML list")
        values["triton_fusions"] = frozenset(values["triton_fusions"])
    config = replace(EngineConfig.for_stage(stage_id), **values)
    config.validate()
    return config


def _gate_kind(config: EngineConfig) -> Literal["lossless", "lossy", "speculative"]:
    if config.spec_decode:
        return "speculative"
    return "lossy" if config.quant != "bf16" or config.kv_dtype != "bf16" else "lossless"


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile
    low = math.floor(rank)
    return ordered[low] + (ordered[math.ceil(rank)] - ordered[low]) * (rank - low)


@torch.inference_mode()
def _prefill_logits(
    engine: LLMEngine, ids: Tensor, logit_range: tuple[int, int] | None = None
) -> Tensor:
    """Run the stage's actual cache and attention path on a single independent prompt."""
    ids = ids.reshape(-1).to(engine.device)
    length = ids.numel()
    if length > engine.config.max_seq_len:
        raise ValueError("quality window exceeds max_seq_len")
    positions = torch.arange(length, device=engine.device, dtype=torch.int64)
    one = torch.tensor([length], device=engine.device, dtype=torch.int64)
    kwargs: dict[str, Any] = {}
    if isinstance(engine.cache, StaticKVCache):
        engine.cache.reset()
        kwargs["cache_rows"] = torch.zeros(1, device=engine.device, dtype=torch.int64)
    elif isinstance(engine.cache, PagedKVCache):
        blocks = math.ceil(length / engine.config.block_size)
        if blocks > engine.cache.num_blocks:
            raise ValueError("quality window exceeds the KV pool")
        kwargs["block_tables"] = torch.arange(blocks, device=engine.device, dtype=torch.int32)[None]
        kwargs["slot_mapping"] = positions
    plan = AttentionPlan(
        torch.zeros(1, device=engine.device, dtype=torch.int64),
        one,
        torch.tensor([0, length], device=engine.device, dtype=torch.int64),
        positions[slice(*logit_range)] if logit_range is not None else positions[-1:],
        is_decode=False,
        **kwargs,
    )
    return engine.model(ids, positions, plan, engine.cache)


def _score_slice(engine: LLMEngine, window: Tensor, first: int, end: int, _ids: Tensor) -> Tensor:
    return _prefill_logits(engine, window, (first, end + 1))


def _ppl(engine: LLMEngine, oracle: Oracle) -> float:
    tokens = oracle.wikitext_tokens[: 32 * 2048]
    if tokens.numel() < 32 * 2048:
        raise ValueError("oracle WikiText tokens contain fewer than 32 complete windows")
    total_nll = 0.0
    total_predictions = 0
    for start in range(0, 32 * 2048, 2048):
        window = tokens[start : start + 2048]
        for first in range(0, 2047, 256):
            end = min(first + 256, 2047)
            # The scorer sees the full context but projects only this slice.
            # perplexity ignores its last output row, so include that row too.
            segment = window[first : end + 1]
            value = perplexity(
                partial(_score_slice, engine, window, first, end),
                segment,
                window=segment.numel(),
            )
            count = end - first
            total_nll += math.log(value) * count
            total_predictions += count
    return math.exp(total_nll / total_predictions)


def _lossless_gate(engine: LLMEngine, oracle: Oracle) -> GateReport:
    result = engine.generate(oracle.prompts, SamplingParams(max_new_tokens=64), return_logits=True)
    generations = sorted(result.generations, key=lambda item: item.request_id)
    tokens = torch.tensor([generation.token_ids for generation in generations], dtype=torch.int64)
    logits = torch.stack([result.step_logits[generation.request_id] for generation in generations])
    return check_lossless(tokens, logits, oracle)


def _lossy_gate(
    engine: LLMEngine, oracle: Oracle, baseline: float
) -> tuple[GateReport, float, float]:
    ppl = _ppl(engine, oracle)
    logits = torch.cat(
        [
            _prefill_logits(engine, torch.tensor(prompt, dtype=torch.int64)).cpu()
            for prompt in oracle.prompts
        ]
    )
    kl = kl_divergence(oracle.prefill_logits, logits)
    generations = engine.generate(oracle.prompts, SamplingParams(max_new_tokens=64)).generations
    tokens = torch.tensor(
        [
            generation.token_ids
            for generation in sorted(generations, key=lambda item: item.request_id)
        ]
    )
    exact_match_pct = 100 * (tokens == oracle.greedy_tokens).float().mean().item()
    return replace(check_lossy(ppl, kl, baseline), exact_match_pct=exact_match_pct), ppl, kl


def _baseline_ppl(oracle: Oracle, model_id: str) -> float:
    config = _configure(
        "A2",
        {"model_id": model_id},
        max_batch_size=1,
        max_seq_len=max(2048, max(map(len, oracle.prompts)) + 64),
    )
    engine = LLMEngine(config, frozenset())
    value = _ppl(engine, oracle)
    del engine
    torch.cuda.empty_cache()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "baseline_ppl.json").write_text(
        json.dumps({"ppl": value, "windows": 32}, indent=2) + "\n", encoding="utf-8"
    )
    return value


def _spec_gate(decoder: Any, oracle: Oracle, expected: list[list[int]]) -> GateReport:
    params = SamplingParams(max_new_tokens=64)
    speculative = decoder.generate(oracle.prompts, params)
    actual = [generation.token_ids for generation in speculative.generations]
    total = sum(len(row) for row in expected)
    matches = sum(
        a == b
        for row, ref in zip(actual, expected, strict=True)
        for a, b in zip(row, ref, strict=False)
    )
    passed = actual == expected
    return GateReport(
        passed,
        100 * matches / total if total else 0.0,
        0.0,
        0,
        "Speculative tokens match target greedy tokens"
        if passed
        else "Speculative tokens differ from target greedy tokens",
    )


def _timeline(result: RunResult) -> list[float]:
    steps: dict[int, list[float]] = {}
    for generation in result.generations[:8]:
        for step, gap in zip(generation.token_steps[1:], generation.itl_ms, strict=True):
            steps.setdefault(step, []).append(gap)
    return [statistics.median(steps[step]) for step in sorted(steps)]


def _paged_cache_bytes(cache: PagedKVCache, block_size: int) -> tuple[int, int]:
    total = cache.pool.numel() * cache.pool.element_size()
    if cache.scales is not None:
        total += cache.scales.numel() * cache.scales.element_size()
    return total, total // (cache.num_blocks * block_size)


def _driver_version() -> str:
    pynvml.nvmlInit()
    try:
        version = pynvml.nvmlSystemGetDriverVersion()
        return version.decode() if isinstance(version, bytes) else str(version)
    finally:
        pynvml.nvmlShutdown()


def _execute(
    engine: LLMEngine, requests: list[WorkloadRequest], concurrency: int | None, temperature: float
) -> tuple[RunResult, float]:
    params = [
        SamplingParams(max_new_tokens=request.max_new_tokens, temperature=temperature)
        for request in requests
    ]
    start = time.perf_counter()
    result = engine.generate(
        [request.prompt_token_ids for request in requests],
        params,
        arrival_steps=[request.arrival_step for request in requests],
        max_concurrency=concurrency,
    )
    return result, time.perf_counter() - start


def _record(
    stage_id: str,
    config: EngineConfig,
    engine: Any,
    requests: list[WorkloadRequest],
    variant: dict[str, Any],
    gate: GateReport,
    ppl: float | None,
    kl: float | None,
    *,
    prefix_requested: int | None = None,
    timeline: bool = False,
    decoder: Any = None,
) -> None:
    hardware = load_hardware(RESULTS)
    # Warm a disjoint prompt, preserving the requested initial prefix-cache state.
    engine.generate([track_a_prompt(128)], SamplingParams(max_new_tokens=10))
    if decoder is None and config.prefix_cache:
        assert isinstance(engine.cache, PagedKVCache)
        engine.blocks = BlockManager(engine.cache.num_blocks, config.block_size, True)
    if prefix_requested:
        engine.generate(
            [requests[0].prompt_token_ids[:prefix_requested]], SamplingParams(max_new_tokens=1)
        )
    torch.cuda.synchronize()
    before = sample_gpu()
    result: Any
    if decoder is None:
        concurrency = int(variant["concurrency"]) if "concurrency" in variant else None
        result, elapsed = _execute(
            engine, requests, concurrency, float(variant.get("temperature", 0))
        )
    else:
        started = time.perf_counter()
        result = decoder.generate(
            [r.prompt_token_ids for r in requests],
            [
                SamplingParams(
                    max_new_tokens=r.max_new_tokens,
                    temperature=float(variant.get("temperature", 0.0)),
                )
                for r in requests
            ],
        )
        elapsed = time.perf_counter() - started
    torch.cuda.synchronize()
    after = sample_gpu()
    generations = result.generations
    gaps = [gap for generation in generations for gap in generation.itl_ms]
    tpots = [statistics.mean(g.itl_ms) for g in generations if g.itl_ms]
    decoded = sum(max(0, len(g.token_ids) - 1) for g in generations)
    if decoder is not None:
        # Speculation interleaves draft and verification passes, so use elapsed
        # inter-token time after each request's first output, not prefill events.
        decode_ms = sum(gap for generation in generations for gap in generation.itl_ms)
    elif config.kv_cache == "none":
        decode_ms = sum(result.step_gpu_ms[1:])
    else:
        decode_ms = sum(result.decode_step_gpu_ms)
    decode_rate = 1000 * decoded / decode_ms if decode_ms > 0 else 0.0
    total_tokens = sum(len(r.prompt_token_ids) for r in requests) + sum(
        len(g.token_ids) for g in generations
    )
    kv_bytes = engine.model_config.kv_bytes_per_token
    cache = engine.target_cache if decoder is not None else engine.cache
    if isinstance(cache, PagedKVCache):
        kv_cache_bytes, kv_bytes = _paged_cache_bytes(cache, config.block_size)
        if decoder is not None:
            draft_bytes, draft_per_token = _paged_cache_bytes(
                decoder.draft_cache, config.block_size
            )
            kv_cache_bytes += draft_bytes
            kv_bytes += draft_per_token
    elif isinstance(cache, StaticKVCache) and not cache.concat:
        kv_cache_bytes = config.max_batch_size * config.max_seq_len * kv_bytes
    else:
        kv_cache_bytes = result.kv.allocated_slots * kv_bytes
    notes = gate.detail
    if ppl is not None:
        notes += (
            "; quality measured in a separate instance with the same model options "
            "and decode graphs off, 32 WikiText windows; perplexity reference: engine BF16 "
            "(results/baseline_ppl.json)"
        )
    if stage_id == "B8":
        notes += "; max_concurrent_requests is the configured static batch size"
    notes += (
        "; arrival policy: all at step zero" if not timeline else "; long prompt arrives at step 80"
    )
    capacity_length = max(len(r.prompt_token_ids) for r in requests)
    capacity_gen = max(r.max_new_tokens for r in requests)
    e2e = _percentile([sum(g.itl_ms) for g in generations], 0.99)
    if decoder is not None:
        assert isinstance(cache, PagedKVCache)
        capacity = cache.num_blocks // math.ceil(
            (capacity_length + capacity_gen) / config.block_size
        )
    else:
        capacity = engine.max_concurrent_requests(capacity_length, capacity_gen)
    if stage_id.startswith("B"):
        decode_rate = sum(len(g.token_ids) for g in generations) / elapsed
    line = ResultLine(
        stage_id=stage_id,
        track=STAGES[stage_id].track,
        config_flags=asdict(config),
        cumulative=True,
        run_id=new_run_id(),
        timestamp=datetime.now(UTC).isoformat(),
        gpu_name=hardware.gpu_name,
        driver_version=_driver_version(),
        torch_version=str(torch.__version__),
        triton_version=triton.__version__,
        sdpa_backend=hardware.sdpa_decode_kernel,
        prompt_len=len(requests[0].prompt_token_ids) if STAGES[stage_id].track == "A" else None,
        gen_len=requests[0].max_new_tokens if STAGES[stage_id].track == "A" else None,
        batch_size=config.max_batch_size,
        num_requests=len(requests),
        ttft_ms=(
            result.step_gpu_ms[0]
            if config.kv_cache == "none"
            else sum(result.prefill_step_gpu_ms)
            if STAGES[stage_id].track == "A" and decoder is None
            else _percentile([g.ttft_ms for g in generations], 0.5)
        ),
        e2e_p99_ms=e2e,
        tpot_p50_ms=_percentile(tpots, 0.5),
        tpot_p99_ms=_percentile(tpots, 0.99),
        itl_p99_ms=_percentile(gaps, 0.99),
        decode_tok_s=decode_rate,
        total_tok_s=total_tokens / elapsed,
        mbu_pct=100
        * engine.model.bytes_per_decode_token()
        * decode_rate
        / (hardware.copy_bandwidth_gbs * 1e9),
        peak_vram_mb=result.peak_memory_bytes / MIB,
        weights_mb=engine.model.bytes_per_decode_token() / MIB,
        kv_cache_mb=kv_cache_bytes / MIB,
        kv_live_mb=result.kv.live_tokens * kv_bytes / MIB,
        wasted_kv_pct=result.kv.wasted_pct,
        max_concurrent_requests=capacity,
        cpu_sched_p50_ms=_percentile(result.scheduler_ms, 0.5),
        cpu_sched_p99_ms=_percentile(result.scheduler_ms, 0.99),
        compile_time_s=engine.model.compile_time_s,
        gpu_clock_mhz={"before": before.clock_mhz, "after": after.clock_mhz},
        gpu_power_w=(before.power_w + after.power_w) / 2,
        gpu_temp_c=max(before.temp_c, after.temp_c),
        wikitext_ppl=ppl,
        kl_to_oracle=kl,
        exact_match_pct=gate.exact_match_pct,
        prefix_cache_hit_pct=result.kv.cache_hit_pct,
        num_kv_blocks=result.kv.num_blocks,
        pool_free_vram_mb=engine.pool_free_vram_mb,
        variant=variant,
        itl_timeline_ms=_timeline(result) if timeline else None,
        passed_gate=gate.passed,
        notes=notes,
        spec_acceptance_rate=(
            result.num_accepted_tokens / result.num_draft_tokens
            if decoder is not None and result.num_draft_tokens
            else None
        ),
    )
    write_result(line, RESULTS)
    print(f"{stage_id}: {'PASS' if gate.passed else 'FAIL'} {gate.detail}", flush=True)


def _stage_runs(
    stage_id: str, quick: bool, tokenizer: Any, overrides: dict[str, Any]
) -> list[tuple[list[WorkloadRequest], dict[str, Any]]]:
    stage = STAGES[stage_id]
    if stage_id == "A12":
        domains = ("code",) if quick else ("code", "qa", "creative")
        ks = (
            (overrides["spec_k"],)
            if "spec_k" in overrides
            else ((4,) if quick else (2, 3, 4, 5, 6, 8))
        )
        quants = (
            (overrides["quant"],)
            if "quant" in overrides
            else (("int4_triton",) if quick else ("bf16", "int4_triton"))
        )
        temperatures = (0.0,) if quick else (0.0, 1.0)
        runs = []
        for domain in domains:
            requests = speculative_domain(tokenizer, domain)
            if quick:
                requests = [WorkloadRequest(requests[0].prompt_token_ids, 32)]
            for k in ks:
                for quant in quants:
                    for temperature in temperatures:
                        runs.append(
                            (
                                requests,
                                {
                                    "domain": domain,
                                    "spec_k": k,
                                    "quant": quant,
                                    "temperature": temperature,
                                },
                            )
                        )
        return runs
    if stage.track == "A":
        lengths = (
            (128,)
            if quick
            else ((128, 1024, 4096, 8192) if stage_id == "A7" else (128, 1024, 4096))
        )
        if stage_id == "A6" and not quick:
            groups = (
                (overrides["int4_group_size"],) if "int4_group_size" in overrides else (64, 128)
            )
            methods = (overrides["int4_method"],) if "int4_method" in overrides else ("rtn", "awq")
            return [
                (
                    [WorkloadRequest(track_a_prompt(length), 256)],
                    {"int4_group_size": group, "int4_method": method},
                )
                for length in lengths
                for group in groups
                for method in methods
            ]
        if stage_id == "A7" and not quick:
            quants = (overrides["quant"],) if "quant" in overrides else ("bf16", "int4_triton")
            return [
                ([WorkloadRequest(track_a_prompt(length), 256)], {"quant": quant})
                for length in lengths
                for quant in quants
            ]
        return [
            ([WorkloadRequest(track_a_prompt(length), 32 if quick else 256)], {})
            for length in lengths
        ]
    mix = variable_mix(tokenizer)
    if quick:
        eligible = [request for request in mix if len(request.prompt_token_ids) >= 128]
        if len(eligible) < 8:
            raise ValueError("quick variable workload needs eight prompts of at least 128 tokens")
        mix = [WorkloadRequest(request.prompt_token_ids[:128], 32) for request in eligible[:8]]
    runs: list[tuple[list[WorkloadRequest], dict[str, Any]]] = []
    batches = (8,) if quick or stage_id != "B8" else (4, 8, 16)
    concurrencies = (8,) if quick else (1, 4, 8, 16, 32, 64)
    for batch in batches:
        for concurrency in concurrencies:
            variant: dict[str, Any] = {"concurrency": concurrency}
            if stage_id == "B8":
                variant["max_batch_size"] = batch
            runs.append((mix, variant))
    if not quick and "shared_prefix" in stage.workloads:
        shared = shared_prefix_mix(tokenizer)
        for cached in (0, 750, 1344):
            runs.append(
                (
                    shared,
                    {
                        "workload": "shared_prefix",
                        "prefix_cached_tokens_requested": cached,
                        "prefix_cached_tokens": cached // 16 * 16,
                    },
                )
            )
        runs.append((interruption(tokenizer), {"workload": "interruption"}))
    return runs


def main() -> int:
    """Parse the CLI, hold the GPU lock, and run all requested stage variants."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", choices=STAGES)
    group.add_argument("--all", action="store_true")
    parser.add_argument("--set", dest="overrides", nargs="+", action="extend", default=[])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    try:
        overrides = parse_overrides(args.overrides)
    except ValueError as exc:
        parser.error(str(exc))
    failed = False
    with gpu_lock():
        oracle = load_oracle(RESULTS)
        baseline: float | None = None
        for stage_id in STAGES if args.all else [args.stage]:
            stage = STAGES[stage_id]
            base = _configure(stage_id, overrides)
            base_gate = _gate_kind(base)
            model_dir = resolve_model_dir(base.model_id)
            tokenizer = load_tokenizer(model_dir)
            eos_ids = frozenset()  # Fixed-length benchmarks and gates must not stop at EOS.
            for requests, variant in _stage_runs(stage_id, args.quick, tokenizer, overrides):
                max_len = max(
                    max(len(r.prompt_token_ids) + r.max_new_tokens for r in requests),
                    max(map(len, oracle.prompts)) + 64,
                    2048 if base_gate == "lossy" else 0,
                )
                batch = (
                    1
                    if stage.track == "A"
                    else int(variant.get("max_batch_size", variant.get("concurrency", 8)))
                )
                if variant.get("workload") == "interruption":
                    batch = 9
                variant_flags = {
                    key: variant[key]
                    for key in ("spec_k", "quant", "int4_group_size", "int4_method")
                    if key in variant
                }
                config = _configure(
                    stage_id,
                    {**variant_flags, **overrides},
                    max_batch_size=batch,
                    max_seq_len=max_len,
                )
                gate_kind = _gate_kind(config)
                if gate_kind == "lossy" and baseline is None:
                    baseline = _baseline_ppl(oracle, config.model_id)
                if "prefix_cached_tokens_requested" in variant:
                    variant["prefix_cached_tokens"] = (
                        int(variant["prefix_cached_tokens_requested"])
                        // config.block_size
                        * config.block_size
                    )
                decoder = None
                if gate_kind == "speculative":
                    from nano_infer.serving.speculative import SpeculativeDecoder

                    target = LLMEngine(replace(config, spec_decode=False), eos_ids)
                    reference = target.generate(oracle.prompts, SamplingParams(max_new_tokens=64))
                    expected = [generation.token_ids for generation in reference.generations]
                    del target, reference
                    torch.cuda.empty_cache()
                    decoder = SpeculativeDecoder(config, eos_ids)
                    engine = decoder
                    gate = _spec_gate(decoder, oracle, expected)
                    ppl = kl = None
                else:
                    if gate_kind == "lossless":
                        engine = LLMEngine(config, eos_ids)
                        gate = _lossless_gate(engine, oracle)
                        ppl = kl = None
                    else:
                        assert baseline is not None
                        # Quality projects every prefill position to the full vocabulary;
                        # reserve room for those logits rather than filling VRAM with KV pool.
                        quality_config = replace(
                            config,
                            max_batch_size=1,
                            cuda_graph=False,
                            kv_pool_fraction=min(config.kv_pool_fraction, 0.20),
                        )
                        quality_engine = LLMEngine(quality_config, eos_ids)
                        gate, ppl, kl = _lossy_gate(quality_engine, oracle, baseline)
                        del quality_engine
                        torch.cuda.empty_cache()
                        engine = LLMEngine(config, eos_ids)
                failed |= not gate.passed
                for _ in range(args.repeat):
                    _record(
                        stage_id,
                        config,
                        engine,
                        requests,
                        {**variant, **overrides},
                        gate,
                        ppl,
                        kl,
                        prefix_requested=int(variant.get("prefix_cached_tokens_requested", 0)),
                        timeline=variant.get("workload") == "interruption",
                        decoder=decoder,
                    )
                del engine, decoder
                torch.cuda.empty_cache()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
