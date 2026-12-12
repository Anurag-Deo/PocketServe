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
from nano_infer.model.qwen3 import Qwen3Model
from nano_infer.quant.pack_int4 import PackedInt4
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
from nano_infer.serving.speculative import SpecResult, SpeculativeDecoder

if __package__:
    from benchmarks.stages import STAGES, run_matrix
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
    from stages import STAGES, run_matrix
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


def _ppl(engine: LLMEngine, oracle: Oracle, quick: bool = True) -> float:
    tokens = oracle.wikitext_tokens[: 32 * 2048] if quick else oracle.wikitext_tokens
    if quick and tokens.numel() < 32 * 2048:
        raise ValueError("oracle WikiText tokens contain fewer than 32 complete windows")
    total_nll = 0.0
    total_predictions = 0
    for start in range(0, tokens.numel(), 2048):
        window = tokens[start : start + 2048]
        for first in range(0, window.numel() - 1, 256):
            end = min(first + 256, window.numel() - 1)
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
    engine: LLMEngine, oracle: Oracle, baseline: float, quick: bool
) -> tuple[GateReport, float, float]:
    ppl = _ppl(engine, oracle, quick)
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


def _baseline_ppl(oracle: Oracle, model_id: str, model_dir: Path) -> float:
    config = _configure(
        "A2",
        {"model_id": model_id},
        max_batch_size=1,
        max_seq_len=max(2048, max(map(len, oracle.prompts)) + 64),
    )
    engine = LLMEngine(config, frozenset(), model_dir=model_dir)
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
    speculative = decoder.generate(oracle.prompts, params, record_logits=True)
    generations = sorted(speculative.generations, key=lambda item: item.request_id)
    actual = [generation.token_ids for generation in generations]
    if decoder.config.quant == "bf16":
        tokens = torch.tensor(actual, dtype=torch.int64)
        logits = torch.stack([speculative.step_logits[g.request_id] for g in generations])
        return check_lossless(tokens, logits, oracle)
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


def _workload_capacity(requests: list[WorkloadRequest]) -> int:
    return max(len(request.prompt_token_ids) + request.max_new_tokens for request in requests)


def _decode_rate(result: RunResult) -> float | None:
    steps = set(result.decode_step_indices)
    tokens = sum(
        step in steps for generation in result.generations for step in generation.token_steps
    )
    elapsed_ms = sum(result.decode_step_gpu_ms)
    return 1000 * tokens / elapsed_ms if elapsed_ms else None


def _spec_decode_rate(result: SpecResult) -> float | None:
    return (
        result.verification_emitted_tokens / result.verification_elapsed_s
        if result.verification_elapsed_s > 0
        else None
    )


def _model_bandwidth_pct(
    weight_bytes: int, times_ms: list[float], bandwidth_gbs: float
) -> float | None:
    elapsed_ms = sum(times_ms)
    return (
        100 * weight_bytes * len(times_ms) / (elapsed_ms / 1000 * bandwidth_gbs * 1e9)
        if elapsed_ms
        else None
    )


def _weight_bytes_read(model: Qwen3Model) -> int:
    """Count packed reads and the unpacked matrix read by naive INT4 matmul."""
    total = model.bytes_per_decode_token()
    if model.options.quant == "int4_naive":
        for _, linear in model.linears():
            if isinstance(linear.weight, PackedInt4):
                total += math.prod(linear.weight.shape) * 2
    return total


def _compare_generated(
    reference: RunResult, actual: RunResult | SpecResult, gate: GateReport
) -> GateReport:
    """Check the timed configuration on a workload prompt, allowing measured near ties."""
    expected = reference.generations[0].token_ids
    observed = actual.generations[0].token_ids
    if len(expected) != len(observed):
        return replace(
            gate, passed=False, detail=gate.detail + "; timed workload output length differs"
        )
    ref_logits = reference.step_logits[reference.generations[0].request_id]
    actual_logits = actual.step_logits[actual.generations[0].request_id]
    for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
        if left != right:
            noise = (ref_logits[: index + 1] - actual_logits[: index + 1]).abs().max().item()
            top = ref_logits[index].topk(2).values
            margin = (top[0] - top[1]).item()
            if noise < margin:
                return replace(
                    gate,
                    passed=False,
                    detail=gate.detail + "; timed workload diverged outside logit noise",
                )
            break
    return gate


def _record_failure(
    stage_id: str,
    config: EngineConfig,
    variant: dict[str, Any],
    cumulative: bool,
    gate: GateReport,
    ppl: float | None,
    kl: float | None,
) -> None:
    hardware = load_hardware(RESULTS)
    line = ResultLine(
        stage_id=stage_id,
        track=STAGES[stage_id].track,
        config_flags=asdict(config),
        cumulative=cumulative,
        run_id=new_run_id(),
        timestamp=datetime.now(UTC).isoformat(),
        gpu_name=hardware.gpu_name,
        driver_version=_driver_version(),
        torch_version=str(torch.__version__),
        triton_version=triton.__version__,
        sdpa_backend=hardware.sdpa_decode_kernel if config.attn_backend == "sdpa" else None,
        variant=variant,
        passed_gate=False,
        exact_match_pct=gate.exact_match_pct,
        wikitext_ppl=ppl,
        kl_to_oracle=kl,
        notes=gate.detail,
    )
    write_result(line, RESULTS)
    print(f"{stage_id}: FAIL {gate.detail}", flush=True)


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
    gate: GateReport | None,
    ppl: float | None,
    kl: float | None,
    *,
    prefix_requested: int | None = None,
    timeline: bool = False,
    decoder: Any = None,
    cumulative: bool = True,
    quick: bool = False,
    publish: bool = True,
) -> ResultLine:
    hardware = load_hardware(RESULTS)
    # Warm a disjoint prompt, preserving the requested initial prefix-cache state.
    warm_prompt = track_a_prompt(128) if config.max_seq_len >= 138 else requests[0].prompt_token_ids
    warm_tokens = min(10, config.max_seq_len - len(warm_prompt))
    engine.generate([warm_prompt], SamplingParams(max_new_tokens=warm_tokens))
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
    if decoder is not None:
        decode_rate = _spec_decode_rate(result)
    elif stage_id == "A6p" and "domain" in variant:
        decode_elapsed_s = sum(sum(g.itl_ms) for g in generations) / 1000
        emitted = sum(max(0, len(g.token_ids) - 1) for g in generations)
        decode_rate = emitted / decode_elapsed_s if decode_elapsed_s else None
    else:
        decode_rate = _decode_rate(result)
    total_tokens = sum(len(g.token_ids) for g in generations)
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
    notes = gate.detail if gate is not None else "target-only speculative baseline"
    if ppl is not None:
        notes += "; quality uses shared packed weights; " + (
            "32 WikiText windows with matching BF16 subset reference"
            if quick
            else "full WikiText stream with stored Hugging Face reference"
        )
    notes += (
        f"; timed cache max_seq_len={config.max_seq_len}, max_batch_size={config.max_batch_size}"
    )
    if isinstance(cache, PagedKVCache):
        notes += f", pool blocks={cache.num_blocks}"
    first_forward = engine.model.compile_time_s
    if first_forward is not None:
        notes += f"; first_forward_ms={first_forward * 1000:.3f}"
    notes += (
        "; compiler time unavailable: first forward is not compiler-only "
        "and later shapes compile separately"
    )
    notes += (
        "; arrival policy: all at step zero" if not timeline else "; long prompt arrives at step 80"
    )
    e2e = _percentile([sum(g.itl_ms) for g in generations], 0.99)
    line = ResultLine(
        stage_id=stage_id,
        track=STAGES[stage_id].track,
        config_flags=asdict(config),
        cumulative=cumulative,
        run_id=new_run_id(),
        timestamp=datetime.now(UTC).isoformat(),
        gpu_name=hardware.gpu_name,
        driver_version=_driver_version(),
        torch_version=str(torch.__version__),
        triton_version=triton.__version__,
        sdpa_backend=hardware.sdpa_decode_kernel if config.attn_backend == "sdpa" else None,
        prompt_len=len(requests[0].prompt_token_ids) if STAGES[stage_id].track == "A" else None,
        gen_len=requests[0].max_new_tokens if STAGES[stage_id].track == "A" else None,
        batch_size=config.max_batch_size,
        num_requests=len(requests),
        ttft_ms=(
            result.step_gpu_ms[0]
            if config.kv_cache == "none"
            else sum(result.prefill_step_gpu_ms)
            if STAGES[stage_id].track == "A" and decoder is None and len(requests) == 1
            else _percentile([g.ttft_ms for g in generations], 0.5)
        ),
        e2e_p99_ms=e2e,
        tpot_p50_ms=_percentile(tpots, 0.5),
        tpot_p99_ms=_percentile(tpots, 0.99),
        itl_p99_ms=_percentile(gaps, 0.99),
        decode_tok_s=decode_rate,
        total_tok_s=total_tokens / elapsed,
        mbu_pct=(
            _model_bandwidth_pct(
                _weight_bytes_read(engine.model),
                result.decode_step_gpu_ms,
                hardware.copy_bandwidth_gbs,
            )
            if decoder is None
            else (
                100
                * (
                    _weight_bytes_read(engine.model) * result.target_forward_count
                    + _weight_bytes_read(engine.draft_model) * result.draft_forward_count
                )
                / (sum(result.step_gpu_ms) / 1000 * hardware.copy_bandwidth_gbs * 1e9)
                if sum(result.step_gpu_ms) > 0
                else None
            )
        ),
        peak_vram_mb=result.peak_memory_bytes / MIB,
        weights_mb=(
            engine.model.bytes_per_decode_token()
            + (engine.draft_model.bytes_per_decode_token() if decoder is not None else 0)
        )
        / MIB,
        kv_cache_mb=kv_cache_bytes / MIB,
        kv_live_mb=result.kv.live_tokens * kv_bytes / MIB,
        wasted_kv_pct=result.kv.wasted_pct,
        max_concurrent_requests=1 if decoder is not None else result.peak_concurrent_requests,
        cpu_sched_p50_ms=_percentile(result.scheduler_ms, 0.5),
        cpu_sched_p99_ms=_percentile(result.scheduler_ms, 0.99),
        compile_time_s=None,
        gpu_clock_mhz={"before": before.clock_mhz, "after": after.clock_mhz},
        gpu_power_w=(before.power_w + after.power_w) / 2,
        gpu_temp_c=max(before.temp_c, after.temp_c),
        wikitext_ppl=ppl,
        kl_to_oracle=kl,
        exact_match_pct=gate.exact_match_pct if gate is not None else None,
        prefix_cache_hit_pct=result.kv.cache_hit_pct,
        num_kv_blocks=result.kv.num_blocks,
        pool_free_vram_mb=engine.pool_free_vram_mb,
        variant=variant,
        itl_timeline_ms=_timeline(result) if timeline else None,
        passed_gate=gate.passed if gate is not None else False,
        notes=notes,
        spec_acceptance_rate=(
            result.num_accepted_tokens / result.num_draft_tokens
            if decoder is not None and result.num_draft_tokens
            else None
        ),
    )
    if publish:
        if gate is None:
            raise ValueError("a correctness gate is required to publish a result")
        write_result(line, RESULTS)
        print(f"{stage_id}: {'PASS' if gate.passed else 'FAIL'} {gate.detail}", flush=True)
    return line


def _stage_runs(
    stage_id: str, quick: bool, tokenizer: Any, overrides: dict[str, Any]
) -> list[tuple[list[WorkloadRequest], dict[str, Any], dict[str, Any]]]:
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
                                    "temperature": temperature,
                                },
                                {"spec_k": k, "quant": quant},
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
                    {},
                    {"int4_group_size": group, "int4_method": method},
                )
                for length in lengths
                for group in groups
                for method in methods
            ]
        if stage_id == "A7" and not quick:
            quants = (overrides["quant"],) if "quant" in overrides else ("bf16", "int4_triton")
            return [
                ([WorkloadRequest(track_a_prompt(length), 256)], {}, {"quant": quant})
                for length in lengths
                for quant in quants
            ]
        return [
            ([WorkloadRequest(track_a_prompt(length), 32 if quick else 256)], {}, {})
            for length in lengths
        ]
    mix = variable_mix(tokenizer, num_requests=64)
    if quick:
        eligible = [request for request in mix if len(request.prompt_token_ids) >= 128]
        if len(eligible) < 8:
            raise ValueError("quick variable workload needs eight prompts of at least 128 tokens")
        mix = [WorkloadRequest(request.prompt_token_ids[:128], 32) for request in eligible[:8]]
    runs: list[tuple[list[WorkloadRequest], dict[str, Any], dict[str, Any]]] = []
    batches = (8,) if quick or stage_id != "B8" else (4, 8, 16)
    concurrencies = (8,) if quick else (1, 4, 8, 16, 32, 64)
    for batch in batches:
        for concurrency in concurrencies:
            variant: dict[str, Any] = {"concurrency": concurrency}
            flags = (
                {"max_batch_size": batch} if stage_id == "B8" else {"max_batch_size": concurrency}
            )
            runs.append((mix, variant, flags))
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
                    {},
                )
            )
        runs.append((interruption(tokenizer), {"workload": "interruption"}, {}))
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
    failed_tracks: set[str] = set()
    with gpu_lock():
        oracle = load_oracle(RESULTS)
        snapshots: dict[str, Path] = {}
        baselines: dict[str, float] = {}
        for stage_id in STAGES if args.all else [args.stage]:
            stage = STAGES[stage_id]
            if stage.track in failed_tracks:
                continue
            base = _configure(stage_id, overrides)
            if base.model_id not in snapshots:
                snapshots[base.model_id] = resolve_model_dir(base.model_id)
            model_dir = snapshots[base.model_id]
            tokenizer = load_tokenizer(model_dir)
            eos_ids: frozenset[int] = frozenset()
            runs = _stage_runs(stage_id, args.quick, tokenizer, overrides)
            for matrix in run_matrix(stage_id):
                if stage.track in failed_tracks:
                    break
                for requests, variant, workload_flags in runs:
                    batch = (
                        1
                        if stage.track == "A"
                        else int(
                            workload_flags.get(
                                "max_batch_size",
                                9 if variant.get("workload") == "interruption" else 8,
                            )
                        )
                    )
                    config = _configure(
                        stage_id,
                        {**matrix.flags, **workload_flags, **overrides},
                        max_batch_size=batch,
                        max_seq_len=_workload_capacity(requests),
                    )
                    if "prefix_cached_tokens_requested" in variant:
                        variant["prefix_cached_tokens"] = (
                            int(variant["prefix_cached_tokens_requested"])
                            // config.block_size
                            * config.block_size
                        )
                    kind = _gate_kind(config)
                    gate_len = max(
                        config.max_seq_len,
                        max(map(len, oracle.prompts)) + 64,
                        2048 if kind == "lossy" else 0,
                    )
                    gate_config = replace(
                        config,
                        spec_decode=False,
                        max_batch_size=1,
                        max_seq_len=gate_len,
                        cuda_graph=False,
                    )
                    gate_blocks = (
                        math.ceil(gate_len / config.block_size)
                        if config.kv_cache == "paged"
                        else None
                    )
                    if kind == "lossy" and args.quick and config.model_id not in baselines:
                        baselines[config.model_id] = _baseline_ppl(
                            oracle, config.model_id, model_dir
                        )
                    quality = LLMEngine(
                        gate_config, eos_ids, model_dir=model_dir, num_blocks=gate_blocks
                    )
                    model = quality.model
                    ppl = kl = None
                    gate: GateReport | None = None
                    expected: list[list[int]] = []
                    if kind == "lossy":
                        baseline = baselines[config.model_id] if args.quick else oracle.wikitext_ppl
                        gate, ppl, kl = _lossy_gate(quality, oracle, baseline, args.quick)
                    elif kind == "lossless":
                        gate = _lossless_gate(quality, oracle)
                    else:
                        reference = quality.generate(
                            oracle.prompts, SamplingParams(max_new_tokens=64)
                        )
                        expected = [
                            generation.token_ids
                            for generation in sorted(
                                reference.generations, key=lambda g: g.request_id
                            )
                        ]
                    if gate is not None and not gate.passed:
                        _record_failure(stage_id, config, variant, matrix.cumulative, gate, ppl, kl)
                        failed_tracks.add(stage.track)
                        del quality, model
                        torch.cuda.empty_cache()
                        break
                    check_request = requests[0]
                    check_params = SamplingParams(
                        max_new_tokens=min(8, check_request.max_new_tokens)
                    )
                    quality_check = quality.generate(
                        [check_request.prompt_token_ids], check_params, return_logits=True
                    )
                    del quality
                    torch.cuda.empty_cache()
                    blocks = (
                        math.ceil(config.max_seq_len / config.block_size) * config.max_batch_size
                        if config.kv_cache == "paged"
                        else None
                    )
                    baseline_lines: list[ResultLine] = []
                    draft_model = None
                    if kind == "speculative":
                        if config.draft_model_id not in snapshots:
                            snapshots[config.draft_model_id] = resolve_model_dir(
                                config.draft_model_id
                            )
                        target = LLMEngine(
                            replace(config, spec_decode=False),
                            eos_ids,
                            model=model,
                            num_blocks=blocks,
                        )
                        for _ in range(args.repeat):
                            baseline_lines.append(
                                _record(
                                    "A6p",
                                    replace(config, spec_decode=False),
                                    target,
                                    requests,
                                    variant,
                                    None,
                                    None,
                                    None,
                                    cumulative=matrix.cumulative,
                                    quick=args.quick,
                                    publish=False,
                                )
                            )
                        del target
                        torch.cuda.empty_cache()
                        gate_decoder = SpeculativeDecoder(
                            replace(config, max_seq_len=gate_len, cuda_graph=False),
                            eos_ids,
                            model=model,
                            num_blocks=gate_blocks,
                            draft_model_dir=snapshots[config.draft_model_id],
                        )
                        gate = _spec_gate(gate_decoder, oracle, expected)
                        draft_model = gate_decoder.draft_model
                        del gate_decoder
                        torch.cuda.empty_cache()
                    assert gate is not None
                    if not gate.passed:
                        _record_failure(stage_id, config, variant, matrix.cumulative, gate, ppl, kl)
                        failed_tracks.add(stage.track)
                        del model, draft_model
                        torch.cuda.empty_cache()
                        break
                    if kind == "speculative":
                        decoder = SpeculativeDecoder(
                            config, eos_ids, model=model, num_blocks=blocks, draft_model=draft_model
                        )
                        timed_check = decoder.generate(
                            [check_request.prompt_token_ids], check_params, record_logits=True
                        )
                        gate = _compare_generated(quality_check, timed_check, gate)
                        del decoder
                        torch.cuda.empty_cache()
                        if not gate.passed:
                            _record_failure(
                                stage_id, config, variant, matrix.cumulative, gate, ppl, kl
                            )
                            failed_tracks.add(stage.track)
                            del model, draft_model
                            torch.cuda.empty_cache()
                            break
                        for baseline_line in baseline_lines:
                            baseline_line.passed_gate = gate.passed
                            baseline_line.exact_match_pct = gate.exact_match_pct
                            baseline_line.notes += "; " + gate.detail
                            write_result(baseline_line, RESULTS)
                        decoder = SpeculativeDecoder(
                            config, eos_ids, model=model, num_blocks=blocks, draft_model=draft_model
                        )
                        engine = decoder
                    else:
                        decoder = None
                        engine = LLMEngine(config, eos_ids, model=model, num_blocks=blocks)
                        assert quality_check is not None
                        timed_check = engine.generate(
                            [check_request.prompt_token_ids], check_params, return_logits=True
                        )
                        gate = _compare_generated(quality_check, timed_check, gate)
                        if not gate.passed:
                            _record_failure(
                                stage_id, config, variant, matrix.cumulative, gate, ppl, kl
                            )
                            failed_tracks.add(stage.track)
                            del engine, model
                            torch.cuda.empty_cache()
                            break
                    for _ in range(args.repeat):
                        _record(
                            stage_id,
                            config,
                            engine,
                            requests,
                            variant,
                            gate,
                            ppl,
                            kl,
                            prefix_requested=int(variant.get("prefix_cached_tokens_requested", 0)),
                            timeline=variant.get("workload") == "interruption",
                            decoder=decoder,
                            cumulative=matrix.cumulative,
                            quick=args.quick,
                        )
                    del engine, decoder, model, draft_model
                    torch.cuda.empty_cache()
    return int(bool(failed_tracks))


if __name__ == "__main__":
    raise SystemExit(main())
