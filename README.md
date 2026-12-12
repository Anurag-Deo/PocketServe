# nano-infer

A small LLM inference engine for **Qwen3-1.7B**, written in Python, PyTorch and Triton, built to answer one question with measurements: **where does the time go when you serve an LLM on one consumer GPU?**

Every optimisation is a flag on one `EngineConfig`. One CLI runs each stage, checks its output against a golden reference, and appends one JSON line of measurements. Every table and figure in the blog post is generated from those lines, so nothing in the write-up is a number someone typed in by hand.

## BF16 serving benchmark

PocketServe reached **80.4% of unchanged vLLM 0.35.0 throughput at a concurrency cap of 64**, and at least 80% at all six tested caps. This is one 64-request variable-length workload on **Modal RTX PRO 6000 Blackwell** instances, using the same Qwen3-1.7B checkpoint and BF16 weights and KV cache on both engines. At cap 64, PocketServe served 3,556 output tok/s versus 4,421 for vLLM; P99 end-to-end latency was 3.05 s versus 2.46 s.

[Comparison table](results/modal/bf16-inductor-fused-parity/parity.md) · [Raw PocketServe rows](results/modal/bf16-inductor-fused-parity/track_b.jsonl) · [Unchanged vLLM reference](results/modal/rtx-pro-6000-full/reference/)

Inductor provided most of the measured gain ([without custom fusions](results/modal/bf16-inductor-parity/parity.md)); enabling the existing RMSNorm, QK-Norm+RoPE, and SwiGLU fusions brought the cap-64 case from 79.4% to 80.4%. PocketServe uses paged Triton attention; vLLM uses FlashAttention 2. These are single-run throughput comparisons, not exact kernel or latency parity; the latency clocks have different boundaries (see [Results](#results)). Earlier RTX 5070 Laptop experiments are partial and separate from this comparison.

## BF16 peak throughput

On a separate 512-request burst, PocketServe reached **9,090 output tok/s** at cap 384, versus **11,302 tok/s** for vLLM at the same cap. vLLM reached **11,845 tok/s** at cap 512. These are medians of three trials on RTX PRO 6000 Blackwell, with BF16 weights and BF16 KV on both engines. See the [full sweep and raw evidence](results/modal/bf16-peak/peak.md) and [profiling and reproduction notes](state.md).

## What it implements

| Area | Stages |
|---|---|
| No cache, static pre-allocated cache, dynamic-concatenation comparison | A0, A1 |
| Eager attention, PyTorch SDPA, custom paged Triton attention | A2, B9 |
| `torch.compile` (Inductor) and manual CUDA Graphs with batch-size buckets | A3, A4, B10 |
| Fused Triton kernels: residual add + RMSNorm, per-head QK-Norm + RoPE, SwiGLU | A5A–A5C, A5 |
| INT4 weights: naive dequantise-then-matmul, and a Triton kernel that unpacks in registers; round-to-nearest and activation-aware (AWQ-style) scaling, group sizes 64 and 128 | A6n, A6 |
| FP8 weights with per-row scales and per-token activation scales | A6c |
| 8-bit KV cache (FP8 and per-token INT8) | A7, BMAX |
| PagedAttention with a block manager, prefix caching with reference counts and LRU eviction | B9, B11a |
| Static padded batching and iteration-level continuous batching with recompute preemption | B8, B10 |
| Chunked prefill sharing one forward pass with active decodes | B11b |
| Speculative decoding (Qwen3-0.6B drafting for Qwen3-1.7B) with exact greedy acceptance and rejection sampling | A12 |
| Official **vLLM 0.35.0** on the same prompts as the external reference | Ref |

## Layout

```
src/nano_infer/
  config.py, configs/       EngineConfig and the stage tables (packaged as resources)
  hub.py                    model download, tokenizer, end-of-sequence tokens
  weights.py                safetensors loading with optional projection fusion
  model/                    Qwen3Model, attention plans, static and paged KV caches
  kernels/                  Triton kernels, each with a PyTorch reference in its tests
  quant/                    INT4 packing, activation-aware calibration, FP8 linear
  serving/                  engine, schedulers, block manager, CUDA graphs, speculation
  eval/                     golden oracle, token gate, perplexity and KL gates
  runtime.py                GPU lock, NVML telemetry, timing, result records
benchmarks/                 stage runner, workloads, roofline probe, profiler, vLLM reference
viz/                        table and figure generation from the result lines
tests/                      mirrors the source tree
results/                    committed measurements, oracle, tables and figures
docs/superpowers/           the design and the implementation plan
```

`EngineConfig` selects the optimizations; `serving/engine.py` composes them. The implementation stays with the part it changes:

| Optimization | Module | Selection |
|---|---|---|
| Continuous batching and chunked prefill | `serving/scheduler.py`, `serving/engine.py` | `scheduler`, `chunked_prefill`, `max_num_batched_tokens` |
| Paged KV and prefix reuse | `model/paged_cache.py`, `serving/block_manager.py` | `kv_cache`, `block_size`, `prefix_cache` |
| Triton attention or native Flash prefill | `kernels/paged_*`, `model/paged_flash_prefill.py` | `attn_backend`; `paged_flash` keeps Triton decode and requires BF16 KV and 256-token page multiples |
| Inductor, CUDA graphs and Triton fusions | `model/qwen3.py`, `serving/cuda_graph.py`, `kernels/` | `compile`, `cuda_graph`, `triton_fusions` |

## Reproduce

Requires Linux (developed in WSL2 Ubuntu 24.04), Python 3.13, and a CUDA GPU.

```bash
uv sync --all-groups          # engine, tests, and the Hugging Face oracle builder
./check.sh                    # ruff format, ruff check, pyright, pytest
```

The golden oracle (`results/oracle/oracle.pt`) is versioned. Checkpoint tests download the Qwen3 weights on first use. To rebuild the oracle:

```bash
uv run --group oracle python -m nano_infer.eval.correctness --build-oracle
```

Measure everything:

```bash
uv run python benchmarks/run_ablation.py --all --refresh-hardware && \
  uv run python viz/generate_blog_assets.py
```

`--refresh-hardware` measures bandwidth and compute before the matrix and records the active GPU. The runner appends to `results/track_a.jsonl` and `results/track_b.jsonl`; move existing logs aside for a fresh experiment. Run GPU tests and benchmarks separately. A failed correctness gate stops that track; an unsupported kernel or capacity limit is recorded separately.

Reproduce the BF16 production configuration on an RTX PRO 6000. The command also runs the other `BMAX` ablations; compare the cumulative variable-workload rows to vLLM:

```bash
uv run python -m benchmarks.run_ablation --stage BMAX --refresh-hardware \
  --set quant=bf16 kv_dtype=bf16 compile=inductor cuda_graph=true \
  kv_cache=paged attn_backend=triton scheduler=continuous prefix_cache=true \
  chunked_prefill=true block_size=16 max_num_batched_tokens=16384 kv_pool_fraction=0.8 \
  'triton_fusions=[rmsnorm,qknorm_rope,swiglu]'
```

One stage, one variant:

```bash
uv run python benchmarks/run_ablation.py --stage A6 --set int4_group_size=64 --set int4_method=awq
uv run python benchmarks/run_ablation.py --stage A12 --set spec_k=4
uv run python benchmarks/run_ablation.py --stage B10 --quick   # short prompts, for a smoke check
```

Official vLLM on the same prompts (installed separately in `envs/vllm`). The reference uses BF16 weights; a comparison against an INT4 PocketServe stage is a comparison of configurations, not an equal-precision kernel comparison.

```bash
uv run python benchmarks/compare_external.py --export a6
envs/vllm/bin/python benchmarks/external_vllm.py \
  --input workloads/a6.json --output results/vllm-a6.json --concurrency 1 \
  --per-sequence --streaming
uv run python benchmarks/compare_external.py --input results/vllm-a6.json --track A --stage A6
```

Profile one decode step (Chrome trace plus a per-kernel table):

```bash
uv run python benchmarks/profile_step.py --stage A1 --out results/traces/A1.json
uv run python benchmarks/profile_step.py --stage A4 --out results/traces/A4.json
```

## Results

Generated from the recorded runs:

- [Track A](results/tables/track_a.md) — single-stream measurements by stage
- [Track B](results/tables/track_b.md) — serving throughput and latency by configuration
- [What failed](results/tables/what_failed.md) — measured regressions and gate failures
- [Figures](results/figures/) — SVG and PNG; the generator skips figures whose source measurements are missing
- [Hardware probe](results/hardware.json) — measured bandwidth, compute, and derived rooflines
- [Track A data](results/track_a.jsonl), [Track B data](results/track_b.jsonl) — raw measurements and configurations
- [vLLM reference data](results/reference/) — per-request BF16 timings, including observed concurrency

A2 measures PyTorch SDPA, not FlashAttention: PyTorch reported that `FLASH_ATTENTION` was unavailable for the per-row mask in these runs. Treat `peak_vram_mb` as PyTorch peak CUDA allocator bytes converted to MiB, not physical VRAM residency. A4 exceeded the laptop's 8 GB physical capacity on that metric and slowed down; it is not evidence that the graph configuration fits in 8 GB.

The reference sweep submits the same 64 variable-length requests at caps of 1, 4, 8, 16, 32, and 64. Plot observed active requests, not the configured cap: a cap of 64 does not imply 64 simultaneous requests fit in the KV pool. Latency includes queueing. vLLM serving runs start their latency clock before submission; PocketServe starts it after enqueue. vLLM may start processing requests while submission is still in progress, so the boundary difference cannot safely be removed by subtracting submission time. The archived vLLM A12 domain latencies are serial service latencies, not comparable to PocketServe's burst latency.

## Correctness gates

A stage is not measured until its output is checked:

- **Lossless stages** (KV caching, SDPA, compile, graphs, fusions, serving, speculation) generate 64 greedy tokens on eight fixed prompts and compare them with Hugging Face `transformers`. Divergence is allowed only where the reference's top-two logit margin is smaller than the measured logit noise on the matching prefix; such cases are recorded as near ties with both numbers. BF16 arithmetic reorders enough between two correct implementations that exact ties do occur, and the gate reports them rather than hiding them.
- A BF16 near-tie pass is not 100% oracle token equivalence. The timed workload's token agreement and the eight-prompt Hugging Face oracle agreement are reported separately.
- **Lossy stages** (INT4, FP8, 8-bit KV) report WikiText-2 perplexity, mean KL divergence over the oracle prompts, and token agreement. The full run uses the stored Hugging Face perplexity on the full test stream; quick checks use a BF16 engine on the same subset. The gate requires perplexity below twice the reference and mean KL below 1.0.
- Each PocketServe run records its configuration, GPU clocks, power, temperature and whether the clock dropped by more than 10% while it ran.

## Reading the timing columns

- **Decode tokens/s** counts output from timed decode steps only. **Output tokens/s** divides generated tokens by workload wall time, including prefill. **Total tokens/s** counts both input and output tokens over that same wall time.
- **TTFT** is arrival to first token. **ITL** is the gap between successive tokens. **End-to-end latency** is arrival to completion, not first to last token.
- Compare vLLM and PocketServe using the same workload and the same timing column. A throughput-only reference does not imply a TTFT or ITL measurement.
