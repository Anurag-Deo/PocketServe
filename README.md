# nano-infer

A small LLM inference engine for **Qwen3-1.7B**, written in Python, PyTorch and Triton, built to answer one question with measurements: **where does the time go when you serve an LLM on one consumer GPU?**

Every optimisation is a flag on one `EngineConfig`. One CLI runs each stage, checks its output against a golden reference, and appends one JSON line of measurements. Every table and figure in the blog post is generated from those lines, so nothing in the write-up is a number someone typed in by hand.

Measured on an **NVIDIA RTX 5070 Laptop GPU** (Blackwell, compute capability 12.0, 8 GB GDDR7) in WSL2.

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

## Reproduce

Requires Linux (developed in WSL2 Ubuntu 24.04), Python 3.13, and a CUDA GPU.

```bash
uv sync --all-groups          # engine, tests, and the Hugging Face oracle builder
./check.sh                    # ruff format, ruff check, pyright, pytest
```

The golden oracle (`results/oracle/oracle.pt`) and all committed results are in the repository, so the checks do not download anything except on the first model run. To rebuild the oracle:

```bash
uv run --group oracle python -m nano_infer.eval.correctness --build-oracle
```

Measure everything:

```bash
uv run python benchmarks/hardware_roofline.py          # your GPU's real bandwidth and compute
uv run python benchmarks/run_ablation.py --all          # every stage and variant
uv run python viz/generate_blog_assets.py               # tables and figures from the results
```

One stage, one variant:

```bash
uv run python benchmarks/run_ablation.py --stage A6 --set int4_group_size=64 --set int4_method=awq
uv run python benchmarks/run_ablation.py --stage A12 --set spec_k=4
uv run python benchmarks/run_ablation.py --stage B10 --quick   # short prompts, for a smoke check
```

Official vLLM on the same prompts (installed separately in `envs/vllm`):

```bash
uv run python benchmarks/compare_external.py --export a6
envs/vllm/bin/python benchmarks/external_vllm.py --input workloads/a6.json --output results/vllm-a6.json
uv run python benchmarks/compare_external.py --input results/vllm-a6.json --track A --stage A6
```

Profile one decode step (Chrome trace plus a per-kernel table):

```bash
uv run python benchmarks/profile_step.py --stage A1 --out results/traces/A1.json
uv run python benchmarks/profile_step.py --stage A4 --out results/traces/A4.json
```

## Results

Generated, never hand-edited:

- `results/tables/track_a.md` — the single-stream ladder, stage by stage
- `results/tables/track_b.md` — serving throughput and latency by configuration
- `results/tables/what_failed.md` — the stages that lost, including the negative ablations
- `results/figures/` — the charts for the blog post, as SVG and PNG
- `results/hardware.json` — this GPU's measured bandwidth, compute and derived rooflines
- `results/track_a.jsonl`, `results/track_b.jsonl` — every run, with its full configuration and gate result

## Correctness gates

A stage is not measured until its output is checked:

- **Lossless stages** (KV caching, SDPA, compile, graphs, fusions, serving, speculation) generate 64 greedy tokens on eight fixed prompts and compare them with Hugging Face `transformers`. Divergence is allowed only where the reference's top-two logit margin is smaller than the measured logit noise on the matching prefix; such cases are recorded as near ties with both numbers. BF16 arithmetic reorders enough between two correct implementations that exact ties do occur, and the gate reports them rather than hiding them.
- **Lossy stages** (INT4, FP8, 8-bit KV) report WikiText-2 perplexity against a BF16 engine measured on the same windows, mean KL divergence over the oracle prompts, and token agreement. The gate catches a broken kernel (perplexity above twice the reference, or mean KL above 1.0); the quality numbers themselves are reported without a bound.
- Every run records its configuration, GPU clocks, power, temperature and whether the clock dropped by more than 10% while it ran.
