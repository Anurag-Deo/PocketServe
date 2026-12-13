# PocketServe: design

Status: approved by the owner on 2026-12-12, with the additions in section 12
Date: 2026-12-12
Owner's brief: the attached PocketServe ablation plan (Python + PyTorch + Triton LLM engine for `Qwen/Qwen3-1.7B` on an RTX 5070 Laptop GPU, written up as a Hugging Face blog post).

## 1. Intent

Build one small inference engine in Python + PyTorch + Triton where every vLLM-style feature is a flag on a single `EngineConfig`, then measure each flag's effect on the owner's own laptop GPU. The output is two things: a reproducible repository (one command re-runs every measurement) and the measurement results (`results/*.jsonl`) that generate the tables and charts for a blog post.

The story the engine must be able to tell:

- Track A, single stream (`batch_size = 1`): decode speed is limited by memory bandwidth and kernel launch overhead. Stages A1 to A7 and A12 attack that.
- Track B, many requests at once (8 to 64): throughput is limited by the 8 GB of VRAM and by batching efficiency. Stages B8 to B11b attack that.
- A final honest comparison against official vLLM.

The owner's reason: a top-tier engineering post whose numbers are real, reproducible, and include the cases where an optimisation lost.

## 2. Goals, non-goals, anti-goals

Goals

- Every stage in the matrix in section 9 runs from one CLI, `python benchmarks/run_ablation.py --stage <ID>`, and appends one JSON line per run (schema in section 8).
- Every stage passes its correctness gate before the next stage in its track starts.
- Total engine size about 2,000 to 3,000 lines of readable Python and Triton, no C++ build step.
- Lossless stages produce the same greedy tokens as Hugging Face transformers.
- Lossy stages report their quality cost (WikiText-2 perplexity, top-1 agreement, KL divergence).
- Every ablation in the owner's brief is in scope, including FP8 (A6c) and chunked prefill (B11b); none is optional.
- The repository is a portfolio piece: a reader can read the code without the blog, and the README and the blog post are written from the generated tables and figures only.

Non-goals

- No HTTP server, no OpenAI-compatible API. The engine is a library plus a benchmark CLI.
- No multi-GPU, tensor parallelism, beam search, sliding-window attention, or models other than Qwen3 (1.7B target, 0.6B draft).
- No support for hardware other than the owner's GPU. Numbers on other hardware are welcome but are not a target.
- No training, no fine-tuning. AWQ-style scaling is computed from calibration activations only.

Anti-goals (a failure even if the code runs)

- A number that cannot be reproduced by re-running the command that produced it.
- A correctness gate that is relaxed to make a stage pass.
- A regression presented as a win, or a negative result omitted.
- Two environments whose numbers are compared as if they were measured on the same system.

## 3. Constraints (measured on 2026-12-12)

| Item | Value | Consequence |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0 (`sm_120`), driver 621.40 | Triton kernels target `sm_120` |
| VRAM | 8151 MiB total, 956 MiB already used by the Windows desktop | 7195 MiB (about 7.0 GiB) usable. Every VRAM budget uses the free figure, not the total |
| Host | 24 logical CPUs, about 15 GiB RAM visible to WSL | Model loading on CPU fits; no streaming loader needed |
| Runtime | WSL2 Ubuntu 24.04.3, Python 3.12 via `uv`, gcc 13.3 | Official Triton (bundled with the CUDA PyTorch wheel) and official vLLM both install here |
| Filesystem | `/mnt/c` is about 100 times slower than the Linux filesystem for imports (233 to 617 ms vs 2 to 6 ms for 60 modules) and about 10 times slower for large files (3.0 to 3.4 s vs 0.65 to 0.72 s per GB written) | Repository, virtual environment, model weights and all caches live in the Linux filesystem, `~/PocketServe` |
| Network | Hugging Face Hub reachable (HTTP 200) | Models download directly |
| Models | `Qwen/Qwen3-1.7B`: 28 layers, hidden 2048, intermediate 6144, 16 query heads, 8 KV heads, head dimension 128, vocabulary 151,936, query and key norms before rotary embedding, tied output embedding. `Qwen/Qwen3-0.6B`: 28 layers, hidden 1024, intermediate 3072, 16 query heads, 8 KV heads, head dimension 128 | KV cache is 112 KiB per token in BF16 (2 x 28 x 8 x 128 x 2 bytes) and 56 KiB per token in 8-bit. The draft model's `head_dim` (128) is not `hidden_size // num_heads` (64) |
| Disk | 926 GB free in WSL | No constraint |

## 4. Approaches considered

The owner chose the runtime environment; the build order is the designer's call.

### Runtime environment (owner's choice: WSL2)

- **WSL2 Ubuntu 24.04 (chosen).** Official Triton and official vLLM install in one environment, so "our engine vs vLLM" is measured on the same system. Costs: the repository is not on `C:`, and it is edited from Windows through `\\wsl.localhost\Ubuntu\home\anurag\PocketServe`.
- **Native Windows.** PyTorch's Windows wheels ship no Triton, so it would need community Triton builds, and official vLLM does not run on Windows, so the reference run would still need WSL. Rejected: two environments make the comparison invalid.
- **Rented GPU only.** Rejected as the default: the 8 GB limit is the anchor of the Track B story. The owner may rent a GPU later if a phase is too slow on the laptop; any rented run is labelled with its GPU name in every result line and is never mixed into the laptop tables.

### Build order (designer's call: prerequisites first, then parallel stages behind a GPU lock)

- **Strictly sequential, as in the owner's day-by-day schedule.** Simple, but one GPU-bound phase at a time wastes most of the wall-clock time.
- **Everything in parallel (chosen, with two rules).** Code is written by parallel subagents; GPU use is serialised. Rule 1: every command that uses the GPU takes an exclusive lock (section 8.4), so concurrent subagents queue instead of corrupting each other's timings. Rule 2: subagents only build stages whose prerequisites have passed their gate; shared files have one owner, the integrator. Wave plan in section 10.
- **Parallel with rented GPUs, one per subagent.** Faster for the benchmark wall-clock, but numbers from different GPUs are not comparable and each would need its own environment setup. Not the default.

## 5. Repository layout

```
~/PocketServe
├── pyproject.toml                  # uv project: torch (CUDA), triton, safetensors, tokenizers, pynvml, matplotlib; dev: pytest, ruff
├── .gitattributes, .gitignore      # results/*.jsonl are committed; data/, caches and weights are not
├── src/pocketserve/
│   ├── config.py                   # ModelConfig, EngineConfig
│   ├── configs/                    # The stage tables, shipped inside the package
│   │   ├── ablations_track_a.yaml  # Stages A0 to A7, A12
│   │   └── ablations_track_b.yaml  # Stages B8 to B11b
│   ├── weights.py                  # safetensors loader, fused projections
│   ├── runtime.py                  # GPU lock, NVML telemetry, CUDA event timing, result writer
│   ├── model/
│   │   ├── layers.py               # RMSNorm, query/key norm + rotary, SwiGLU, linear, attention backends
│   │   └── qwen3.py                # Qwen3Model
│   ├── kernels/                    # Triton kernels, one file each
│   ├── quant/                      # INT4 packer, FP8 wrappers
│   ├── serving/                    # request, block_manager, scheduler, cuda_graph, speculative, engine
│   └── eval/                       # correctness.py, quality.py
├── benchmarks/
│   ├── hardware_roofline.py
│   ├── workloads.py
│   ├── run_ablation.py
│   ├── profile_step.py
│   ├── compare_external.py
│   └── prompts/                    # the 8 fixed oracle prompts and the 3 speculative-decoding domain prompt sets
├── viz/generate_blog_assets.py
├── tests/                          # one test file per module, mirrors src/pocketserve
├── envs/vllm/                      # separate uv environment for official vLLM (not committed)
├── data/                           # ShareGPT and WikiText-2 downloads (not committed)
├── results/
│   ├── hardware.json
│   ├── oracle/                     # golden logits, tokens, perplexity from Hugging Face transformers
│   ├── track_a.jsonl
│   ├── track_b.jsonl
│   ├── tables/
│   └── figures/
└── docs/superpowers/               # this design and the plan
```

## 6. Engine configuration

`EngineConfig` is a frozen dataclass. Each stage is one set of values; the YAML files in `configs/` list them and nothing else is forked per stage.

| Flag | Values | Used by stage |
|---|---|---|
| `kv_cache` | `none`, `static`, `paged` | A0, A1 to A7 and A12 (static or paged), B8 (static), B9 onward (paged) |
| `attn_backend` | `eager`, `sdpa`, `triton` | A0, A2, A5 |
| `compile` | `none`, `inductor` | A3 |
| `cuda_graph` | off, on (decode only) | A4, B10 |
| `triton_fusions` | set of any of `rmsnorm`, `qknorm_rope`, `swiglu` | A5 |
| `quant` | `bf16`, `int4_naive`, `int4_triton`, `fp8` | A6n, A6, A6c |
| `int4_group_size` | 64, 128 | A6 |
| `int4_method` | `rtn`, `awq` | A6 |
| `kv_dtype` | `bf16`, `fp8`, `int8` | A7, B9 onward |
| `block_size` | 16 | B9 onward |
| `scheduler` | `single`, `static`, `continuous` | B8, B10 |
| `prefix_cache` | off, on | B11a |
| `chunked_prefill` | off, on | B11b |
| `max_num_batched_tokens` | 512 when chunked prefill is on | B11b |
| `spec_decode` | off, on | A12 |
| `draft_model`, `spec_k` | `Qwen/Qwen3-0.6B`, 2 to 8 | A12 |

Two rules keep the stages honest:

1. A cumulative stage is measured with every earlier stage's flag still on, and also on its own, so a reader can tell a flag's own contribution from its contribution on top of the rest. The config files record both.
2. A stage whose flag combination is invalid (for example `kv_cache = none` with `scheduler = continuous`) is rejected at start-up with a clear message, never silently downgraded.

Stage configurations (designer's call). Each stage has one cumulative configuration, built from the previous stage in its ladder by adding or replacing flags, and one isolated configuration with only its own flag on top of the ladder's base. Quantisation modes replace each other; they never stack.

| Ladder | Base | Cumulative configuration of each stage |
|---|---|---|
| Track A | A2 (static KV cache + SDPA, BF16) | A3: base + compile. A4: A3 + CUDA Graphs. A5: A4 + all three Triton kernels. A6n: A5 with BF16 linears replaced by naive INT4. A6: A5 with BF16 linears replaced by Triton INT4. A6c: A5 with BF16 linears replaced by FP8. A7: A5 with 8-bit KV, and also A6 with 8-bit KV. A6p: A6 with the paged KV cache and Triton paged attention instead of the static cache. A12: A6p + speculative decoding (BF16 and INT4 target). Speculative decoding requires the paged cache, so the speedup of A12 is measured against A6p, its own baseline |
| Track B | B8 (static KV cache + static batching, BF16) | B9: paged KV cache replaces static. B10: B9 + continuous batching + bucketed CUDA Graphs. B11a: B10 + prefix cache. B11b: B11a + chunked prefill. B-max: B11b with Triton INT4 linears and 8-bit KV |

- The "largest batch in 8 GB" comparison is B8 against B-max.
- The comparison against official vLLM uses A6, A12 and B-max.
- The isolated measurement of a kernel-level stage (A3, A4, A5A to A5C, A6n, A6) is taken on both the eager base A2 and the compiled base, as the owner's brief requires.

## 7. Components

### 7.1 Model (`model/qwen3.py`, `model/layers.py`, `weights.py`)

- Weights load straight from safetensors files with no `transformers` model code. Tokenisation uses the `tokenizers` library on the model's `tokenizer.json`.
- Model shape comes from the model's `config.json`, never from assumptions. In particular `head_dim`, `tie_word_embeddings`, and whether query and key norms exist are read from the file, because they differ between the 1.7B and 0.6B models.
- At load time, `q_proj`, `k_proj`, `v_proj` are concatenated into one `qkv_proj` matrix and `gate_proj`, `up_proj` into one `gate_up_proj` matrix. Unfused loading stays available as a flag so the micro-ablation (fused vs unfused) can be measured.
- The model exposes one entry point used by every stage:
  `forward(input_ids, positions, plan, kv_cache) -> logits`
  where `input_ids` and `positions` are flat tensors of shape `[T]` (the tokens of all sequences in the step, packed; a pure decode step of `B` sequences has `T = B`), `plan` tells the attention layer which backend and which sequence layout to use and which positions' logits to return.
- Linear layers have three interchangeable implementations behind one interface: BF16 `torch.matmul`, naive INT4 (unpack into a BF16 tensor, then `torch.matmul`), and Triton INT4 (unpack inside the kernel).
- Attention backends behind one interface: `eager`, `sdpa` (`torch.nn.functional.scaled_dot_product_attention`), and Triton paged decode.

### 7.2 KV caches

- `none` (A0): no cache; the whole sequence is recomputed for every generated token.
- `static` (A1): pre-allocated `[layers, 2, max_batch, kv_heads, max_seq_len, head_dim]`, written in place at the sequence position, never by concatenation. A dynamic concatenate variant exists only as the comparison measurement for A1.
- `paged` (B9 onward): one flat pool `[layers, 2, num_blocks, block_size, kv_heads, head_dim]`. Sequences own lists of block numbers ("block tables"); nothing is ever copied between blocks.
- Pool size (designer's call). The free VRAM is read with `torch.cuda.mem_get_info()` after all weights are on the GPU and after one warm-up forward pass of the largest batched step the configuration allows, so that the CUDA context, library workspaces and activation buffers are already allocated. The pool takes 85% of that reading and the remainder stays as headroom. The reading and the pool size in blocks are written into every paged result line.
- `kv_dtype` `fp8` or `int8` changes the pool's element type. `fp8`: K and V are stored as `float8_e4m3fn`, scaled on store and scaled back when read. `int8`: symmetric per token and per head, with one FP16 scale per token and head computed when the token is stored, so nothing already stored is ever revised.

### 7.3 Triton kernels (`kernels/`)

Every kernel has a plain PyTorch reference implementation in the same file and a test that compares the two on random tensors, including the edge sizes.

| File | Operation | Notes |
|---|---|---|
| `rmsnorm_triton.py` | residual add + RMSNorm in one pass | In place on the residual |
| `qknorm_rope_triton.py` | per-head query norm, per-head key norm, then rotary embedding | Qwen3-specific; one pass over query and key |
| `swiglu_triton.py` | `silu(gate) * up` | Input `[T, 2 * intermediate]` |
| `kv_cache_triton.py` | store K and V into paged slots; quantise and dequantise 8-bit K and V | Writes by slot number, no Python indexing |
| `paged_attn_triton.py` | decode attention split over the key/value length, then a reduction | Reads through block tables |
| `paged_prefill_attn_triton.py` | attention for prefill chunks that read earlier context from the pool | Needed for chunked prefill |
| `w4a16_gemv_triton.py` | INT4 matrix times BF16 activations, unpacking in registers, split over the reduction | Must handle 1 row (decode) and small row counts (prefill chunks, verification, batched decode) |

If `torch.compile` matches or beats one of these kernels, the result is reported as it is.

### 7.4 Quantisation (`quant/`)

- **Packing format (`pack_int4.py`).** A weight matrix `[N, K]` is stored as 32-bit words `[N, K / 8]`, each word holding eight 4-bit values for eight neighbouring K positions. Scales and zero-points are `[N, K / group]` in FP16, one pair per group of 64 or 128 K positions. A value is reconstructed as `(nibble - zero_point) * scale`.
- **Methods.** Round-to-nearest, and an activation-aware method (AWQ-style per-channel scaling computed from calibration activations). Both produce the same packed format.
- **Excluded from INT4.** Token embedding and output embedding stay in BF16 for the main result. Quantising the output embedding is a separate sub-ablation.
- **Naive INT4 (A6n).** Same packed weights, unpacked into a BF16 tensor in device memory every call, then `torch.matmul`. It exists to be measured as a regression.
- **FP8 (A6c).** Whether `torch._scaled_mm` works on this GPU is not assumed. Phase 0 probes it and records the answer in `results/hardware.json`. If it works, FP8 is measured for prefill and decode. If it does not, that is written up as a finding and a Triton FP8 kernel is considered only if time allows.
- **8-bit KV (A7).** `float8_e4m3fn` directly, or symmetric per-head `int8` with FP16 scales.

### 7.5 Serving (`serving/`)

- **`request.py`.** A request moves through `waiting`, `running`, `finished` (or `aborted`). It carries its token IDs, sampling parameters (greedy, temperature, top-p, top-k, maximum length) and its timing marks.
- **`block_manager.py`.** `allocate`, `free`, `append_slot`, `block_table`. Also the prefix cache: the hash of a block is computed from the hash of its parent block and the block's token IDs; freed blocks stay hashed until their slots are needed (reference count zero and oldest in the eviction order). Wasted KV memory is reported as the share of allocated block slots that hold no live token.
- **`scheduler.py`.**
  - `single`: one sequence, Track A.
  - `static` (B8): requests are grouped into fixed padded batches of 4, 8 or 16. The batch's memory is released only when its longest request finishes.
  - `continuous` (B10): iteration-level scheduling. After every decode step, finished requests release their blocks and waiting requests are admitted while free blocks allow. If no block is free, the most recently admitted running request is stopped, its blocks are released, and it returns to `waiting` to be prefilled again later.
  - Chunked prefill (B11b): no more than `max_num_batched_tokens` tokens enter one forward pass. A long prompt is cut into chunks that share that forward pass with the decode tokens of running requests.
- **`cuda_graph.py`.** One captured decode graph per batch size in {1, 2, 4, 8, 16, 32}, with fixed input, position and output buffers. A decode batch runs on the smallest captured size that fits it, with padding. Forward passes that contain prefill tokens are not run from a captured graph.
- **`speculative.py`.** The draft model produces up to `K` tokens. The target model checks all `K + 1` positions in one forward pass. Accepted tokens are kept exactly: greedy decoding accepts a draft token when it equals the target's most likely token; sampling accepts with probability `min(1, p_target / p_draft)` and samples the next token from the adjusted distribution when a draft token is rejected. Rejected tokens shorten the sequence and release their blocks in both models' caches.
- **`engine.py`.** `LLMEngine` owns the model, the caches, the scheduler and the loop, and is the only class the benchmark talks to.

### 7.6 Evaluation (`eval/`)

- **Golden oracle (`correctness.py`).** Generated once with Hugging Face `transformers` in BF16 with greedy decoding on 8 fixed prompts (short, code, math, 2,000-token context): the logits of the first prefill, the first 64 greedy token IDs, and the WikiText-2 perplexity. It is stored under `results/oracle/`.
- **Gate for lossless stages (A0 to A5, A12, B8 to B11b).** All 64 greedy tokens match on all 8 prompts. The largest logit difference against the oracle is logged, not gated, because reordering arithmetic in BF16 moves logits by more than any tight tolerance. The exception: if a stage's tokens diverge, it fails unless the logit difference is measured on the matching prefix and is larger than the oracle's margin between its first and second choice at the divergence point. That case is recorded as a near-tie, with both numbers.
- **Quality for lossy stages (A6n, A6, A6c, A7).** WikiText-2 perplexity on the test split in non-overlapping 2,048-token windows, the share of generated tokens that equal the oracle's, and the KL divergence from the oracle's distribution over the prefill positions of the 8 prompts.
- **Gate for lossy stages (designer's call).** The gate detects a broken kernel, not a quality judgement: perplexity below twice the oracle's, and mean KL divergence below 1.0. The actual numbers are then reported without a bound, whatever they are. Token equality is not a gate for these stages, because a correct quantisation changes some tokens.
- **Gate for A12.** Speculative decoding is lossless, so it is gated on exact greedy tokens with BF16 weights. Its results with INT4 weights are reported with the acceptance rate and are gated only on matching the target model's own greedy tokens.

## 8. Benchmark harness

### 8.1 Timing rules

- GPU time is measured with `torch.cuda.Event`; host-side scheduler time with `time.perf_counter_ns`. The host time is the time spent in scheduling and preparing a step, excluding waits on the GPU.
- 10 to 20 warm-up steps precede every measurement. Compile time is reported separately from steady-state speed.
- Each run records GPU clock, power draw and temperature through `pynvml`, before and after. A run whose clock drops by more than 10% during the measurement is flagged in its result line.

### 8.2 Definitions

- `ttft_ms`: time from request arrival to the first generated token.
- `tpot_ms`: time per output token after the first, per request; reported as median and 99th percentile.
- `itl_ms`: time between two consecutive tokens of one request; used for the chunked prefill plot.
- `decode_tok_s`: generated tokens per second over decode steps only.
- `total_tok_s`: all processed tokens (prompt plus generated) per second over the workload's wall time.
- `output_tok_s`: generated tokens per second over the workload's wall time, including queueing and prefill.
- `e2e_p99_ms`: 99th percentile of arrival-to-completion latency (TTFT plus the inter-token gaps); `first_to_last_p99_ms` excludes TTFT and queueing.
- `mbu_pct`: bytes of weight data read per generated token, times `decode_tok_s`, divided by the measured bandwidth in `results/hardware.json`.
- `cpu_sched_ms`: the host time defined in 8.1, median and 99th percentile per step.
- `exact_match_pct`: share of the 8 x 64 oracle tokens reproduced.

### 8.3 Result line

One JSON object per run, appended to `results/track_a.jsonl` or `results/track_b.jsonl`, with these keys:
`stage_id`, `track`, `config_flags` (the full `EngineConfig`), `cumulative` (true or false), `run_id`, `timestamp`, `gpu_name`, `driver_version`, `torch_version`, `triton_version`, `sdpa_backend`, `prompt_len`, `gen_len`, `batch_size`, `num_requests`, `ttft_ms`, `tpot_p50_ms`, `tpot_p99_ms`, `itl_p99_ms`, `decode_tok_s`, `total_tok_s`, `mbu_pct`, `peak_vram_mb`, `wasted_kv_pct`, `max_concurrent_requests`, `cpu_sched_ms` (median and 99th percentile), `compile_time_s`, `gpu_clock_mhz` (before and after), `gpu_power_w`, `gpu_temp_c`, `throttled`, `wikitext_ppl`, `kl_to_oracle`, `exact_match_pct`, `spec_acceptance_rate`, `prefix_cache_hit_pct`, `passed_gate`, and `notes`.

`results/hardware.json` holds: measured copy bandwidth in GB/s, measured BF16 and FP8 matmul throughput in TFLOP/s, whether `torch._scaled_mm` works on this GPU, which attention kernel SDPA dispatches to, Triton version, and the derived rooflines (BF16 weights and INT4 weights) in tokens per second.

### 8.4 GPU lock

Every command that uses the GPU (the benchmark, roofline, profiling, external comparison and oracle CLIs, and any test that asserts on timing) takes an exclusive lock on a file in the Linux home directory (`~/.cache/pocketserve/gpu.lock`), not on the Windows drive, where file locking is unreliable. Concurrent subagents therefore wait their turn instead of distorting each other's timings.

### 8.5 Workloads (`benchmarks/workloads.py`)

All workloads are generated from a fixed seed and are identical across stages and across the external comparison.

1. **Track A:** prompt lengths 128, 1,024 and 4,096 (and 8,192 for A7), 256 generated tokens, batch size 1.
2. **Variable-length mix:** 32 to 64 requests; prompt lengths drawn from a log-normal distribution between 64 and 1,024 tokens, output lengths between 32 and 512 tokens.
3. **Shared-prefix mix:** 32 requests, each with the same 1,500-token system prompt and a distinct 128-token query.
4. **Long-prefill interruption:** 8 requests decoding while a 4,096-token prompt arrives at a fixed step.
5. **Speculative decoding domains:** Python code, technical question answering, and creative writing prompt sets.

Arrival policy (designer's call): every request of a workload arrives at time zero, except in the long-prefill interruption, where the 4,096-token prompt arrives at decode step 80. One flag, `request_rate`, spreads arrivals over time for anyone who wants a paced stream; every result line records the policy in use, and the external comparison runs the same policy.

Prompts are spans of real text: token spans drawn from ShareGPT (downloaded once into `data/` in Phase 0, with its revision recorded) for the serving workloads, and the files in `benchmarks/prompts/` for Track A and the speculative domains. If the download fails, the workload generator stops with an error; it does not invent substitute text.

### 8.6 Profiler and external comparison

- `profile_step.py` exports a PyTorch Profiler Chrome trace and a per-kernel table for one decode step, for any stage. Used for A1 versus A4.
- `compare_external.py` runs official vLLM from its own environment (`envs/vllm/`) on the same prompts. Because vLLM sizes its memory from total VRAM and some is already in use by the desktop, its memory fraction is set so that its pool plus the desktop's usage stays under the total; the value is recorded in the result line. Owner's decision: vLLM is the only external reference; llama.cpp is out of scope.

## 9. Stage matrix

| ID | Track | Feature added | Main metric | Quality metric |
|---|---|---|---|---|
| A0 | A | Naive eager, no KV cache | Decode tokens/s against sequence length | Exact match, 100% |
| A1 | A | Static pre-allocated KV cache | Decode tokens/s, MBU %, dynamic-concatenation comparison | Peak VRAM |
| A2 | A | SDPA attention | Prefill TTFT, 4K-context tokens/s | Peak VRAM at 4K context |
| A3 | A | `torch.compile` (Inductor, no graphs) | Decode tokens/s, MBU % | Compile time |
| A4 | A | CUDA Graphs | Decode tokens/s, GPU busy % | Host gap per step from the trace |
| A5A, A5B, A5C, A5 | A | Triton kernels: residual+RMSNorm, query/key norm + rotary, SwiGLU, all three | Per-kernel time against eager and against Inductor, with and without compile + graphs | Kernel launches per step |
| A6n | A | Naive INT4 (expected regression) | Decode tokens/s | Memory traffic |
| A6 | A | Triton INT4, group sizes 64 and 128, round-to-nearest and activation-aware | Decode tokens/s against the INT4 roofline | Perplexity, KL, exact match |
| A6c | A | FP8, if supported on this GPU | Prefill and decode tokens/s | Perplexity, KL |
| A7 | A | 8-bit KV cache | Decode tokens/s at 4K and 8K context, VRAM saved | Perplexity change |
| A12 | A | Speculative decoding, K in {2, 3, 4, 5, 6, 8}, three prompt domains | Effective tokens/s, acceptance rate | Lossless check against greedy tokens |
| B8 | B | Static padded batching, batch sizes 4, 8, 16 | Aggregate tokens/s, largest batch before out-of-memory | Wasted KV % |
| B9 | B | PagedAttention, block size 16 | Largest concurrent request count in 8 GB | Wasted KV % |
| B10 | B | Continuous batching + bucketed CUDA Graphs | Aggregate tokens/s, median and 99th percentile end-to-end latency | Host scheduler time per step |
| B11a | B | Automatic prefix caching | TTFT on the shared-prefix mix | Cache hit rate |
| B11b | B | Chunked prefill, 512-token budget | 99th percentile inter-token latency during the 4K arrival | Inter-token latency timeline |
| Ref | both | Official vLLM | Tokens/s, TTFT, 99th percentile inter-token latency | Gap explanation |

The "what failed" table collects every negative result by reading the result lines: A6n, continuous batching at batch size 1, speculative decoding at each K where it lost, and every Triton kernel that lost to Inductor.

The optional batch-invariance check records the largest logit difference for one prompt decoded alone and the same prompt decoded inside a batch of 8.

## 10. Build order

Wave 0, by the integrator alone (it defines what everyone else builds against): the `uv` project, `config.py`, `runtime.py` (lock, telemetry, timing, result writer), `weights.py`, `model/`, the oracle, `hardware_roofline.py`, `run_ablation.py`, and stages A0 to A2 passing their gate.

Wave 1, in parallel, each piece testable on its own without the model:

- Triton kernels for residual+RMSNorm, query/key norm + rotary, and SwiGLU (7.3, first three rows), each against its PyTorch reference.
- INT4 packer and Triton INT4 kernel on random matrices (7.4).
- `BlockManager` with prefix cache, as pure Python with tests and no GPU.
- Workloads, profiler script, and the chart and table generator.

Wave 2: integrate the Wave 1 pieces into the engine (A3, A4, A5, A6n, A6), static batching (B8), paged KV with the paged attention kernels (B9).

Wave 3, in parallel once B9 passes: continuous batching with bucketed CUDA Graphs (B10); prefix caching (B11a); chunked prefill (B11b); 8-bit KV (A7); FP8 (A6c); speculative decoding (A12).

Wave 4: external comparison, the full final run of every stage, the tables and figures, and the batch-invariance check.

## 11. Changes to the owner's brief, with reasons

1. **Source location.** The repository lives in the Linux filesystem (`~/PocketServe`), reached from Windows at `\\wsl.localhost\Ubuntu\home\anurag\PocketServe`, not at `C:\Files\Projects\PocketServe`. Reason: measured in section 3.
2. **Logit gate.** "Maximum logit difference under 1e-2" is not used as the pass condition for lossless stages; token equality is, with the near-tie rule in 7.6. Reason: BF16 arithmetic reordering moves logits by more than that while leaving the chosen token unchanged.
3. **Attention library.** The `flash_attn` package is not a dependency. SDPA is used, and which kernel it dispatches to on this GPU is recorded. Reason: whether the flash-attention package builds for `sm_120` is not assumed.
4. **FP8 is probe-first.** Whether it can be measured depends on the Phase 0 probe (7.4).
5. **ShareGPT prompts are downloaded text** with a recorded revision, not generated stand-ins (8.5).
6. **One extra Triton kernel** (`paged_prefill_attn_triton.py`) is required for chunked prefill (7.3).
7. **VRAM budgets use about 7.0 GiB free**, not 8 GB (section 3), so the "requests that fit in 8 GB" figures will come out lower than the brief's estimates of about 8 (BF16) and about 27 (INT4 weights + 8-bit KV).

## 12. Code standard and deliverables (owner's additions)

The owner's words: this is a resume project with a blog post and proper infographics; all ablations must be present; the code must be neat, clean and professional.

Code standard, enforced by the project's own checks (`ruff` for lint and formatting, `pyright` for types, `pytest` for tests):

- Every module, class and public function has a short docstring that says what it is for; comments explain why, not what.
- Full type hints on every function signature. No untyped `dict` bags passed between modules where a small dataclass states the shape.
- One purpose per file, no dead code, no commented-out code, no leftover debugging, no placeholder or "TODO" branches.
- No defensive code for states that cannot happen, and no silent fallbacks: an unsupported configuration raises with a clear message.
- Every numerical kernel is tested against a plain PyTorch reference; every scheduler and block-manager behaviour is tested with a focused test.
- Shared style across files written by different subagents: the integrator runs the formatter and type check on the whole repository before each commit.

Deliverables generated from the result files, never hand-edited:

- Every chart named in the owner's brief (ten items, listed in section 13.1), as SVG and PNG, plus the Markdown tables for each stage matrix and the "what failed" table.
- A README that states what the engine is, shows the main result table and chart, and contains the one-command reproduction block.
- The inputs for the blog post: the tables, the figures, and the profiler traces.
- `results/` is committed, so the repository shows the measurements even to someone without the GPU.

### 12.1 Figures

| # | Figure | Source result lines |
|---|---|---|
| 1 | Track A ladder: tokens/s for A0 to A12 with the measured BF16 and INT4 rooflines | `track_a.jsonl` + `hardware.json` |
| 2 | Profiler traces of one decode step, A1 above A4 | `profile_step.py` output |
| 3 | Per-operation time: eager, `torch.compile`, Triton, for the three fused operations | `track_a.jsonl` |
| 4 | Speed against quality: tokens/s against WikiText-2 perplexity for BF16, FP8, INT4 variants, 8-bit KV, speculative decoding | `track_a.jsonl` |
| 5 | VRAM packing: weights, wasted padding, live KV, for static BF16 and for the full configuration | `track_b.jsonl` |
| 6 | Throughput and 99th percentile latency against concurrency (1 to 64): static batching, paged + continuous, vLLM | `track_b.jsonl` |
| 7 | Inter-token latency over 200 decode steps with a 4K prompt arriving at step 80, with and without chunked prefill | `track_b.jsonl` |
| 8 | TTFT for a cold prefix and for 50% and 90% prefix-cache hits | `track_b.jsonl` |
| 9 | Speculative decoding: speedup for each lookahead K in each of the three domains | `track_a.jsonl` |
| 10 | Architecture diagrams: INT4 unpacking in the kernel; paged block tables with the prefix-cache hash tree | Drawn by `viz/generate_blog_assets.py` from the code's constants |

## 13. Left to the builder

- Names of internal functions and classes, beyond the entry points named above.
- Triton block sizes and numbers of warps, to be chosen by measurement on this GPU.
- Exact eviction order within the prefix cache's unreferenced blocks (any least-recently-used order is acceptable).
- How the model loads tensors to the GPU (all at once is acceptable given 15 GiB of host RAM).
- Exact text of the 8 fixed prompts and the three domain prompt sets, within the kinds named in 7.6.
- How `llama.cpp` is built, provided it is built with CUDA for `sm_120` and its version is recorded.
