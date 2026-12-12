# BF16 saturation study

Qwen3-1.7B, the same 512 requests on both engines, 76,971 generated tokens per run, separate Modal RTX PRO 6000 Blackwell GPUs. Both engines use BF16 weights and KV; EOS is ignored. vLLM is unmodified 0.35.0.

## Repeated finalists

Each number is the median of the per-trial statistic over three runs. The throughput range is the min–max over those runs.

| Engine | Cap (observed) | TTFT p50 (ms) | ITL p99 (ms) | TPOT p50 / p99 (ms) | E2E p99 (s) | Output tok/s | tok/s range |
|---|---:|---:|---:|---:|---:|---:|---:|
| PocketServe: PyTorch Flash prefill, Triton decode | 384 | 962.0 | 159.9 | 27.6 / 51.6 | 8.28 | 9,090 | 9,073–9,106 |
| vLLM: default attention, explicit default-equivalent budget | 384 | 1,001.6 | 158.7 | 22.4 / 43.3 | 6.63 | 11,302 | 11,282–11,346 |
| vLLM: default attention, explicit default-equivalent budget | 512 | 997.4 | 167.7 | 23.1 / 58.5 | 6.46 | 11,845 | 11,845–11,892 |

TTFT is arrival to first token; E2E is arrival to completion. ITL pools gaps between adjacent tokens across requests. TPOT averages those gaps within each request before computing the percentile across requests. Output tok/s counts generated tokens only and uses the entire burst wall time.

These are **in-process burst** latencies, not the [article's Poisson serving latencies](https://easonhuang.dev/blog/llm_inference_engine) or an HTTP SLO. PocketServe's per-request clock starts after enqueue; vLLM's starts before submitting the burst. Don't read the TTFT difference as a PocketServe win. The archived PocketServe rows contain the percentiles shown here, not the article's full p50/p90/p99 set.

PocketServe reached **80.4% at the same cap** and **76.7% of vLLM’s best median**. Strongest unshipped prototype: 9,243 tok/s with finer graph buckets.

## Matched cap sweep (before optional Flash prefill)

| Concurrency cap | PocketServe before (tok/s) | PocketServe cheaper bookkeeping (tok/s) | vLLM baseline (tok/s) |
|---:|---:|---:|---:|
| 32 | 4,448 | 4,528 | 5,483 |
| 64 | 6,053 | 6,206 | 7,693 |
| 96 | 6,666 | 6,875 | 8,860 |
| 128 | 6,887 | 7,186 | 9,748 |
| 192 | 7,204 | 7,660 | 10,427 |
| 256 | 7,481 | 8,024 | 10,699 |
| 384 | 6,873 | 7,503 | 11,321 |
| 512 | 6,653 | 7,225 | 11,832 |

One run per cap in the matched sweep. All caps were reached. The burst ends at 512 requests; the sweep does not establish an absolute hardware limit. Both wall clocks include submission and prefill; vLLM starts per-request latency before submission, PocketServe after enqueue.

## Artifacts

- [PocketServe raw rows](pocketserve.jsonl) (experiment label added; failed gates are not throughput results)
- [vLLM compact rows](vllm.jsonl) (ITL and TPOT derived from archived streaming request gaps; non-streaming control has no token latencies; traces retained on Modal)
- [Trace-derived kernel totals](profiles.json), [paged attention probe](native-microbench.json), [provenance](manifest.json)

## Reproduce the repeated finalists

```bash
uv run python -m benchmarks.compare_external --export peak
uv run python -m benchmarks.run_ablation --stage BMAX --refresh-hardware \
  --workload-input workloads/peak.json --concurrency 384 --repeat 3 \
  --set quant=bf16 kv_dtype=bf16 compile=inductor cuda_graph=true \
  kv_cache=paged attn_backend=paged_flash scheduler=continuous prefix_cache=true \
  chunked_prefill=true block_size=256 max_num_batched_tokens=16384 kv_pool_fraction=0.8 \
  'triton_fusions=[rmsnorm,qknorm_rope,swiglu]'

for cap in 384 512; do
  for trial in 1 2 3; do
    envs/vllm/bin/python -m benchmarks.external_vllm --input workloads/peak.json \
      --output "results/vllm-peak-c${cap}-r${trial}.json" --concurrency "$cap" \
      --max-num-batched-tokens 16384 --streaming
  done
done
```

Use vLLM 0.35.0 in a separate environment. The explicit budget matches the effective default in this experiment. The PocketServe command appends to the Track B results.
