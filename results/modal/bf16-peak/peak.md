# BF16 saturation study

Qwen3-1.7B, 512 identical requests, 76,971 generated tokens per run, separate Modal RTX PRO 6000 Blackwell GPUs. Both engines use BF16 weights and KV; EOS is ignored. vLLM is unmodified 0.35.0.

## Repeated finalists

| Engine | Cap (observed) | Median output tok/s | Range (3 runs) | Median P99 E2E (s) |
|---|---:|---:|---:|---:|
| PocketServe: PyTorch Flash prefill, Triton decode | 384 | 9,090 | 9,073–9,106 | 8.28 |
| vLLM: default attention, explicit default-equivalent budget | 384 | 11,302 | 11,282–11,346 | 6.63 |
| vLLM: default attention, explicit default-equivalent budget | 512 | 11,845 | 11,845–11,892 | 6.46 |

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
- [vLLM compact rows](vllm.jsonl) (request traces retained on Modal; shapes and token counts checked against the common input)
- [Trace-derived kernel totals](profiles.json), [paged attention probe](native-microbench.json), [provenance](manifest.json)
- [Decisions, caveats, and reproduction](../../../state.md)
