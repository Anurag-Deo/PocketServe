# BF16 production-feature comparison

Modal RTX PRO 6000 Blackwell instances, Qwen3-1.7B, and the same 64-request variable workload. Both engines use BF16 weights and BF16 KV. vLLM is unchanged production-default 0.35.0.

| Concurrency | PocketServe tok/s | vLLM tok/s | PocketServe / vLLM | PocketServe P99 E2E ms | vLLM P99 E2E ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 284.9 | 301.6 | 94.5% | 37249.5 | 35234.9 |
| 4 | 992.3 | 989.4 | 100.3% | 10508.0 | 10568.0 |
| 8 | 1680.3 | 1693.8 | 99.2% | 6206.2 | 6169.9 |
| 16 | 2547.8 | 2596.5 | 98.1% | 4010.6 | 3936.4 |
| 32 | 3528.8 | 4003.5 | 88.1% | 3044.9 | 2683.8 |
| 64 | 3555.6 | 4420.7 | 80.4% | 3052.9 | 2455.8 |

PocketServe uses its own paged Triton attention; vLLM uses FlashAttention 2. No quantized result is included. Throughput is measured once per case. vLLM starts latency before submission; PocketServe starts it after enqueue.
