# BF16 production-feature comparison

Same Modal RTX PRO 6000, Qwen3-1.7B, exact 64-request variable workload. Both engines use BF16 weights and BF16 KV. vLLM is unchanged production-default 0.35.0.

| Concurrency | PocketServe tok/s | vLLM tok/s | PocketServe / vLLM | PocketServe P99 E2E ms | vLLM P99 E2E ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 176.9 | 301.6 | 58.7% | 60027.0 | 35234.9 |
| 4 | 594.9 | 989.4 | 60.1% | 17560.0 | 10568.0 |
| 8 | 1022.8 | 1693.8 | 60.4% | 10216.1 | 6169.9 |
| 16 | 1519.0 | 2596.5 | 58.5% | 6721.1 | 3936.4 |
| 32 | 2220.8 | 4003.5 | 55.5% | 4841.1 | 2683.8 |
| 64 | 2338.6 | 4420.7 | 52.9% | 4643.4 | 2455.8 |

PocketServe uses its own paged Triton attention; vLLM uses FlashAttention 2. That implementation difference remains explicit. No quantized result is included.
