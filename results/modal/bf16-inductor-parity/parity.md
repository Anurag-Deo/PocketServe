# BF16 production-feature comparison

Same Modal RTX PRO 6000, Qwen3-1.7B, exact 64-request variable workload. Both engines use BF16 weights and BF16 KV. vLLM is unchanged production-default 0.35.0.

| Concurrency | PocketServe tok/s | vLLM tok/s | PocketServe / vLLM | PocketServe P99 E2E ms | vLLM P99 E2E ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 282.0 | 301.6 | 93.5% | 37639.2 | 35234.9 |
| 4 | 998.5 | 989.4 | 100.9% | 10435.0 | 10568.0 |
| 8 | 1651.3 | 1693.8 | 97.5% | 6314.2 | 6169.9 |
| 16 | 2482.5 | 2596.5 | 95.6% | 4111.8 | 3936.4 |
| 32 | 3503.4 | 4003.5 | 87.5% | 3069.0 | 2683.8 |
| 64 | 3511.8 | 4420.7 | 79.4% | 3090.3 | 2455.8 |

PocketServe uses its own paged Triton attention; vLLM uses FlashAttention 2. That implementation difference remains explicit. No quantized result is included.
