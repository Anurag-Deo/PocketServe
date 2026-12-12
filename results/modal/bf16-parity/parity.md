# BF16 production-feature comparison

Same Modal RTX PRO 6000, Qwen3-1.7B, exact 64-request variable workload. Both engines use BF16 weights and BF16 KV. vLLM is unchanged production-default 0.35.0.

| Concurrency | PocketServe tok/s | vLLM tok/s | PocketServe / vLLM | PocketServe P99 E2E ms | vLLM P99 E2E ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 176.7 | 301.6 | 58.6% | 60123.6 | 35234.9 |
| 4 | 588.3 | 989.4 | 59.5% | 17770.8 | 10568.0 |
| 8 | 1019.7 | 1693.8 | 60.2% | 10249.4 | 6169.9 |
| 16 | 1494.6 | 2596.5 | 57.6% | 6838.7 | 3936.4 |
| 32 | 2288.3 | 4003.5 | 57.2% | 4700.9 | 2683.8 |
| 64 | 2295.4 | 4420.7 | 51.9% | 4732.1 | 2455.8 |

PocketServe uses its own paged Triton attention; vLLM uses FlashAttention 2. That implementation difference remains explicit. No quantized result is included.
