# 2026-12-10 — Chunked Gated DeltaNet (ADR-003)

*[Italiano](2026-12-10-deltanet-chunked.it.md) · English*

`bench_block_ops_gpu` (layer 0 of the real model, full `delta_net` op: projections, conv,
norms, recurrence, output), µs per call:

| configuration | 1 token | 64 tokens | 512 tokens |
|---|--:|--:|--:|
| token-by-token recurrence | 132 | 1348 | 6733 |
| chunked 32 × 32 (scalar reads) | 118 | 994 | 6708 |
| chunked 32 × 64 (scalar reads) | 118 | 872 | 5817 |
| chunked 32 × 128 (scalar reads) | 118 | 928 | 5946 |
| chunked 16 × 64 (scalar reads) | 118 | 841 | 5189 |
| chunked 16 × 32 (scalar reads) | 118 | 839 | 5556 |
| chunked 32 × 64 (float4) | 132 | 1062 | 5008 |
| **chunked 16 × 64 (float4)** | 118 | **690** | **4023** |
| chunked 16 × 32 (float4) | 119 | 738 | 4558 |

(tokens per block × state columns per CUDA block; at 1 token the recurrence stays.)

nsys, kernel only: `dn_delta_chunked_16_64` ~0.95 ms at 512 tokens, against 5.1 ms for `dn_delta`.

Full model, `rustico bench --depth 4096 --pp 512 --tg 0 --prefill-gpu-min-tokens 32`:
pp 230 → **253 tok/s** (with MMQ). Golden with the prompt in one batch: top-1 94.7% (llama.cpp 94.7%),
mean KL 2.13e-2 (llama.cpp 1.92e-2).

Remaining: `dn_conv` sequential over tokens (~0.3 ms at 512 tokens, parallelizable), the
BF16 projections without MMQ (dequant + SGEMM).
