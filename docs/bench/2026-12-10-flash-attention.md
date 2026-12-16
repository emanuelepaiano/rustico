# 2026-12-10 — Sparse attention in prefill on tensor cores (`qsa_flash_*`)

*[Italiano](2026-12-10-flash-attention.it.md) · English*

Hardware: RTX 3060 Laptop 6 GB (sm_86), CUDA 13.2. Model Qwen4-35B-A3B IQ3_XXS, q8_0 KV.

## Kernels

- `qsa_tile_blocks`: for each tile of 32/g tokens (g = 8 → 4 tokens) it builds the sorted union
  of the blocks (kpool = 4 cells) selected by `qsa_select`, with the mask of the tokens that
  select them (bit plane in shared memory).
- `qsa_flash_*`: FlashAttention-2 per block (KV head, tile): 32 query rows (tokens × heads of the
  GQA group), 64 cells per step, online softmax, Q·Kᵀ and P·V with `mma.m16n8k16` f16 → f32.
  A K/V row is read once per tile instead of once per token. Per-row masking:
  causal + indexer selection. Only head_dim 256, batch ≥ 16, sm ≥ 80.
- Toggle: `CudaOptions::flash_attention` (default: on unless `exact_matvec`).

## Correctness

`flash_attention_matches` (16 heads / 2 KV heads of 256, sparse top-16 and dense, up to 4388 cells):
maximum error 3.7e-4 with an f32 cache (f16 products), ~6e-3 with a q8_0 cache (like the f32 kernel).

Golden batch (`RUSTICO_GOLDEN_BATCH=1`, 491 tokens):

| | top-1 | mean KL |
|---|---|---|
| before (per-token kernel) | 94.7% | 2.13e-2 |
| `qsa_flash` | 93.7% | 2.11e-2 |
| llama.cpp CUDA | 94.7% | 1.92e-2 |

(KL unchanged; the top-1 difference is 5 tokens out of 491 at near-tie positions.)

## Performance

`bench_block_ops_gpu`, sparse_attention with context ≥ 512:

| tokens | before (µs) | after (µs) |
|---|---|---|
| 64 | 2331 | 2046 |
| 512 | 30269 | 15666 |

nsys profile of prefill (`--depth 4096 --pp 512`, 4608 tokens): attention 1.76 s → 0.55 s
(`qsa_attend_part_q8_0_q8_0` 720 launches → `qsa_flash_q8_0_q8_0` 90 launches); total GPU time in
kernels 6.8 s → 4.28 s.

`rustico bench --depth 4096 --pp 512 --tg 0 --ctx 8192 --prefill-gpu-min-tokens 32`:
**253.2 → 275.5 tok/s**.
