# 2026-12-09 — `CudaBackend`: blocks on the GPU and a truncated full-GPU model

*[Italiano](2026-12-09-cuda-backend.it.md) · English*

- Hardware: RTX 3060 Laptop 6 GB (sm_86), driver 595.104.02, CUDA 13.2; CPU 16 threads.
- Model: Qwen4-35B-A3B GSQ-RCO-IQ3_XXS truncated to the first 4 layers (DeltaNet 0–2, Engram on
  layer 1, sparse attention on layer 3) + final mixer and output head (Q6_K, 248320 rows).
  2.66 GB in the VRAM pool, load time 2.7 s.
- Command: `RUSTICO_MODELS=~/Models cargo test --release -p rustico-cuda --features golden --test golden_gpu -- --ignored --nocapture`

## Correctness (same command)

Production graph on `CudaBackend` against the same graph on `CpuBackend` (bit-identical to the
M2 reference): a 48-token prompt in batches 3+3+2+40 (the last goes through dequant + SGEMM), then 4
greedy steps. 52 rows of logits: **top-1 identical on all of them**, maximum error |Δ| / max|logit| =
**1.5e-6**.

## Speed of the truncated model (4 layers + head)

| phase | time | throughput |
|---|---:|---:|
| prefill 64 | 67.1 ms | 954 tok/s |
| decode after 64 | 11.75 ms/token | 85 tok/s |
| prefill 512 | 244.1 ms | 2098 tok/s |
| decode after 512 | 11.95 ms/token | 84 tok/s |

## Time per op on the real weights

| op | tokens | µs | µs/token |
|---|---:|---:|---:|
| hc_mix | 1 | 95 | 94.9 |
| delta_net | 1 | 340 | 339.7 |
| sparse_attention (ctx ≥ 512) | 1 | 498 | 497.6 |
| moe_ffn | 1 | 507 | 507.1 |
| engram | 1 | 637 | 636.7 |
| hc_mix | 64 | 672 | 10.5 |
| delta_net | 64 | 4948 | 77.3 |
| sparse_attention (ctx ≥ 512) | 64 | 5693 | 89.0 |
| moe_ffn | 64 | 9240 | 144.4 |
| engram | 64 | 2755 | 43.0 |

## Observations

- This is a first correct version, not an optimized one (see PROGRESS D-020…D-023). In decode the weight comes from:
  - the matvec at ~1/3 of bandwidth (`2026-12-09-cuda-quant-matvec.md`);
  - per-layer host synchronizations (router logits, block scores beyond top_k);
  - gathering the Engram table on the host (~0.4 ms);
  - many small launches (~10 µs each with pool and upload).
- In prefill at 64 tokens the SGEMM path dequantizes the weights to f32 on every call, which dominates
  `delta_net`, `sparse_attention` and the MoE (the experts, grouped by expert, almost all end up
  in the matvec path, and each has few tokens).
- For comparison: llama.cpp on the whole model does 37.4 tok/s in decode (M0 baseline). The 4 layers
  here cost ~12 ms, of which the output head (417 MB Q6_K) is ~4 ms. The M4 target requires porting
  mmvq, pre-allocated workspaces and CUDA graphs.
