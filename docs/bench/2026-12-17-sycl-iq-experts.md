# 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s

*[Italiano](2026-12-17-sycl-iq-experts.it.md) · English*

Same machine and model as `2026-12-17-sycl-q8-rows.md` (Arc Pro B60, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, whole
model on the device). Branch `feature/sycl-iq-experts` (on top of `feature/sycl-short-rows`). Item P5 of
`docs/piano-prestazioni-b60.md`.

## Device time per call

Decode profile (`RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1 rustico bench --sycl 0 --pp 64 --tg 64`), µs
per call (8 slots, one token's experts), quantization of the activations included.

| matrix (`matvec_ids`) | calls/token | float (before) | integer dot | GB/s after |
|---|--:|--:|--:|--:|
| IQ3_S 512×2048 (gate/up) | 36 | 28.8 | **24.2** | 149 |
| IQ3_S 2048×512 (down) | 30 | 33.8 | **26.6** | 135 |
| IQ2_XXS 512×2048 | 10 | 68.3 | **20.0** | 108 |
| IQ3_XXS 512×2048 | 6 | 67.2 | **24.1** | 133 |
| IQ3_XXS 2048×512 | 4 | 67.4 | **28.2** | 114 |
| IQ2_S 512×2048 | 18 | 26.2 | **20.9** | 127 |
| IQ2_XS 512×2048 | 8 | 24.3 | **20.7** | 115 |
| IQ1_M 512×2048 | 2 | 25.3 | **18.0** | 102 |

Over 64 tokens: 276.6 → 178 ms, **−1.5 ms per token**. The plan's bars (IQ2_XXS and IQ3_XXS ≥ 150 GB/s,
IQ3_S ≥ 200) are not reached; the gain per token is about the plan's estimate (−1.5 ms).

Tried and dropped:
- **Grids in local memory**, the original idea of P5. Copied per work-group of 4 or 8 sub-groups (32 or
  64 rows), they give 181–182 ms against 178: the lookups go through the cache and are not the bottleneck.
- **Lanes per row.** 4/8/16/32 × 1 and 32 × 2: 8 is the best for gate/up and down, 4 loses ~2 µs on
  down, 16–32 up to 10–20 µs.

## Model

`rustico bench --pp 512 --tg 128 --depth 0,4096,16384 --ctx 20000`, after a warm-up run.

| build | device | pp512 tok/s (0 / 4k / 16k) | tg128 tok/s (0 / 4k / 16k) |
|---|---|--:|--:|
| P4 (`c1898ed`) | 0 (OpenCL) | 510.1 / 447.8 / 429.9 | 55.06 / 52.88 / 51.19 |
| **P5** | 0 (OpenCL) | 509.5 / 447.1 / 428.5 | **59.37 / 56.33 / 54.73** |
| P4 | 2 (Level Zero) | 519.6 / 454.0 / 435.2 | 52.28 / 50.09 / 48.50 |
| **P5** | 2 (Level Zero) | 519.9 / 454.2 / 435.7 | **56.23 / 53.80 / 52.05** |

Decode +7–8% on both. Prefill unchanged (the experts of a prompt go through the tiled GEMM).

## What changed

- `crates/rustico-sycl/cpp/rsycl.cpp`:
  - `vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m`, ported from `crates/rustico-cuda/kernels/mmvq.cu`
    (ggml-cuda's `vecdotq.cuh`). The CUDA byte-SIMD intrinsics are written in 32-bit arithmetic; the
    grids come from the existing table buffer.
  - The `mmvq` template got an `IDS` form: slot s multiplies expert ids[s] by x row s / xdiv, one slot per
    work-group row.
  - `rsycl_mmvq_ids` is the entry point called by `rsycl_matvec_ids` (`blocks.cpp`). It returns −1 for the
    other types, which keep the float matvec.
  - The shape rule counts 8 slots, never the actual count, so a slot gets the same bits in any batch.
  - The minimum is 8 lanes per row. This changes nothing for the dense shapes of P4.
- The float path is still there with `RUSTICO_SYCL_NO_MMVQ=1` or `SyclDevice::set_integer_matvec(false)`.

## Checks

- New `tests/matvec.rs::matvec_ids_matches_the_reference_for_every_type`: every type, 3 experts, gate/up
  and down shapes, against the dequantized f64 product (q8_1 activations for the integer types).
  - IQ3_S and IQ1_M ≤ 1e-7.
  - IQ2_* and IQ3_XXS 3e-6 … 4e-5, from ggml's truncation of the integer partial sums (`sumi * ls / 8`;
    CUDA, longer rows: 7e-6). The bar is 1e-4: a decoding error would be ~1e-1.
  - Slot 0 alone gives the same bits as in the batch.
- matvec 5/5, qsa 2/2. Golden SYCL 5/5. The wikitext check (8 chunks, batches of 8 tokens, whole model)
  compares integer against float, experts included: perplexity 7.2638 → **7.2639 (+0.00%)**, same top-1
  93.7%, mean KL 2.3e-2.
- Clippy `-D warnings` clean.
- Speculative identity (`scripts/spec_check.py`, 3 prompts × 160 tokens): identical texts with no
  speculation, `--spec ngram --spec-force` and `--spec ngram,mtp --spec-force`.
