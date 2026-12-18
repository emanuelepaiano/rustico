# 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s

*[Italiano](2026-12-17-sycl-kquants.it.md) · English*

Same machine and model as `2026-12-17-sycl-iq-experts.md` (Arc Pro B60, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS,
whole model on the device). Branch `feature/sycl-iq-experts`. Item P6 of `docs/piano-prestazioni-b60.md`.

## Device time per call

Decode profile (`RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1 rustico bench --sycl 0 --pp 64 --tg 64`), µs
per call, quantization of the activations included.

| matrix | calls/token | float (before) | integer dot | GB/s after |
|---|--:|--:|--:|--:|
| Q5_K 12288×2048 | 14 | 86.9 | **58.3** | 297 |
| IQ4_XS 12288×2048 | 10 | 111.7 | **79.3** | 169 |
| Q5_K 2048×4096 | 20 | 32.7 | **22.0** | 262 |
| Q4_K 12288×2048 | 6 | 79.4 | **46.7** | 303 |
| IQ4_XS 8192×2048 | 6 | 76.9 | **56.8** | 157 |
| Q4_K 2048×4096 | 7 | 30.3 | **18.9** | 250 |
| IQ4_XS 2048×4096 | 4 | 45.2 | **33.7** | 132 |
| Q5_K 8192×2048 | 3 | 59.3 | **40.7** | 283 |
| Q4_K 8192×2048 | 1 | 54.3 | **33.2** | 284 |

Over 64 tokens: 291 → 198 ms, **−1.46 ms per token** (the plan estimated −1.2). The plan's bar
(≥ 300 GB/s per shape) is reached by Q4_K 12288×2048 and nearly by Q5_K (283–297). IQ4_XS stays at
132–169 GB/s.

Tried, on IQ4_XS 12288×2048:
- **Nibble → value table.** The `rd::kv` lookup 92 µs, a select between two 64-bit constants 105, a
  256-entry constant table of nibble pairs 100. Kept `rd::kv`.
- **Lanes per row.** 8 lanes 92.5, 16 83.6, 32 **79.5**; 8192×2048 64.7 → 56.9. Q4_K with 32 lanes:
  52.3 → 46.8 and 36.5 → 33.4. Q5_K: within ±2 µs.
- Hence a minimum lanes per row by type: 32 for IQ4_XS and Q4_K, 8 for the others.

## A fix: the q8_1 quantization on the device

While checking the new types, one dense IQ3_XXS case (9×768, 5 tokens) was 2.4e-4 off the reference
against ≤ 7e-6 everywhere else.
- **Cause.** Through an identity Q8_0 matrix, the GPU's q8_1 of the activations differed from ggml's in
  one value of 3840 (one q8 step). The device division `x / d` is not correctly rounded (OpenCL allows
  2.5 ulp), so `round()` took the other side of a .5.
- **What did not change it:** `-fp-model=precise` and `#pragma float_control(precise, on)`;
  `-fsycl-fp32-prec-div` is not an icpx option.
- **Fix.** One correction step with the exact residual (`fma`), which gives IEEE's quotient.
- Present since P3 (Q6_K), harmless for the model (a .5 rounded the other way). With the fix, the GPU
  quantization equals the reference on every value tested.

## Model

`rustico bench --pp 512 --tg 128 --depth 0,4096,16384 --ctx 20000`, after a warm-up run.

| build | device | pp512 tok/s (0 / 4k / 16k) | tg128 tok/s (0 / 4k / 16k) |
|---|---|--:|--:|
| P5 (`1d62198`) | 0 (OpenCL) | 509.5 / 447.1 / 428.5 | 59.37 / 56.33 / 54.73 |
| **P6** | 0 (OpenCL) | 509.9 / 447.3 / 429.4 | **65.27 / 62.29 / 60.25** |
| P5 | 2 (Level Zero) | 519.9 / 454.2 / 435.7 | 56.23 / 53.80 / 52.05 |
| **P6** | 2 (Level Zero) | 519.7 / 453.6 / 434.9 | **62.22 / 59.47 / 57.18** |

Decode +10% on both. Prefill unchanged.

## Checks

- **Unit tests.**
  - `tests/matvec.rs`: every quantized type except IQ1_S goes through the integer dot (one list,
    `MMVQ_TYPES` in `rsycl.cpp` and `integer_dot` in the test), on both the dense and expert paths.
  - Q4_K, Q5_K and IQ4_XS are ≤ 2.2e-7 against the q8_1 reference.
  - Bit for bit between one and several tokens, and between one slot and a batch.
  - matvec 5/5, qsa 2/2.
- **Golden SYCL 5/5.**
  - On the truncated model the q8_1 path is at 2.8e-1, the value the CUDA golden measures with the same
    numerics; same top-1 in 44–45 of 48 rows.
  - Wikitext (8 chunks, batches of 8 tokens): perplexity float 7.2638, integer 7.2957 (**+0.44%**, bar
    1%); same top-1 93.4%, mean KL 2.5e-2.
- **Clippy** `-D warnings`: clean.
- **Speculative identity** (`scripts/spec_check.py`, 3 prompts × 160 tokens): identical texts with no
  speculation, `--spec ngram --spec-force` and `--spec ngram,mtp --spec-force`.
