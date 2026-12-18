# 2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization)

*[Italiano](2026-12-18-b60-quant-types.it.md) · English*

Arc Pro B60, OpenCL (`--sycl 2`), develop 9c30b5e. Question: which tensor types would make a
quantization of Qwen4-35B-A3B fastest on this card?

## Matvec per type (micro-benchmark `matvec_bandwidth`, dense, Level Zero)

Same weight count for every type: 131072×2048 (268 M weights, streamed from VRAM) and 4096×2048
(one layer's 8 experts, L2-resident).

| Type | bits/weight | µs 131072×2048 | GB/s | µs 4096×2048 |
|---|---|---|---|---|
| IQ1_M | 1.75 | 363 | 162 | 15.6 |
| IQ2_XXS | 2.06 | 412 | 168 | 16.2 |
| IQ2_XS | 2.31 | 424 | 183 | 16.0 |
| IQ2_S | 2.5 | 446 | 193 | 17.2 |
| **Q4_K** | 4.5 | **461** | 327 | **14.4** |
| IQ3_XXS | 3.06 | 489 | 210 | 20.2 |
| Q5_K | 5.5 | 505 | 365 | 15.9 |
| Q6_K | 6.56 | 553 | 398 | 16.5 |
| IQ3_S | 3.44 | 565 | 204 | 20.5 |
| IQ4_XS | 4.25 | 756 | 189 | 25.7 |
| Q8_0 | 8.5 | 779 | 366 | 19.3 |

On this card the k-quants are read at 330–400 GB/s, the IQ grid types at 160–210 GB/s: per weight
Q4_K is faster than IQ3_XXS and IQ3_S, and IQ4_XS is the slowest 4-bit type.

## The two models we have, decode by kernel (64 tokens, device timestamps)

| Model | tg (tok/s, ctx 4096) | matvec weights / token | matvec time / token |
|---|---|---|---|
| GSQ-RCO-IQ3_XXS (experts IQ1_M…IQ3_S, trunk Q5_K/IQ4_XS/Q4_K, `output` Q6_K) | 65.6 | 2.29 GB | 10.8 ms |
| Unsloth UD-Q4_K_M (experts Q4_K/Q5_K/IQ4_XS/Q6_K, trunk Q8_0, `output` Q8_0) | 61.3–61.8 | 3.18 GB | 11.8 ms |

In UD-Q4_K_M the Q8_0 trunk costs ~5.4 ms per token (`attn_qkv_gate` 12288×2048 alone 2.45 ms,
`output` 1.28 ms), the experts ~2.7 ms (IQ4_XS gate/up 28.2 µs per call against 19.1 for Q4_K).

## Estimate for a B60 quantization (not built)

Experts all Q4_K, trunk Q5_K/Q6_K (the IQ3_XXS file's trunk is like this), `output` Q6_K, small
Q8_0 matrices (hyper-connections, shared expert) unchanged. From the per-call times above:

- from UD-Q4_K_M: trunk Q8_0 → Q5_K −1.5 ms, `output` −0.3 ms, experts IQ4_XS/Q5_K/Q6_K → Q4_K
  −0.4 ms: ~16.2 → ~14.0 ms per token, **~71 tok/s** (+15%);
- from the IQ3_XXS file: experts → Q4_K −0.6 ms: **~70 tok/s** (+7%), with 4-bit experts.

Size: experts ~19 GB + trunk ~3 GB: it fits the 24 GB card with 32–64k of context. An estimate,
to be confirmed by building it. Building it needs the BF16 weights (~70 GB, not on this machine)
or a requantization from UD-Q4_K_M (its Q8_0 trunk loses almost nothing; its IQ4_XS experts would
lose a little), and a quantizer (llama.cpp's `llama-quantize` is not installed; rustico has only Q8_0).

## The other variants of the ISTA-DASLab GSQ-RCO repository (types read from its `tensor-allocation` files; nothing downloaded)

`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` is where the IQ3_XXS file in use comes from (same size to the byte). Types per
variant, MTP head left out (experts = the 120 `ffn_*_exps` tensors):

| Variant | File | bpw | Experts | Trunk | In rustico |
|---|---|---|---|---|---|
| IQ2_S | 13.4 GB | 2.75 | IQ2_XS 28, IQ2_XXS 33, IQ3_S 30, IQ2_S 15, IQ1_M 6, IQ1_S 6, IQ3_XXS 2 | IQ4_XS, Q5_K, Q4_K | loads; 6 IQ1_S tensors without an integer kernel |
| IQ3_XXS | 15.5 GB | 3.25 | IQ3_S 66, IQ2_S 22, IQ2_XXS 11, IQ3_XXS 10, IQ2_XS 9, IQ1_M 2 | Q5_K 37, IQ4_XS 20, Q4_K 14, Q6_K 9 | **the current file**, 65.6 tok/s |
| **IQ3_S** | 16.6 GB | 3.50 | IQ3_S 91, IQ3_XXS 16, IQ2_S 5, IQ2_XXS 4, IQ2_XS 2, IQ1_M 2 | Q5_K 39, Q6_K 13, Q4_K 12, IQ4_XS 10, Q8_0 6 | loads; ~63–65 tok/s estimated |
| Q2_K_XL | 14.5 GB | 3.00 | IQ3_S 44, IQ2_S 28, IQ2_XXS 21, IQ2_XS 19, IQ3_XXS 5, IQ1_S 3 | IQ4_XS, Q5_K, Q4_K | loads; 3 IQ1_S tensors without an integer kernel |
| Q3_K | 16.6 GB | 3.50 | Q3_K 71, Q2_K 42, Q2_0 5, Q5_K 2 | Q8_0 | **does not load** (Q3_K, Q2_K, Q2_0) |
| Q3_K_XL | 18.8 GB | 4.00 | Q3_K 70, IQ4_XS 39, Q2_K 8, Q4_K 3 | Q8_0 | **does not load** (Q3_K, Q2_K) |
| Q3_K_XXS | 14.5 GB | 3.00 | Q2_K 87, Q2_0 24, Q3_K 8, Q4_K 1 | Q8_0 | **does not load** (Q3_K, Q2_K, Q2_0) |
| Q4_K_S | 20.9 GB | 4.50 | IQ4_XS 91, Q4_K 19, Q3_K 8, Q2_K 2 | Q8_0 | **does not load** (10 tensors Q3_K / Q2_K); ~57–59 tok/s if it did |

All variants use the same second file (the n-gram table, 21.7 GB, already on disk). rustico reads no Q3_K, Q2_K or Q2_0
tensor (`is_supported` is false for them). Estimates from the per-call times of the two profiles above:
IQ3_S differs from IQ3_XXS by +0.14 ms of experts and a few Q8_0 trunk tensors; Q4_K_S would have the expert cost of
IQ3_XXS (IQ4_XS ≈ 28 µs per call against 24–28 for IQ3_S) plus the Q8_0 trunk of UD-Q4_K_M (+2.1 ms). None of the variants
uses Q4_K for most experts, so none is the Q4_K-experts file estimated above at ~70 tok/s.
