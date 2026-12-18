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
