# 2026-12-09 — Quant quality: GSQ-RCO-IQ3_XXS and UD-Q4_K_M against UD-Q8_K_XL

*[Italiano](2026-12-09-quant-quality.it.md) · English*

Reference: **UD-Q8_K_XL** (Q8_0 experts, attention/DeltaNet/rest BF16, Q8_0 Engram table;
62 GB). There is no "pure" Q8_0 locally: UD-Q8_K_XL is equal or better (BF16 where Q8_0 would
be 8.5 bpw) and is the usual basis for KL measurements.

Method: `llama-perplexity` on the wikitext-2 test set, `-c 512 --chunks 100` (25 500 tokens evaluated),
base logits saved once (`--kl-divergence-base`, 12.7 GB), then `--kl-divergence` for each
quant on the same blocks. Run setup: attention on GPU, experts in RAM, `-b 2048 -ub 512`
(with `-ub 2048` the 2 GB compute buffer does not fit in 6 GB of VRAM).
Script: `scripts/quant-quality.sh`. Times: base 14.5 min (experts re-read from disk, 34 GB of RSS),
each quant ~10 min.

| quant | GiB (experts, Engram table) | PPL | PPL(Q)/PPL(Q8) | mean KL | KL 99% | KL max | RMS Δp | same top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UD-Q8_K_XL (base) | 33.4 (Q8_0), 20.3 (Q8_0) | 7.5175 ± 0.126 | — | — | — | — | — | — |
| **UD-Q4_K_M** | 19.3 (Q4_K/Q5_K/IQ4_XS), 10.7 (IQ4_NL) | 7.5407 ± 0.127 | **1.0031 ± 0.0026** | **0.0484** | 0.517 | 4.59 | 5.87% | **91.1%** |
| **GSQ-RCO-IQ3_XXS** | ~11 (IQ3_XXS/GSQ), 20.3 (Q8_0) | 7.6566 ± 0.129 | **1.0185 ± 0.0045** | **0.1517** | 1.744 | 9.31 | 10.30% | **85.1%** |

(The base PPL here is the one reconstructed from the log-probs saved at 16 bits; the direct base pass
gives 7.5289 ± 0.127.)

Reading:
- UD-Q4_K_M is almost indistinguishable from the base in perplexity (+0.31%, within ~1.2 σ) and has a mean KL
  of 0.048.
- GSQ-RCO-IQ3_XXS costs +1.85% perplexity (≈ 4 σ) and a mean KL ~3.1× that of UD-Q4_K_M;
  the most probable token changes in 15% of positions (9% with UD-Q4_K_M). The tail is heavier
  (99th-percentile KL 1.74 versus 0.52).
- For comparison, the difference between two correct implementations of the same IQ3_XXS (llama.cpp
  CUDA vs CPU, `2026-12-09-golden-logits.md`) is KL ~0.02: the quantization loss is ~7× larger
  than the numerical noise.
