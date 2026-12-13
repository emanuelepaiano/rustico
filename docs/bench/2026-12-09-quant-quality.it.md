# 2026-12-09 — Qualità dei quant: GSQ-RCO-IQ3_XXS e UD-Q4_K_M contro UD-Q8_K_XL

*Italiano · [English](2026-12-09-quant-quality.md)*

Riferimento: **UD-Q8_K_XL** (esperti Q8_0, attenzione/DeltaNet/resto BF16, tabella Engram Q8_0;
62 GB). Non c'è un Q8_0 "puro" in locale: UD-Q8_K_XL è uguale o migliore (BF16 dove Q8_0 avrebbe
8.5 bpw) ed è la base usuale delle misure KL.

Metodo: `llama-perplexity` su wikitext-2 test, `-c 512 --chunks 100` (25 500 token valutati),
logit di base salvati una volta (`--kl-divergence-base`, 12.7 GB), poi `--kl-divergence` per ogni
quant sugli stessi blocchi. Esecuzione: attenzione su GPU, esperti in RAM, `-b 2048 -ub 512`
(con `-ub 2048` il buffer di calcolo da 2 GB non entra in 6 GB di VRAM).
Script: `scripts/quant-quality.sh`. Tempi: base 14.5 min (esperti riletti da disco, 34 GB di RSS),
ogni quant ~10 min.

| quant | GiB (esperti, tabella Engram) | PPL | PPL(Q)/PPL(Q8) | KL media | KL 99% | KL max | RMS Δp | stesso top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UD-Q8_K_XL (base) | 33.4 (Q8_0), 20.3 (Q8_0) | 7.5175 ± 0.126 | — | — | — | — | — | — |
| **UD-Q4_K_M** | 19.3 (Q4_K/Q5_K/IQ4_XS), 10.7 (IQ4_NL) | 7.5407 ± 0.127 | **1.0031 ± 0.0026** | **0.0484** | 0.517 | 4.59 | 5.87% | **91.1%** |
| **GSQ-RCO-IQ3_XXS** | ~11 (IQ3_XXS/GSQ), 20.3 (Q8_0) | 7.6566 ± 0.129 | **1.0185 ± 0.0045** | **0.1517** | 1.744 | 9.31 | 10.30% | **85.1%** |

(La PPL della base qui è quella ricostruita dai log-prob salvati in 16 bit; il passaggio di base
diretto dà 7.5289 ± 0.127.)

Lettura:
- UD-Q4_K_M è quasi indistinguibile dalla base in perplexity (+0.31%, entro ~1.2 σ) e ha KL media
  0.048.
- GSQ-RCO-IQ3_XXS costa +1.85% di perplexity (≈ 4 σ) e una KL media ~3.1× quella di UD-Q4_K_M;
  il token più probabile cambia sul 15% delle posizioni (9% con UD-Q4_K_M). La coda è più pesante
  (KL 99° percentile 1.74 contro 0.52).
- Per confronto, la differenza fra due implementazioni corrette dello stesso IQ3_XXS (llama.cpp
  CUDA vs CPU, `2026-12-09-golden-logits.it.md`) è KL ~0.02: la perdita di quantizzazione è ~7× più
  grande del rumore numerico.
