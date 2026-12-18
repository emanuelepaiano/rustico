# 2026-12-18 — Quali tipi di quantizzazione sono veloci sulla B60 (per una quantizzazione dedicata)

*Italiano · [English](2026-12-18-b60-quant-types.md)*

Arc Pro B60, OpenCL (`--sycl 2`), develop 9c30b5e. Domanda: con quali tipi di tensore una
quantizzazione di Qwen4-35B-A3B sarebbe più veloce su questa scheda?

## Matvec per tipo (micro-benchmark `matvec_bandwidth`, denso, Level Zero)

Stesso numero di pesi per ogni tipo: 131072×2048 (268 M pesi, letti dalla VRAM) e 4096×2048 (gli 8
esperti di un layer, in L2).

| Tipo | bit/peso | µs 131072×2048 | GB/s | µs 4096×2048 |
|---|---|---|---|---|
| IQ1_M | 1,75 | 363 | 162 | 15,6 |
| IQ2_XXS | 2,06 | 412 | 168 | 16,2 |
| IQ2_XS | 2,31 | 424 | 183 | 16,0 |
| IQ2_S | 2,5 | 446 | 193 | 17,2 |
| **Q4_K** | 4,5 | **461** | 327 | **14,4** |
| IQ3_XXS | 3,06 | 489 | 210 | 20,2 |
| Q5_K | 5,5 | 505 | 365 | 15,9 |
| Q6_K | 6,56 | 553 | 398 | 16,5 |
| IQ3_S | 3,44 | 565 | 204 | 20,5 |
| IQ4_XS | 4,25 | 756 | 189 | 25,7 |
| Q8_0 | 8,5 | 779 | 366 | 19,3 |

Su questa scheda i k-quant si leggono a 330–400 GB/s, i tipi IQ a griglia a 160–210 GB/s: per peso
Q4_K è più veloce di IQ3_XXS e IQ3_S, e IQ4_XS è il tipo a 4 bit più lento.

## I due modelli che abbiamo, decode per kernel (64 token, timestamp del dispositivo)

| Modello | tg (tok/s, ctx 4096) | pesi matvec / token | tempo matvec / token |
|---|---|---|---|
| GSQ-RCO-IQ3_XXS (esperti IQ1_M…IQ3_S, tronco Q5_K/IQ4_XS/Q4_K, `output` Q6_K) | 65,6 | 2,29 GB | 10,8 ms |
| Unsloth UD-Q4_K_M (esperti Q4_K/Q5_K/IQ4_XS/Q6_K, tronco Q8_0, `output` Q8_0) | 61,3–61,8 | 3,18 GB | 11,8 ms |

In UD-Q4_K_M il tronco Q8_0 costa ~5,4 ms per token (`attn_qkv_gate` 12288×2048 da solo 2,45 ms,
`output` 1,28 ms), gli esperti ~2,7 ms (gate/up IQ4_XS 28,2 µs per chiamata contro 19,1 di Q4_K).

## Stima per una quantizzazione per la B60 (non costruita)

Esperti tutti Q4_K, tronco Q5_K/Q6_K (come il tronco del file IQ3_XXS), `output` Q6_K, matrici Q8_0
piccole (hyper-connection, shared expert) invariate. Dai tempi per chiamata sopra:

- da UD-Q4_K_M: tronco Q8_0 → Q5_K −1,5 ms, `output` −0,3 ms, esperti IQ4_XS/Q5_K/Q6_K → Q4_K
  −0,4 ms: ~16,2 → ~14,0 ms per token, **~71 tok/s** (+15%);
- dal file IQ3_XXS: esperti → Q4_K −0,6 ms: **~70 tok/s** (+7%), con esperti a 4 bit.

Dimensione: esperti ~19 GB + tronco ~3 GB: sta nella scheda da 24 GB con 32–64k di contesto. È una
stima, da confermare costruendola. Per costruirla servono i pesi BF16 (~70 GB, non presenti su questa
macchina) oppure una ri-quantizzazione da UD-Q4_K_M (il tronco Q8_0 non perde quasi nulla; gli esperti
IQ4_XS perderebbero un po'), e un quantizzatore (`llama-quantize` di llama.cpp non è installato;
rustico ha solo Q8_0).
