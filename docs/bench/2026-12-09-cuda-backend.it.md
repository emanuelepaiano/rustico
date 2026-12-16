# 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU

*Italiano · [English](2026-12-09-cuda-backend.md)*

- Hardware: RTX 3060 Laptop 6 GB (sm_86), driver 595.104.02, CUDA 13.2; CPU 16 thread.
- Modello: Qwen4-35B-A3B GSQ-RCO-IQ3_XXS troncato ai primi 4 layer (DeltaNet 0–2, Engram sul
  layer 1, sparse attention sul layer 3) + mixer finale e testa di output (Q6_K, 248320 righe).
  2.66 GB nel pool VRAM, caricamento 2.7 s.
- Comando: `RUSTICO_MODELS=~/Modelli cargo test --release -p rustico-cuda --features golden --test golden_gpu -- --ignored --nocapture`

## Correttezza (stesso comando)

Grafo di produzione su `CudaBackend` contro lo stesso grafo su `CpuBackend` (bit-identico al
riferimento M2): prompt di 48 token in batch 3+3+2+40 (l'ultimo passa da dequant + SGEMM), poi 4
passi greedy. 52 righe di logit: **top-1 identico su tutte**, errore massimo |Δ| / max|logit| =
**1.5e-6**.

## Velocità del modello troncato (4 layer + testa)

| fase | tempo | throughput |
|---|---:|---:|
| prefill 64 | 67.1 ms | 954 tok/s |
| decode dopo 64 | 11.75 ms/token | 85 tok/s |
| prefill 512 | 244.1 ms | 2098 tok/s |
| decode dopo 512 | 11.95 ms/token | 84 tok/s |

## Tempo per op sui pesi reali

| op | token | µs | µs/token |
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

## Osservazioni

- È una prima versione corretta, non ottimizzata (vedi PROGRESS D-020…D-023). In decode pesano:
  - il matvec a ~1/3 della banda (`2026-12-09-cuda-quant-matvec.it.md`);
  - le sincronizzazioni host per layer (logit del router, score dei blocchi oltre top_k);
  - la raccolta della tabella Engram sull'host (~0.4 ms);
  - molti lanci piccoli (~10 µs ciascuno con pool e upload).
- In prefill a 64 token il percorso SGEMM dequantizza a f32 i pesi a ogni chiamata, che domina
  `delta_net`, `sparse_attention` e il MoE (gli esperti, raggruppati per esperto, finiscono quasi
  tutti nel percorso matvec, e ognuno ha pochi token).
- Per confronto: llama.cpp sul modello intero fa 37.4 tok/s in decode (baseline M0). I 4 layer
  qui costano ~12 ms, di cui la testa di output (417 MB Q6_K) ~4 ms. Il target M4 richiede il port
  di mmvq, i workspace pre-allocati e i CUDA graphs.
