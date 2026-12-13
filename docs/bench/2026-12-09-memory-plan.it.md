# 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`)

*Italiano · [English](2026-12-09-memory-plan.md)*

Comando:

```bash
rustico inspect --model ~/Modelli/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --vram-budget 5.8G --ctx 65536 --cache-type-k q8_0 --cache-type-v q8_0
```

## Validazione contro la VRAM misurata

`rustico-cuda/tests/golden_gpu.rs::plan_matches_measured_vram` confronta il piano con il pool CUDA
sul modello troncato a 4 layer (tutti i pesi caricati, batch fino a 40 con tutti i logit):

| parte | misurato | previsto |
|---|---:|---:|
| pesi caricati | 2470.2 MiB | 2470.1 MiB |
| picco dinamico (KV, stati, workspace, scratch delle op) | 58.8 MiB | 64.6 MiB (con il 10% di riserva del pool) |

Prima di arrotondare ogni buffer come il pool, il piano sottostimava di 4 MiB (dinamico) e di
49 MiB (pesi).

## Piano sul modello intero (IQ3_XXS, 5.8 GiB, 64k, KV q8_0 come proiezione)



Budget VRAM 5939.2 MiB, contesto 65536 token × 1 sequenze, batch 512, KV Q8_0/Q8_0.

Nota: il backend CUDA oggi tiene la KV in f32; i tipi quantizzati sono una proiezione (voce M5 "KV quantizzata").

| Parte | Dove | MiB |
|---|---|---:|
| attention / linear attention | VRAM | 1236.3 |
| lm head | VRAM | 406.0 |
| other | VRAM | 320.0 |
| shared expert | VRAM | 240.3 |
| router | VRAM | 80.0 |
| engram | VRAM | 40.2 |
| norms | VRAM | 2.5 |
| KV + chiavi indexer (65536 token) | VRAM | 760.0 |
| stati DeltaNet + Engram | VRAM | 63.1 |
| attivazioni (batch 512) | VRAM | 120.5 |
| riserva del pool (10%) | VRAM | 94.4 |
| tile SGEMM prefill | VRAM | 64.0 |
| contesto CUDA + margine | VRAM | 650.0 |
| routed experts | RAM | 11548.0 |
| token embedding | RAM | 970.0 |
| engram | disco | 20752.4 |
| MTP (routed experts) | non caricato | 432.0 |
| MTP (attention / linear attention) | non caricato | 19.4 |
| MTP (other) | non caricato | 9.0 |
| MTP (router) | non caricato | 2.0 |
| MTP (shared expert) | non caricato | 1.7 |
| MTP (norms) | non caricato | 0.1 |
| **cache esperti** | VRAM | **1861.9** |

- VRAM senza cache esperti: 4077.3 MiB; RAM: 12518.0 MiB; disco: 20752.4 MiB.
- Cache esperti: ~1650 esperti su 10240 (16.1% dei byte degli esperti, 11548.0 MiB in totale; esperto medio 1.13 MiB).

## Osservazioni

- **Arrotondamento dei pesi residenti:** ogni tensore in VRAM passa dal pool, che arrotonda a
  multipli di 2 MiB.
  - "attention / linear attention" vale 998 MiB di dati e occupa 1236 MiB; "other" 171 → 320;
    "shared expert" 128 → 240.
  - In totale ~0.5 GiB tolti alla cache esperti.
  - Rimedio: un'arena unica per i pesi residenti (prossima voce di M4). Con l'arena la cache
    passerebbe da ~1.86 GiB a ~2.3 GiB, il valore di `docs/budget-decode.it.md`.
- **Chiavi grezze dell'indexer:** il backend CUDA ne teneva una per posizione (320 MiB a 64k,
  inutili). Ora tiene solo il blocco incompleto (≤ kpool chiavi), quindi la KV a 64k q8_0 scende
  da 1080 a 760 MiB.
- **KV in f32:** con la KV f32 di oggi i 64k non stanno in 5.8 GiB (2640 MiB di KV). Il piano lo
  segnala con un errore che elenca le parti più grandi.
