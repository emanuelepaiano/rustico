# 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci

*Italiano · [English](2026-12-10-decode-sync.md)*

RTX 3060 Laptop (sm_86), CUDA 13.2, i7-11800H. Qwen4-35B-A3B IQ3_XXS,
`rustico bench --depth 0 --pp 8 --tg 128 --ctx 4096 --cpu-threads 8 --prefill-gpu-min-tokens 43`.

## Dove va il tempo (nsys, 136 forward)

- Decode 33.4–34.2 tok/s (~29.7 ms/token); tempo GPU nei kernel 2.16 s (~15.9 ms/token).
- `cuLaunchKernel`: 219 489 lanci (~1600 per token), 3.0 µs di API ciascuno = 4.8 ms/token di
  CPU, in gran parte sovrapposti all'esecuzione.
- `cuMemcpyDtoHAsync`: 10 448 letture (logit del router e token per gli esperti CPU), 146 µs
  medi: è l'**attesa del lavoro GPU** già accodato, non il costo della copia.
- MoE host: "router wait" 1.46 s su 5160 chiamate (283 µs per layer = attesa del GPU), esperti CPU
  1.20 s, resto 0.62 s.

## Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove)

| metodo | µs |
|---|---|
| copia bloccante (`cuMemcpyDtoHAsync` + sync, 1 KB) | **9.5** |
| copia in memoria host mappata + kernel che alza un flag + spin dell'host | 21.6 |

La sincronizzazione per layer è già sotto i 30 µs del criterio con la copia bloccante (il driver
fa già spin sulle copie piccole); lo spin su memoria mappata costa un lancio in più e la
visibilità di sistema del flag. Il router resta sulla copia bloccante; `hostio::Readback` resta
come strumento di misura (`CudaBackend::bench_readback`).

## Upload piccoli via ring pinned (`hostio::UploadRing`)

Tabelle di routing, posizioni e uscite degli esperti CPU passano da un ring page-locked (4
segmenti da 1 MiB) con copie asincrone, invece di copie da memoria paginabile (staging del
driver). A/B con la HEAD (due run alternati): 33.41 / 34.19 contro 33.78 / 32.82 tok/s —
**nessuna differenza misurabile** (le 19 130 `cuMemcpyHtoDAsync` medie 19 µs sono dominate dai
2758 upload di esperti, 3 GB, sul loro stream).

## Non fatto: CUDA graphs

Il decode ha un round trip host per ogni layer MoE (routing sull'host, esperti mancati su CPU):
un grafo potrebbe coprire solo i segmenti tra due sincronizzazioni (~40 lanci), con indirizzi
fissi — richiede prima che tutti gli scratch del decode vengano da workspace pre-allocati invece
che dal pool. Il guadagno massimo stimato è la parte non sovrapposta dei 4.8 ms/token di API di
lancio. Rimandato (vedi PROGRESS, D-035).
