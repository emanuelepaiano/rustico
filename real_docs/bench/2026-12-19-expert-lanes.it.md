# 2026-12-19 — Forma della matvec degli esperti (X2, prima voce): verifica −12%, decode +2%

*Italiano · [English](2026-12-19-expert-lanes.md)*

Arc Pro B60, OpenCL (`--sycl 2`), `Qwen4-35B-A3B-B60-Q4_K`, branch `feature/sycl-verify-rows` (da `feature/sycl-hc-launches`).

## Scoperta
Profilo di un passo di verifica a 8 righe su testo: 40 ms a passo contro 13 a una riga; gli esperti Q4_K (`ids_q4_k sorted`) ne
prendono 15,3 (2,5 a una riga), il Q5_K 12288×2048 4,9, il download di 8 righe di logit 2,8, `output` 2,4, `dn_delta` 2,0. Otto
token toccano ~52 esperti distinti su 64 slot: il passo è limitato dalla banda, ma a soli 164 GB/s (down 2048×512) e 313 GB/s
(up/gate 512×2048). Causa: la regola dei lane per riga: Q4_K / IQ4_XS usano un minimo di 32 lane per riga (tarato su matrici dense
grandi), che sulle righe corte degli esperti (2 blocchi nel down) lascia fermi quasi tutti i lane.

## Modifica
Le forme con indice di esperto (`MV_IDS` e `MV_SORTED`) usano un minimo di 8 lane per riga per ogni tipo; la matvec densa non cambia.
Le due forme condividono la regola, quindi uno slot ha gli stessi bit da solo e in batch.

## Risultati (µs a chiamata a k=8, ordinato; sweep con override `RS_LPR`/`RS_NW`)
| lane × sub-group | up/gate 512×2048 | down 2048×512 |
|--|--:|--:|
| 32×1 (prima) | 99,3 | 188,3 |
| 4×1 | 87,5 | 89,3 |
| 8×1 (scelto) | 78,9 | 96,3 |
| 16×1 | 92,5 | 134,3 |
| 32×2 | 128,3 | 297,2 |

| | prima | dopo |
|--|--:|--:|
| decode tok/s (`--tg 256`) | 71,0–71,5 | 72,5, 72,8 |
| verifica k=2 / 3 / 4 / 8 / 12 ms | 19,9 / 22,9 / 30,9* / 42,7 / 65,1 | 17,4 / 20,9 / 24,2 / 37,6 / 52,9 |

(*k=4 da una prova precedente sullo stesso testo.) Rapporto con una riga a k=8: 3,01× → 2,76×. Il testo greedy di `run` con
`--spec ngram` è uguale al plain (md5 `cdbb77b3…`); `cargo test -p rustico-sycl` e `clippy -D warnings` passano.

## Cosa resta nel passo a 8 righe (ms a passo)
esperti 15 → ~10, Q5_K 12288×2048 4,9 (106 GB/s a 8 righe: la matvec densa fa 8 token per work-group), download dei logit 2,8
(8 × 1 MB su Thunderbolt: un argmax sul dispositivo per il greedy lo toglierebbe), `output` 2,4, `dn_delta` 2,0.
