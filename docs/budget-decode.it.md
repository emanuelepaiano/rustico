# Budget del decode con le misure reali (2026-12-09)

*Italiano · [English](budget-decode.md)*

Ricalcolo del modello di stima di APP.md §10 con le misure di M0:
`docs/bench/hw.it.md` (RAM ~19 GB/s, VRAM 314 GB/s), `docs/bench/baseline-llamacpp.it.md` (llama.cpp,
protocollo termico, profilo Performance) e i pesi reali da `docs/model-qwen4-35b-a3b-tensors.md`.

## 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39)

| Parte | MB/token | Dove |
|-------|---------:|------|
| Esperti routed (8 su 256 per layer) | **378** | RAM (CPU) o cache VRAM |
| Tutto il resto (attention, DeltaNet, indexer, shared, router, hyper-conn., `lm_head`) | **1 914** | VRAM |
| Esperti routed, layer 31–39 | 92.6 (24%) | |
| Esperti routed, layer 34–39 | 62.0 (16%) | |
| Layer MTP (`blk.40`, non usato senza speculative) | 487 | — |

`token_embd` (lookup di una riga) e la tabella Engram (16 righe da 136 B) sono trascurabili.

## 2. Calibrazione su llama.cpp

Modello: `t = G + E · W_cpu + ctx(d)`, con `W_cpu` = MB di esperti calcolati su CPU per token.

| Misura llama.cpp | ms/token |
|------------------|---------:|
| esperti tutti su CPU, @0 | 32.8 |
| 10 layer in VRAM (`-ncmoe 31`), @0 | 26.7 |
| esperti tutti su CPU, @64k | 37.3 |
| 7 layer in VRAM (`-ncmoe 34`), @64k | 33.2 |

Dalle prime due righe (differenza = 92.6 MB spostati su GPU):

- **E = 0.0685 ms/MB → banda effettiva degli esperti su CPU ≈ 14.6 GB/s** (77% dei 19 GB/s misurati).
- Esperti su CPU = 378 × 0.0685 = **25.9 ms (79% del token)**; resto G ≈ 6.9 ms
  (la sola lettura di 1.9 GB a 314 GB/s vale 6.1 ms → overhead/sync ≈ 0.8 ms).
- Costo del contesto a 64k in llama.cpp: **ctx(64k) ≈ 4.5 ms**.

**Verifica:** il modello predice 33.26 ms per `-ncmoe 34 @64k`; misurato **33.22 ms** (errore 0.1%).

## 3. Proiezione per rustico @ 64k

```
t = G + ctx + sync + W_esperti · (1 − hit) / BW_cpu
```

| Parametro | Valore | Motivazione |
|-----------|--------|-------------|
| G | 6.1 ms | 1.9 GB a 314 GB/s (stesso peso di llama.cpp) |
| ctx(64k) | 1.0 ms | sparse attention vera: ~21 MB di KV (2048 token × 10 layer, q8_0) + ~40 MB di chiavi indexer; llama.cpp paga 4.5 ms |
| sync | 1.2 ms | 40 layer × 30 µs (obiettivo M4) |
| BW_cpu | 15–17 GB/s | llama.cpp ottiene 14.6; obiettivo M4 ≥ 80% di 19 GB/s = 15.2; 17 con hugepages e thread tarati |
| VRAM per la cache esperti | ~2.3 GB | 5.8 GB − pesi 1.9 − KV 64k q8_0 0.65 − contesto CUDA 0.35 − workspace 0.3 − margine 0.3 |
| hit (IQ3_XXS) | 25–35% | 2.3 GB = 20% dei byte degli esperti; LFU per esperto > blocchi statici di layer (da misurare: voce M0 "distribuzione accessi") |
| hit (UD-Q4_K_M) | 20–28% | stessa VRAM = ~12% dei byte (esperti ~1.6× più pesanti) |

### Risultato (decode @ 64k, senza speculative)

| Quant | W_esperti | hit | BW_cpu 15 | BW_cpu 16 | BW_cpu 17 |
|-------|----------:|----:|----:|----:|----:|
| IQ3_XXS (locale) | 378 MB | 25% | 36.7 | 38.4 | 40.0 |
| IQ3_XXS (locale) | 378 MB | 35% | 40.5 | 42.2 | **43.9** |
| UD-Q4_K_M | ~610 MB (stima APP.md) | 20% | 24.5 | 25.8 | 27.0 |
| UD-Q4_K_M | ~610 MB | 28% | 26.6 | 28.0 | **29.3** |

Valori in tok/s. Baseline llama.cpp sullo stesso quant IQ3_XXS: **30.1 @64k**.

### Peso di ogni leva (IQ3_XXS, punto medio hit 30%, BW 16 → 24.8 ms, 40.3 tok/s)

| Leva | Guadagno | Note |
|------|---------:|------|
| Cache esperti per frequenza (2.3 GB) vs nessuna | −7.1 ms | la leva più grande |
| Sparse attention vera vs llama.cpp | −3.5 ms | |
| Kernel CPU più efficienti (14.6 → 16 GB/s) | −1.6 ms | |
| Hugepages / tuning (16 → 17 GB/s) | −1.0 ms | |

## 4. Conclusioni

1. Il decode è **legato alla banda RAM** (79% del tempo in llama.cpp). Il modello di APP.md §10
   assumeva 30–35 GB/s effettivi: sono **~15**. Questo dimezza i tetti di APP.md (43–52 tok/s).
2. **Quant locale IQ3_XXS:** rustico può arrivare a **~37–44 tok/s @ 64k senza speculative**,
   cioè +25–45% su llama.cpp. O9 (≥ 40) è raggiungibile solo nella metà alta delle ipotesi;
   con MTP (+15–30%, APP.md D-006) diventa realistico.
3. **UD-Q4_K_M:** **~25–29 tok/s @ 64k senza speculative**, ~29–37 con MTP. **O9 non è
   raggiungibile** con questa RAM e questo quant; il minimo di M4/M5 (≥ 35 senza speculative) nemmeno.
4. Il riferimento per M4 va espresso come **rapporto su llama.cpp sullo stesso quant** (obiettivo
   ≥ +25%), non in tok/s assoluti fissati prima delle misure.
5. Incertezza maggiore: l'hit rate della cache esperti. Va misurato (distribuzione degli accessi agli
   esperti su un corpus) prima di fissare i target.
6. La termica (fino a −55% a regime in Balanced) va considerata nel decode sostenuto.

## 5. Aggiornamento: hit rate misurato (stesso giorno)

La misura della distribuzione degli accessi (`docs/bench/expert-access.it.md`) dà, con 2.3 GiB di cache
e politica LFU con decadimento, un hit rate in byte del **78–84%** (non 25–35%), con 6–7.5 MB/token di
upload PCIe asincrono (~1.1 ms). Con questo valore la parte CPU non domina più:

```
t = G (6.1) + ctx (1.0) + sync (1.2–2.5) + max(CPU, GPU esperti in cache)
CPU   = 378 MB × (0.16–0.22) / 16 GB/s = 3.8–5.2 ms
GPU   = 378 MB × 0.8 / 314 GB/s       ≈ 1.0 ms (in parallelo alla CPU)
```

| Quant | hit (2.3 GiB) | t (ms) | tetto teorico (tok/s) |
|-------|--------------:|-------:|----------------------:|
| GSQ-RCO-IQ3_XXS | 78–84% | 12.1–14.8 | **68–83** |
| UD-Q4_K_M (stima: 2.3 GiB ≈ 12.6% dei byte → hit ~66–74%) | 66–74% | 18.2–22.6 | **44–55** |

Conseguenze:
- Il tetto teorico sale molto sopra O9; i margini ora servono a coprire inefficienze reali
  (sincronizzazioni, kernel, termica) che il modello non vede. **O9 (40 tok/s) è raggiungibile anche
  senza speculative** se la cache LFU funziona come in simulazione.
- **Il collo di bottiglia diventa la GPU**: i pesi fissi (1.9 GB, in parte BF16 in questo quant)
  valgono ~6 ms, circa metà del token. Kernel matvec GPU efficienti e CUDA graphs diventano prioritari.
- Le sincronizzazioni CPU↔GPU per layer (40 per token) pesano quanto la parte CPU: l'obiettivo
  < 30 µs per layer di M4 è importante.
- Anche **UD-Q4_K_M** rientrerebbe sopra 40 tok/s (stima più incerta): la motivazione di D-013 va
  rivalutata.

## 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M

Dall'header di UD-Q4_K_M (`docs/model-qwen4-35b-a3b.it.md`, sezione "Confronto"): esperti 630 MB/token,
pesi in VRAM 2.56 GB (G = 8.2 ms), cache esperti ~1.6 GiB = 8.7% dei byte. La stessa frazione di
byte in GSQ-RCO (~1.0 GiB) dà in simulazione 57–66% di hit con LFU-decay.

| Quant | G (ms) | hit | CPU (ms) | t (ms) | tetto teorico @64k (tok/s) |
|-------|-------:|----:|---------:|-------:|---------------------------:|
| GSQ-RCO-IQ3_XXS | 6.1 | 78–84% | 3.8–5.2 | 12.1–14.8 | **68–83** |
| UD-Q4_K_M | 8.2 | 57–66% | 13.4–16.9 | 23.7–28.6 | **35–42** |

(ctx 1.0 ms, sync 1.2–2.5 ms, BW_cpu 16 GB/s.)

- UD-Q4_K_M ha esperti a ~5.0 bpw contro ~3.0 di GSQ-RCO: qualità quasi certamente migliore, ma
  costa il doppio del tempo per token. Il suo tetto teorico è appena intorno a O9: con le
  inefficienze reali (fattore 1.3–1.5 tipico) resterebbe sotto 40 tok/s senza speculative.
- GSQ-RCO ha un margine di ~1.7–2× su O9.
- **Esito:** D-013 confermata per la velocità (O9 su GSQ-RCO). UD-Q4_K_M resta il quant "di qualità"
  con target relativo (≥ +25% su llama.cpp sullo stesso quant). La scelta definitiva dipende dalla
  **qualità**, che non è stata misurata: confronto KL/perplexity GSQ-RCO vs UD-Q4_K_M vs Q8_0 con
  l'harness golden di M2.
