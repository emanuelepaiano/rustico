# 2026-12-18 — Calibrazione CPU all'avvio: cosa decide, come si muove e cosa fa alle prove A/B (RTX 3060 Laptop 6 GB)

*Italiano · [English](2026-12-18-calibration.md)*

Revisione delle voci del piano CUDA. `rustico serve`/`bench` misurano all'avvio gli esperti su CPU (µs per coppia
esperto-token, `time_decode`) e l'upload da memoria pinned. Dal rapporto ricavano `prefill_gpu_min_tokens` (da quanti
token una passata carica i suoi esperti mancanti) e la ripartizione di C2 (quali esperti di una passata prende la
CPU). i7-11800H, governor `powersave`, Qwen4-35B-A3B IQ3_XXS, `--cpu-threads 6`.

## Come si muove la misura

| condizione | misura vecchia (migliore di 2, stessi 8 esperti) | misura nuova (mediana, dalla RAM, ≥ 50 ms) | decode tok/s |
|--|--|--|--|
| macchina scarica, 6 avvii | 60–81 µs | 69–91 µs (soglia 31–53 token) | 26–28 |
| 4 thread occupati | 117 | 132 | 22 |
| 8 thread occupati | 136 | 154 | 18–20 |
| server delle prove C5 (carico ignoto) | 236–590 (soglia 2) | – | ~20 |

La misura nuova legge gli esperti dalla RAM come un decode (un insieme di `4 · n_used` esperti per layer campione,
~120 MiB, sopra i 24 MiB di L3) e prende la mediana di ≥ 50 ms di passi; la vecchia misurava 8 esperti che restavano
in cache. La nuova è più vicina al costo vero di una coppia e segue il carico. **Non** è molto più stabile a macchina
scarica: lì la dispersione è della macchina (governor, turbo), non del metodo.

## La decisione che prende conta?

`bench --pp 128 --tg 16 --verify 2,4 --verify-text`, soglia 2 (tutto ciò che ha più righe va in upload) contro 64 (CPU):

| | scarica (2 ripetizioni) | 8 thread occupati (2 ripetizioni) |
|--|--|--|
| verifica k=2, ms | 60,7 / 61,3 contro 58,1 / 59,8 | 168 / 114 contro 128 / 125 |
| verifica k=4, ms | 98,1 / 98,8 contro 95,0 / 98,8 | 160 / 165 contro 235 / 233 |
| pp128 tok/s | 200 / 197 contro 201 / 195 | 115 / 93 contro 96 / 110 |

A macchina scarica la soglia non conta (la ripartizione di C2 manda comunque alla CPU gli esperti con pochi token);
sotto carico l'upload è il percorso più veloce (k=4: −30%), come dice il modello di costo. Le scelte della
calibrazione sono quindi giuste per la velocità. Il guadagno di C2 resta con la misura nuova: pp128 126,0 contro
88,4 tok/s senza la quota, pp512 265,5 contro 243,8.

## Cosa fa alle misure

La scelta si fa una volta all'avvio, da una misura rumorosa, quindi due server possono seguire percorsi diversi, e i
percorsi arrotondano in modo diverso. Con i percorsi fissati (`--prefill-gpu-min-tokens 64 --no-prefill-cpu-share
--cpu-threads 6`) due server hanno dato testo greedy **identico** su `spec_check.py`; con anche `--expert-cache 0`,
`--spec mtp --spec-force` è identico al decode semplice (la nota di C5 diceva che l'identità non si poteva
verificare: corretta lì). Con la cache esperti accesa la speculazione cambia comunque il testo: lo stesso esperto
arrotonda diversamente su GPU e su CPU, e la speculazione cambia quali esperti sono in cache e quando.

Le prove di C5 sono state fatte tutte a 236–590 µs per coppia: con la macchina molto carica (altro lavoro delle
sessioni), quindi i loro numeri assoluti dicono poco; rimisurato a freddo, la decisione (niente MTP sui 6 GB) resta.

## Modifica e regole

- `time_decode` (rustico-cpu): insieme di esperti dalla RAM, mediana di ≥ 50 ms di passi (al più 256). Test della
  mediana; `host_bytes_and_calibration` controlla un tempo finito.
- `docs/piano-cuda.md`, verifiche 4 e 5: negli A/B e nei controlli di identità fissare i percorsi calibrati e
  annotare la riga `calibration:` di ogni avvio.
- Non fatto: seguire il carico durante l'uso (renderebbe l'output di un server dipendente dai tempi); una decisione
  fissa rinuncerebbe al −30% misurato sotto carico.
