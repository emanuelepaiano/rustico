# 2026-12-10 — Scheduler e server: decode con più sequenze

*Italiano · [English](2026-12-10-scheduler.md)*

Macchina di riferimento (RTX 3060 Laptop 6 GB, DDR4-2933), GSQ-RCO-IQ3_XXS, budget 5.8G,
`--ctx 8192`, KV q8_0 in VRAM, greedy (`--temp 0`), **cache esperti fredda** (nessun
`--expert-stats`): i numeri assoluti sono sotto quelli dei bench a regime (≈ 40 tok/s).

## `rustico run` (128 token)

| Caso | Decode |
|------|--------|
| 1 prompt, prima esecuzione | 27.14 tok/s |
| 1 prompt, seconda esecuzione | 26.75 tok/s |
| 2 prompt, `--parallel 2` (passi intercalati) | 13.36 + 10.07 tok/s per richiesta, **20.83 tok/s** in totale |
| 2 prompt prima della correzione della calibrazione (soglia GPU = 1 token) | 7.4 tok/s, 0% hit della cache esperti |

- Gli id generati in parallelo sono **identici** a quelli di ciascun prompt da solo (40 e 128 token).
- In parallelo il totale scende sotto il singolo: ogni passo fa un forward per sequenza, gli
  esperti di due sequenze diverse si contendono la cache (sotto-voce b di M5: batch
  multi-sequenza nello stesso forward).
- Calibrazione: `time_decode` sceglieva esperti diversi a ogni ripetizione; con la page cache
  fredda misurava il disco, il costo CPU per coppia risultava enorme e la soglia
  `prefill_gpu_min_tokens` scendeva a 1 (ogni token di decode caricava gli esperti via PCIe senza
  passare dalla cache). Ora la ripetizione di riscaldamento usa gli stessi esperti e la soglia è
  almeno 2.

## `rustico serve` (`--ctx 16384 --parallel 2`, curl)

| Richiesta | Risultato |
|-----------|-----------|
| `/v1/completions`, 40 token | 20.95 tok/s (cache fredda), testo uguale a `rustico run` |
| stessa, `stop: ["Italy"]` | 13 token, `finish_reason: stop`, testo prima della stop string |
| 2 richieste concorrenti da 64 token | 12.4 e 12.8 tok/s |
| chat in streaming (SSE) | chunk OpenAI, ultimo con `finish_reason` + `timings`, poi `usage` e `[DONE]` |
| client disconnesso a metà stream (`curl --max-time 2`, `head -c`) | richiesta cancellata (2 cancellate a fine sessione) |
| prompt = prompt precedente + risposta + testo nuovo | `cache_n` 16: solo 6 token valutati |

A fine sessione: 8 richieste servite, 2 cancellate, 120 token di prompt (16 dalla cache dello
slot), 261 generati; hit della cache esperti 63.3%.
