# 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k

*Italiano · [English](2026-12-10-long-context.md)*

Macchina di riferimento, GSQ-RCO-IQ3_XXS, budget 5.8G, KV q8_0 in VRAM, `--ctx 66560`,
CPU in performance, **ventole in automatico** (non al massimo: GPU fino a 87 °C).

## Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`)

Pagliaio: WikiText-2 (corpus della perplexity) tagliato alla dimensione in token; la frase
"The secret passphrase for the archive is violet-otter-4721." inserita a capo alla profondità
indicata; domanda in chat (`enable_thinking: false`, greedy, 24 token al massimo).

| contesto | profondità | token del prompt | trovata | prefill tok/s | decode tok/s | tempo s | picco VRAM MiB |
|--:|--:|--:|:-:|--:|--:|--:|--:|
| 16384 | 10% | 16245 | sì | 144.7 | 19.4 | 112.8 | 3872 |
| 16384 | 50% | 16246 | sì | 148.3 | 21.2 | 110.1 | 4256 |
| 16384 | 90% | 16245 | sì | 151.2 | 24.5 | 107.8 | 4672 |
| 32768 | 10% | 32629 | sì | 152.1 | 25.8 | 214.9 | 5024 |
| 32768 | 50% | 32630 | sì | 153.9 | 33.0 | 212.4 | 5248 |
| 32768 | 90% | 32629 | sì | 154.0 | 34.3 | 212.2 | 5312 |
| 65536 | 10% | 65397 | sì | 149.2 | 31.9 | 438.8 | 5312 |
| 65536 | 50% | 65397 | sì | 149.9 | 35.1 | 436.6 | 5344 |
| 65536 | 90% | 65397 | sì | 150.6 | 33.2 | 434.7 | 5376 |

**9 su 9**, nessun OOM: il test di 64k è anche il test di stress (picco 5.38 GB su 6 GB, cache
esperti del piano 2.12 GB; vedi D-032 per il requisito di 2.5 GB). Nell'intera serie
(10 richieste, 344 725 token di prompt) il decode a 64k resta 31.9–35.1 tok/s con la cache esperti
riempita dal prefill di testo vero (hit 25.6% complessivo, prefill incluso).

## `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`

Token casuali (come llama-bench), calibrazione 88.4 µs per coppia, soglia GPU 37 token.

| profondità | pp tok/s | tg tok/s | riempimento s | picco pool GB | VRAM usata GB |
|--:|--:|--:|--:|--:|--:|
| 4096 | 227.8 | 34.30 | 21.4 | 5.26 | 5.57 |
| 16384 | 213.2 | 38.00 | 75.8 | 5.34 | 5.67 |
| 32768 | 206.3 | 37.82 | 154.9 | 5.36 | 5.67 |
| 65536 | 181.8 | **37.53** | 325.0 | 5.36 | 5.67 |

- Decode a 64k ≥ 35 tok/s anche con le ventole in automatico (GPU a 82 °C, 1935 MHz a fine
  run). A 4k il decode è più basso perché la cache esperti è ancora fredda (prima riga della
  serie).
- Prefill 181.8 tok/s a 64k (llama.cpp 433 nelle stesse condizioni, M4): resta la voce MMQ.
