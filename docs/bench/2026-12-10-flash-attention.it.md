# 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`)

*Italiano · [English](2026-12-10-flash-attention.md)*

Hardware: RTX 3060 Laptop 6 GB (sm_86), CUDA 13.2. Modello Qwen4-35B-A3B IQ3_XXS, KV q8_0.

## Kernel

- `qsa_tile_blocks`: per ogni tile di 32/g token (g = 8 → 4 token) costruisce l'unione ordinata
  dei blocchi (kpool = 4 celle) selezionati da `qsa_select`, con la maschera dei token che li
  selezionano (bit plane in shared memory).
- `qsa_flash_*`: FlashAttention-2 per blocco (KV head, tile): 32 righe di query (token × head del
  gruppo GQA), 64 celle per passo, softmax online, Q·Kᵀ e P·V con `mma.m16n8k16` f16 → f32.
  Una riga K/V viene letta una volta per tile invece che una volta per token. Mascheramento per
  riga: causale + selezione dell'indexer. Solo head_dim 256, batch ≥ 16, sm ≥ 80.
- Toggle: `CudaOptions::flash_attention` (default: attivo salvo `exact_matvec`).

## Correttezza

`flash_attention_matches` (16 head / 2 KV head da 256, sparso top-16 e denso, fino a 4388 celle):
errore massimo 3.7e-4 con cache f32 (prodotti f16), ~6e-3 con cache q8_0 (come il kernel f32).

Golden batch (`RUSTICO_GOLDEN_BATCH=1`, 491 token):

| | top-1 | KL medio |
|---|---|---|
| prima (kernel per token) | 94.7% | 2.13e-2 |
| `qsa_flash` | 93.7% | 2.11e-2 |
| llama.cpp CUDA | 94.7% | 1.92e-2 |

(KL invariato; la differenza di top-1 è di 5 token su 491 in posizioni quasi-pari.)

## Prestazioni

`bench_block_ops_gpu`, sparse_attention con contesto ≥ 512:

| token | prima (µs) | dopo (µs) |
|---|---|---|
| 64 | 2331 | 2046 |
| 512 | 30269 | 15666 |

Profilo nsys del prefill (`--depth 4096 --pp 512`, 4608 token): attenzione 1.76 s → 0.55 s
(`qsa_attend_part_q8_0_q8_0` 720 lanci → `qsa_flash_q8_0_q8_0` 90 lanci); tempo GPU totale nei
kernel 6.8 s → 4.28 s.

`rustico bench --depth 4096 --pp 512 --tg 0 --ctx 8192 --prefill-gpu-min-tokens 32`:
**253.2 → 275.5 tok/s**.
