# 2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K)

*Italiano · [English](2026-12-10-cpu-experts.md)*

Macchina: i7-11800H, DDR4 a canale singolo (~19–20 GB/s, `hw.it.md`). Profilo energetico Balanced,
governor `powersave`; CPU a **83–96 °C** durante le misure (throttling: i numeri assoluti variano
del ±15% tra run consecutivi).

## Kernel su un thread, righe in cache (`cargo test -p rustico-cpu --release --lib kernel_throughput -- --ignored --nocapture`)

Righe di 2048 valori (8 super-blocchi), 256 righe, 200 ripetizioni.

| tipo | scalare | AVX2 |
|---|---:|---:|
| IQ2_XXS | 0.46 GB/s (1140 ns/riga) | 2.36 GB/s (224 ns/riga) |
| IQ2_XS | 0.38 GB/s (1556 ns/riga) | 2.35 GB/s (252 ns/riga) |
| IQ2_S | 0.47 GB/s (1382 ns/riga) | 3.54 GB/s (185 ns/riga) |
| IQ3_XXS | 0.63 GB/s (1248 ns/riga) | 2.95 GB/s (266 ns/riga) |
| IQ3_S | 0.61 GB/s (1432 ns/riga) | 4.30 GB/s (205 ns/riga) |
| IQ1_M | 0.33 GB/s (1371 ns/riga) | 0.37 GB/s (1202 ns/riga) |
| Q4_K | 1.85 GB/s (623 ns/riga) | 8.87 GB/s (130 ns/riga) |

AVX2 è bit-identico allo scalare (stesse somme intere, stesse operazioni float: test
`avx2_is_bit_identical_to_scalar`). Il gather AVX2 delle righe di griglia (`vpgatherdd/dq`) al posto
degli insert scalari ha portato IQ3_S da 2.3 a 4.3–5.9 GB/s.

## Decode con tutti gli esperti mancati (`rustico bench-experts`)

8 esperti casuali per layer su 12 layer (4–15), un token, 48 token per misura. GB/s = byte di
esperti letti / tempo.

### Thread (pinnati, un core fisico ciascuno, mmap)

| thread | GB/s | ms/token (12 layer) |
|---:|---:|---:|
| 4 | 7.0 | 15.30 |
| 6 | 9.3 | 11.51 |
| 7 | 9.7 | 10.95 |
| 8 | 9.4 | 11.40 |
| 8 | 8.5 | 12.58 |

Senza pinning (con gli hyperthread):

| thread | GB/s | ms/token |
|---:|---:|---:|
| 8 | 7.0 | 15.23 |
| 12 | 9.2 | 11.63 |
| 16 | 6.4 | 16.76 |

### Pagine: mmap del GGUF, copia con THP, copia con pagine da 4 KiB (run alternati)

| pages | threads | GB/s | ms/token (12 layers) |
|---|---:|---:|---:|
| mmap | 8 | 6.8 | 15.74 |
| mmap | 6 | 7.5 | 14.13 |
| mmap | 8 | 9.4 | 11.32 |
| huge | 8 | 9.4 | 11.34 |
| huge | 6 | 7.5 | 14.30 |
| huge | 8 | 9.3 | 11.49 |
| mmap | 8 | 9.1 | 11.67 |
| mmap | 6 | 7.2 | 14.77 |
| mmap | 8 | 9.1 | 11.69 |
| huge | 8 | 9.2 | 11.58 |
| huge | 6 | 7.2 | 14.78 |
| huge | 8 | 8.8 | 12.13 |
| small | 8 | 9.2 | 11.55 |
| small | 6 | 7.1 | 14.94 |
| small | 8 | 8.3 | 12.91 |

### Esperti in cache (stessi 8 esperti, layer 20 IQ3_S; misura il calcolo, non la RAM)

| thread | GB/s |
|---:|---:|
| 1 | 3.3 |
| 4 | 7.9 |
| 8 | 13.8 |

## Conclusioni

- **Calcolo, non banda:** con gli esperti in cache il kernel va come con gli esperti in RAM (layer 0
  IQ1_M: 8.6 contro 8.2 GB/s a 8 thread). I tipi IQ di questo modello (griglie + segni) costano
  ~25 cicli ogni 32 pesi; a 8 core la frequenza all-core del portatile caldo li tiene a 9–10 GB/s,
  cioè il **~50% della banda RAM** misurata. L'obiettivo dell'80% non è raggiunto con AVX2.
  Riferimento: llama.cpp con gli esperti tutti su CPU fa ~26–30 tok/s × 378 MB ≈ 10–11 GB/s
  (CPU fredda, profilo Performance), quindi siamo allo stesso livello.
- **Hugepages:** nessuna differenza misurabile (mmap 9.1–9.4, THP 8.8–9.4, 4 KiB 8.3–9.2 GB/s a 8
  thread): con un kernel limitato dal calcolo i TLB miss non contano. Default: mmap (zero copie,
  nessuna RAM in più); copia con THP disponibile come opzione (`HostOptions::hugepages`).
- **Thread:** 7–8 core fisici pinnati sono il massimo; gli hyperthread peggiorano (16 thread: 6.4
  GB/s). La calibrazione all'avvio (`calibrate_threads`) sceglie il minimo numero di thread entro il
  5% del migliore.
- **Prefetch software** della riga successiva (2 o 8 righe avanti): nessun guadagno (6.5–7.3 GB/s
  contro 7.1–7.3 senza), coerente con il limite di calcolo; resta a 2 righe.
- **Leve rimaste** (Problemi noti): AVX-512 VNNI + VBMI (presenti su questa CPU: `vpdpbusd` unisce
  maddubs + madd, `vpermb` sostituisce i gather delle griglie, 64 pesi per istruzione); IQ1_M è
  ancora lento (0.4 GB/s: indici calcolati in scalare), pesa solo sul layer 0.
