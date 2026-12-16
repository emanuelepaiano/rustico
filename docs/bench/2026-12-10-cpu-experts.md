# 2026-12-10 — Expert CPU kernels (AVX2, Q8_K)

*[Italiano](2026-12-10-cpu-experts.it.md) · English*

Machine: i7-11800H, single-channel DDR4 (~19–20 GB/s, `hw.md`). Balanced power profile,
`powersave` governor; CPU at **83–96 °C** during measurements (throttling: absolute numbers vary
by ±15% between consecutive runs).

## Kernels on one thread, rows in cache (`cargo test -p rustico-cpu --release --lib kernel_throughput -- --ignored --nocapture`)

Rows of 2048 values (8 super-blocks), 256 rows, 200 repetitions.

| type | scalar | AVX2 |
|---|---:|---:|
| IQ2_XXS | 0.46 GB/s (1140 ns/row) | 2.36 GB/s (224 ns/row) |
| IQ2_XS | 0.38 GB/s (1556 ns/row) | 2.35 GB/s (252 ns/row) |
| IQ2_S | 0.47 GB/s (1382 ns/row) | 3.54 GB/s (185 ns/row) |
| IQ3_XXS | 0.63 GB/s (1248 ns/row) | 2.95 GB/s (266 ns/row) |
| IQ3_S | 0.61 GB/s (1432 ns/row) | 4.30 GB/s (205 ns/row) |
| IQ1_M | 0.33 GB/s (1371 ns/row) | 0.37 GB/s (1202 ns/row) |
| Q4_K | 1.85 GB/s (623 ns/row) | 8.87 GB/s (130 ns/row) |

AVX2 is bit-identical to scalar (same integer sums, same float operations: test
`avx2_is_bit_identical_to_scalar`). The AVX2 gather of grid rows (`vpgatherdd/dq`) in place of
scalar inserts took IQ3_S from 2.3 to 4.3–5.9 GB/s.

## Decode with all experts missed (`rustico bench-experts`)

8 random experts per layer over 12 layers (4–15), one token, 48 tokens per measurement. GB/s = expert
bytes read / time.

### Threads (pinned, one physical core each, mmap)

| threads | GB/s | ms/token (12 layers) |
|---:|---:|---:|
| 4 | 7.0 | 15.30 |
| 6 | 9.3 | 11.51 |
| 7 | 9.7 | 10.95 |
| 8 | 9.4 | 11.40 |
| 8 | 8.5 | 12.58 |

Without pinning (with hyperthreads):

| threads | GB/s | ms/token |
|---:|---:|---:|
| 8 | 7.0 | 15.23 |
| 12 | 9.2 | 11.63 |
| 16 | 6.4 | 16.76 |

### Pages: GGUF mmap, copy with THP, copy with 4 KiB pages (alternating runs)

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

### Cached experts (the same 8 experts, layer 20 IQ3_S; measures compute, not RAM)

| threads | GB/s |
|---:|---:|
| 1 | 3.3 |
| 4 | 7.9 |
| 8 | 13.8 |

## Conclusions

- **Compute, not bandwidth:** with the experts in cache the kernel runs as fast as with the experts in RAM (layer 0
  IQ1_M: 8.6 versus 8.2 GB/s at 8 threads). The IQ types in this model (grids + signs) cost
  ~25 cycles per 32 weights; at 8 cores the hot laptop's all-core frequency keeps them at 9–10 GB/s,
  i.e. **~50% of the measured RAM bandwidth**. The 80% target is not reached with AVX2.
  Reference: llama.cpp with all experts on CPU does ~26–30 tok/s × 378 MB ≈ 10–11 GB/s
  (cold CPU, Performance profile), so we are at the same level.
- **Hugepages:** no measurable difference (mmap 9.1–9.4, THP 8.8–9.4, 4 KiB 8.3–9.2 GB/s at 8
  threads): with a compute-bound kernel TLB misses do not matter. Default: mmap (zero copies,
  no extra RAM); copy with THP available as an option (`HostOptions::hugepages`).
- **Threads:** 7–8 pinned physical cores are the maximum; hyperthreads make it worse (16 threads: 6.4
  GB/s). The startup calibration (`calibrate_threads`) picks the minimum number of threads within
  5% of the best.
- **Software prefetch** of the next row (2 or 8 rows ahead): no gain (6.5–7.3 GB/s
  against 7.1–7.3 without), consistent with the compute limit; it stays at 2 rows.
- **Remaining levers** (Known issues): AVX-512 VNNI + VBMI (present on this CPU: `vpdpbusd` merges
  maddubs + madd, `vpermb` replaces the grid gathers, 64 weights per instruction); IQ1_M is
  still slow (0.4 GB/s: indices computed in scalar), it only weighs on layer 0.
