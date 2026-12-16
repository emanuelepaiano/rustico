# 2026-12-16 — Workspace del decode: quanto costa il pool per token

*Italiano · [English](2026-12-16-decode-workspace.md)*

RTX 3060 Laptop (sm_86), CUDA 13.2. Qwen4-35B-A3B IQ3_XXS,
`rustico bench --depth 0 --pp 8 --tg 128 --ctx 4096 --cpu-threads 8 --prefill-gpu-min-tokens 43`,
page cache calda.

## Baseline di oggi

| run | tg tok/s |
|---|---|
| 1 | 26.7 |
| 2 | 25.8 |
| 3 (con il contatore del pool) | 28.4 |

Più bassa dei 33.4–34.2 di `2026-12-10-decode-sync.md` con lo stesso comando; la causa non è stata
indagata (stato termico non registrato). A page cache fredda lo stesso run dà 12.1 tok/s (esperti
letti dal disco): non è una baseline.

## Allocazioni di scratch nel decode

- `rustico bench` ora stampa i contatori del pool: **149 799 hit, 7 553 miss** (i miss sono il
  caricamento dei pesi). Su ~136 forward sono **~1100 allocazioni dal pool per token**, tutte servite
  dalla cache.
- `cargo test --release -p rustico-cuda --test pool_cost -- --ignored --nocapture`: alloc + drop
  di un blocco in cache = **126 ns**.
- Costo per token: 1100 × 126 ns ≈ **0.14 ms su ~35 ms (0.4%)**.

## Verdetto

I workspace pre-allocati toglierebbero al massimo ~0.14 ms/token di tempo host: sotto il rumore
dei run (±1.5 tok/s ≈ ±2 ms). Non fatti (D-041). L'unico motivo rimasto per averli sono gli indirizzi
fissi dei CUDA graphs, il cui tetto sono i 4.8 ms di API di lancio di `2026-12-10-decode-sync.md`,
in gran parte sovrapposti alla GPU.
