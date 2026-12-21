# Benchmark CUDA Finale K0–K6 — `rustico` vs `Strata` su RTX 3060 Laptop 6 GB

- **Data:** 2026-12-20
- **Branch:** `feature/cuda-strata-perf` (staccato da `develop` @ `1054a68`, pronto per merge in `develop`)
- **Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`sm_86`, 6 GB VRAM, 30 SMs, 336 GB/s, PCIe H2D pinned 6,0–6,8 GB/s con IOMMU attivo) + Intel Core i7-11800H (8C/16T AVX-512, DDR4 ~23 GB/s)
- **Modello:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (40 layer + `blk.40` MTP `Q4_K`, split 2 Engram Q8_0 20,27 GiB) — formato GGUF standard senza repacking proprietario

## 1. Traiettoria completa K0 → K6 (`rustico` CUDA su RTX 3060 6 GB)

| Metrica | K0 (baseline) | K1 | K2 | K3 | K4 | **K5–K6 (finale)** | Guadagno vs K0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stream_bench` mediana (plain)** | 31,0 tok/s | 45,7 | 46,2–47,5 | 51,5 | 51,4 *(90,5 µs)* | **49,6–51,5 tok/s** (`essay3` **55,1**) | **+60–66%** |
| **`stream_bench` mediana (`--spec mtp --spec-force`)** | *(inutile, −45%)* | — | — | — | — | **56,4–56,5 tok/s** (`essay3` **60,7**, picco **61,0**) | **+82,3%** |
| **Prompt lungo 7,4K (`PROGRESS.md`, RAM calda)** | 253,7 tok/s (28,80 s) | — | **977,7 tok/s** (7,57 s) | — | — | **881,3–977,7 tok/s** (7,57–8,33 s) | **3,47–3,85×** |
| **`pp512@4096` (`rustico bench`)** | 352,2 tok/s | 376,8–422,1 | 487,5 | **726,9–731,0** | 627,0 *(71,3 µs)* | **627–731 tok/s** | **1,78–2,07×** |
| **`tg128@4096` (`rustico bench`)** | 48,1 tok/s | 48,6–50,4 | 49,2 | **55,03** | **54,78** | **54,8–55,0 tok/s** | **+14,4%** |
| **`verify k=1..4` (ms)** | 35,9 / 80,5 / 89,8 / **100,6** | 35,3 / 49,0 / 62,3 / **73,6** | — | 24,8 / 32,0 / 44,0 / **50,5** | 26,0 / 34,2 / 45,6 / **51,1** | **`r = 0,32`** (da `0,90`!) | **−49,2% su `k=4`** |
| **Rollback speculativo** | 26 ms | **0,2 ms** | 0,2 ms | 0,2 ms | 0,2 ms | **0,2 ms** | **−99,2%** |
| **Calibration CPU (`µs/pair`)** | 72,7–90 | 72–85 | 81–90 | **57,8–64,3** | 71,3–90,5 | **62,2–70,6 µs/pair** | **−28..33%** |
| **64k context (`--depth 65536`)** | 182 pp512 | — | — | — | — | **265,7 tok/s pp512**, **5,59 GB** (0 OOM) | **+46% pp512** |

## 2. Confronto finale `rustico` (K6) vs `Strata` (K0, stessa macchina e modello)

| Metrica (RTX 3060 6 GB, PCIe 6,3–6,7 GB/s) | `rustico` K0 | **`rustico` K6** | `Strata` 0.1.77 (K0) | Rapporto `rustico` K6 / Strata |
|---|---:|---:|---:|---:|
| **Decode plain (`stream_bench` mediana / `essay3`)** | 31,0 / 31,1 | **50–51,5 / 55,1** | 64,8 / 67,6 | **79–82%** (era 48%) |
| **Decode MTP (`stream_bench` mediana / `essay3` / picco)** | n/a | **56,5 / 60,7 / 61,0** | 68,5 / 72,1 / 73,0 | **82–84%** (era 45%) |
| **Prompt lungo 7,3–7,4K (RAM calda)** | 253,7 (28,80 s) | **881–978 tok/s** (7,57–8,33 s) | 1.131–1.195 (6,11–6,46 s) | **82–86%** (era 21%) |
| **Tempo di avvio** | ~1,6 s | **1,6–5,6 s** (GGUF diretto) | ~12 s + conversione `.strata` | **2–7× più rapido** |
| **Formato pesi** | GGUF standard | **GGUF standard** (0 file extra) | `.strata` proprietario | ✅ |
| **VRAM picco (`--ctx 8192–16384`)** | 3,54 GB | **5,04–5,18 GB** (58–60 slot/layer) | 5,33–5,34 GB (33–48 slot/layer) | ✅ |
| **Speculative sampling `temp=0,7`** | non supportato | **`code` +13,6% (`49,3 tok/s`), `essay3` `54,0`** | — | ✅ |
| **Identità greedy MTP (`AGENTS.md` §6)** | — | **3/3 MD5 bit-identico** (384 tok, 157 verify) | — | ✅ |

## 3. Valutazione K6.1 — Profilo `nsys` post-K4/K5 & decisione CUDA Graphs (`D-035`)

Profilo `nsys` su `rustico bench --depth 512 --pp 1 --tg 16 --verify 1,4` (`k6_decode.sqlite`):

- **Lanci GPU per token `n=1`**: ridotti da `1.704` (K3) a **`1.466` lanci** (−238 lanci/passo).
- **Anatomia di un passo `n=1` caldo (`pass 7–8`, 16,07–17,13 ms = 58–62 tok/s plain)**:
  - GPU compute effettivo: **11,92–12,30 ms** (`71–74%`);
  - Piccoli gap inter-kernel (`< 50 µs`, overhead driver + CUPTI): **2,44–2,79 ms** (~1,8–2,1 ms netti senza CUPTI);
  - Attesa sincronizzazione/esperti CPU (`>= 50 µs`): **1,71–2,03 ms** (`10–12%`).
- **Decisione (`D-035` chiusa)**: il gap netto eliminabile con un CUDA Graph completo + Hybrid Doorbell (`cuStreamWaitValue32`, indirizzi fissi su tutti i 40 layer, KV paginato dinamico, tabelle puntatori `mmvq_grouped` dinamiche, grafi separati per `M ∈ {1..4}`) ha tetto **~1,2–1,6 ms/passo (~7% plain, ~4–5% MTP)** a fronte di una riscrittura architetturale molto invasiva di `CudaBackend` (analoga a `D-045` su SYCL). Non giustificato al momento; il resto del margine rispetto a Strata su 6 GB (~15%) deriva dal pre-fault completo in RAM all'avvio di Strata (`12 s`) e dal formato compresso `.strata` con Hybrid Doorbell.

## 4. Osservazione aperta (da tracciare)

- Su prompt lungo 7,4K immediatamente dopo l'avvio del server con `0` esperti pre-caricati e OS page cache fredda (dopo che un altro processo ha letto un file GGUF da 15 GB), la prima passata `PrefillRing` ha impiegato `56,8 s` (`other = 50,7 s`, page fault casuali NVMe sui 4 thread `StagerPool`), mentre la seconda passata nello stesso processo (senza hit di prefix cache) ha girato a **`881,3 tok/s` (`8,33 s`)** (e **`977,7 tok/s` / `7,57 s`** a laptop fresco). Un futuro flag/opzione `--pre-fault` (tipo `MADV_WILLNEED` sequenziale all'avvio) eliminerebbe il picco cold-start su NVMe a costo di qualche secondo di caricamento.

## 5. Validazione finale (`feature/cuda-strata-perf`)

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --exclude rustico-sycl --all-targets -- -D warnings`: **PASS (0 warning)**
- `cargo test --workspace --exclude rustico-sycl --release`: **100% PASS** (`rustico-cuda`: `argmax` 2/2, `backend_ops` 14/14, `basic_kernels` 5/5, `device` 4/4, `dn_lazy` 3/3, `moe_route` 1/1, `quant_kernels` 8/8; `rustico-cpu`: 42/42 + `mtp_advance` 1/1; `rustico-engine`: 57/57; `rustico-moe`: 9/9; `rustico-cli`: 40/40; ecc.)
- `RUSTICO_MODELS=$HOME/Modelli cargo test --release -p rustico-cuda --features golden --test golden_full --test golden_gpu -- --ignored --test-threads=1`: **`golden_full` 1/1 PASS**, **`golden_gpu` 6/6 PASS**
- **MD5 greedy MTP vs plain**: **3/3 bit-identico** (`code`, `essay1`, `essay3`, 384 token, 157 verifiche, 39 rollback).
