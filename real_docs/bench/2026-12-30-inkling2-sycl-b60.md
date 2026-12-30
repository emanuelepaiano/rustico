# Benchmark Inkling-2-Mini (`inkling2_loop`) su Intel Arc Pro B60 (SYCL) — 2026-12-30

- **Hardware**: Intel Arc Pro B60 24 GB (eGPU Thunderbolt), i7-11800H, 38 GB RAM
- **Modello**: `/home/lele/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-B60-Q4_0.gguf` (`13.80 GiB`, convertito da `ggml-org/Inkling-2-Mini-Q8_0.gguf` via `rustico requant --preset b60-q4_0`; 24 layer fisici / 48 slot looped × 3 passate, 2304 embd, 128 esperti / 8 attivi, `ctx 4096`)

## Progressione su Level Zero (`--sycl 0`)

| Versione | Caricamento | `pp` (tok/s) | `tg` `bench` (tok/s) | `tg` `run --temp 0` (tok/s) | Output greedy |
|---|---:|---:|---:|---:|---|
| Motore universale iniziale (`63e4758`) | 11.6 s | 11.15 | — | 8.38 | riferimento |
| + Batching `DeviceScratch` (`7c4ad95`) | 10.5 s | 16.05 | — | 12.34 | bit-identico |
| + Fused SYCL SiTU MoE (`155304e`) | 8.7 s | 23.85 (`pp128`) | 16.41 (`tg64`) | 15.86 | bit-identico |
| + Packed single-download (`be6a3de`) | 7.2 s | 27.02 (`pp128`) | 17.38 (`tg64`) | 18.41 | bit-identico |
| **+ Backend SYCL 100% GPU-residente (`SyclInkling2`)** | **6.6 s** | **154.92 (`pp512`)** | **42.13 (`tg128`)** | **46.10 (picco 48.18)** | **bit-identico** |

## Confronto runtime SYCL (`--pp 512 --tg 128 --ctx 4096`)

- **Level Zero (`--sycl 0`)**: `pp512 = 154.92 tok/s`, `tg128 = 42.13 tok/s` (`run --temp 0`: `46.10 tok/s`)
- **OpenCL (`--sycl 2`)**: `pp512 = 60.78 tok/s`, `tg128 = 37.61 tok/s`
