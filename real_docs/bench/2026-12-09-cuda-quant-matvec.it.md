# 2026-12-09 — matvec quantizzato e matmul (dequant + SGEMM) su CUDA

*Italiano · [English](2026-12-09-cuda-quant-matvec.md)*

- Hardware: RTX 3060 Laptop 6 GB (sm_86, 30 SM), driver di sistema, CUDA 13 (cuBLAS 13).
- Comando: `cargo test --release -p rustico-cuda --test quant_kernels bench -- --ignored --nocapture`
- Kernel: `crates/rustico-cuda/kernels/quant.cu` (`matvec_*`: un warp per riga, x in shared
  memory con padding anti-bank-conflict, fino a 8 token per lettura dei pesi); per n > 16 token
  `quant::matmul` dequantizza tile di 64 MiB a f32 e usa cuBLAS SGEMM.
- Matrici costruite ripetendo i blocchi finiti delle fixture `tests/golden/dequant/` (il tipo di
  dato determina la velocità di dequantizzazione, non i valori).
- "weight GB/s" = byte dei pesi letti / tempo (una lettura per chunk di 8 token); GFLOP/s = 2·r·c·n / tempo.

| type | shape | tokens | µs | weight GB/s | GFLOP/s |
|---|---|---:|---:|---:|---:|
| Q4_K | 2048→12288 | 1 | 125.5 | 113 | 401 |
| Q4_K | 2048→12288 | 8 | 504.5 | 28 | 798 |
| Q4_K | 2048→12288 | 512 | 6566.3 | 2 | 3925 |
| Q5_K | 2048→12288 | 1 | 162.6 | 106 | 310 |
| Q5_K | 2048→12288 | 8 | 568.2 | 30 | 709 |
| Q5_K | 2048→12288 | 512 | 6036.9 | 3 | 4269 |
| IQ4_XS | 2048→12288 | 1 | 125.1 | 107 | 402 |
| IQ4_XS | 2048→12288 | 8 | 482.5 | 28 | 834 |
| IQ4_XS | 2048→12288 | 512 | 6096.8 | 2 | 4227 |
| Q6_K | 4096→2048 | 1 | 151.0 | 46 | 111 |
| Q6_K | 4096→2048 | 8 | 646.9 | 11 | 207 |
| Q6_K | 4096→2048 | 512 | 1962.2 | 4 | 4378 |
| Q8_0 | 2048→512 | 1 | 9.9 | 112 | 211 |
| Q8_0 | 2048→512 | 8 | 28.6 | 39 | 587 |
| Q8_0 | 2048→512 | 512 | 255.0 | 4 | 4211 |
| IQ3_XXS | 2048→512 | 1 | 9.5 | 42 | 222 |
| IQ3_XXS | 2048→512 | 8 | 29.1 | 14 | 577 |
| IQ3_XXS | 2048→512 | 512 | 257.8 | 2 | 4164 |
| IQ2_XXS | 2048→512 | 1 | 9.2 | 29 | 228 |
| IQ2_XXS | 2048→512 | 8 | 29.2 | 9 | 575 |
| IQ2_XXS | 2048→512 | 512 | 259.3 | 1 | 4141 |
| IQ3_S | 2048→512 | 1 | 9.3 | 48 | 225 |
| IQ3_S | 2048→512 | 8 | 29.7 | 15 | 565 |
| IQ3_S | 2048→512 | 512 | 244.7 | 2 | 4387 |
| IQ1_M | 2048→512 | 1 | 8.2 | 28 | 256 |
| IQ1_M | 2048→512 | 8 | 26.8 | 9 | 627 |
| IQ1_M | 2048→512 | 512 | 246.2 | 1 | 4362 |
| BF16 | 2048→8192 | 1 | 324.9 | 103 | 103 |
| BF16 | 2048→8192 | 8 | 833.0 | 40 | 322 |
| BF16 | 2048→8192 | 512 | 3670.2 | 9 | 4681 |

## Osservazioni

- Prima versione (x letta da memoria globale con stride 128 B per lane, 4 righe per blocco):
  Q4_K 2048→12288 a 1 token 668 µs (21 GB/s). Con lo staging di x in shared memory e 8 warp per
  blocco: 125 µs (113 GB/s), ~5× più veloce.
- Decode (1 token): 100–125 GB/s sui K-quant/IQ4_XS grandi, circa 1/3 della banda di picco
  (~336 GB/s). Le matrici piccole (2048→512, ~0.3–1 MB) sono dominate dalla latenza di lancio
  (~9 µs).
- 8 token costano ~4× un token: il kernel è limitato dal calcolo (dequantizzazione per lane + FMA
  f32). L'ottimizzazione naturale è il percorso ggml mmvq (attivazioni quantizzate q8_1 + `dp4a`),
  rimandata alla fase di performance (vedi PROGRESS D-019).
- Prefill (512 token, dequant + SGEMM): ~4 TFLOP/s indipendentemente dal tipo.
