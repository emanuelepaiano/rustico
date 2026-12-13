# 2026-12-09 — quantized matvec and matmul (dequant + SGEMM) on CUDA

*[Italiano](2026-12-09-cuda-quant-matvec.it.md) · English*

- Hardware: RTX 3060 Laptop 6 GB (sm_86, 30 SMs), system driver, CUDA 13 (cuBLAS 13).
- Command: `cargo test --release -p rustico-cuda --test quant_kernels bench -- --ignored --nocapture`
- Kernel: `crates/rustico-cuda/kernels/quant.cu` (`matvec_*`: one warp per row, x in shared
  memory with anti-bank-conflict padding, up to 8 tokens per weight read); for n > 16 tokens
  `quant::matmul` dequantizes 64 MiB tiles to f32 and uses cuBLAS SGEMM.
- Matrices built by repeating the complete blocks of the `tests/golden/dequant/` fixtures (the data
  type determines the dequantization speed, not the values).
- "weight GB/s" = weight bytes read / time (one read per chunk of 8 tokens); GFLOP/s = 2·r·c·n / time.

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

## Observations

- First version (x read from global memory with a 128 B stride per lane, 4 rows per block):
  Q4_K 2048→12288 at 1 token 668 µs (21 GB/s). With x staged in shared memory and 8 warps per
  block: 125 µs (113 GB/s), ~5× faster.
- Decode (1 token): 100–125 GB/s on the large K-quants/IQ4_XS, about 1/3 of peak bandwidth
  (~336 GB/s). The small matrices (2048→512, ~0.3–1 MB) are dominated by launch latency
  (~9 µs).
- 8 tokens cost ~4× one token: the kernel is compute-bound (per-lane dequantization + f32
  FMA). The natural optimization is the ggml mmvq path (q8_1 quantized activations + `dp4a`),
  postponed to the performance phase (see PROGRESS D-019).
- Prefill (512 tokens, dequant + SGEMM): ~4 TFLOP/s regardless of type.
