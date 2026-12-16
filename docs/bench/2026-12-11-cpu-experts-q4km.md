# Expert CPU kernels for UD-Q4_K_M (M14b)

*[Italiano](2026-12-11-cpu-experts-q4km.it.md) · English*

Reference machine (RTX 3060 Laptop 6 GB, 38 GB RAM, RAM bandwidth measured by `rustico hw`: ~25.5 GB/s from 3 threads up).
Model: `Qwen4-35B-A3B-UD-Q4_K_M` (experts IQ4_XS gate/up, Q5_K and Q6_K down), `--ctx 4096`.

| Measurement | Result |
|---|---|
| `rustico bench --pp 256 --tg 128`, warm page cache | 27.2 and 29.4 tok/s decode, 112–155 tok/s prefill |
| same test cold (first start, 35 GB file not in cache) | 5.0 tok/s: this is not an engine figure |
| `bench-experts` 6 threads, mmap (IQ4_XS, Q4_K, Q5_K) | 18.3 GB/s ≈ 72% of RAM bandwidth |
| `bench-experts` 1 thread, hot data | 6.0 GB/s (compute); cold 2.7–4.9 GB/s (high noise) |

Notes
- The kernels are AVX2 (no AVX-512 version: like Q4_K, decode is bandwidth-bound). Bit-identical to scalar
  (test `avx2_is_bit_identical_to_scalar`), and scalar matches the reference dequantization within 1e-5.
- A 1 KiB software prefetch ahead was tried: no gain distinguishable from noise, discarded.
- Not verified: top-1/KL comparison with llama.cpp on this quant (golden), nor Q6_K in `bench-experts` (the sample
  layer only uses IQ4_XS/Q4_K/Q5_K). APP.md's estimate of 35–42 tok/s not reached: 27–29 measured.
