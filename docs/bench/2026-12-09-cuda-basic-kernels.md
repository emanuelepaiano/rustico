# 2026-12-09 — Basic CUDA kernels (M3)

*[Italiano](2026-12-09-cuda-basic-kernels.it.md) · English*

Hardware: RTX 3060 Laptop 6 GB (sm_86, theoretical VRAM bandwidth ~336 GB/s), driver 595.104.02, fatbin
nvcc 13.2 `-O3`. Time per launch measured with CUDA events (average of 200 consecutive launches on the
same stream); GB/s = bytes read + written / time. qwen4exp dimensions.

```
cargo test --release -p rustico-cuda --test basic_kernels -- --ignored --nocapture
```

| kernel | tokens | µs | GB/s |
|---|---:|---:|---:|
| rms_norm (4 streams × 2048) | 1 | 5.4 | 12 |
| softmax (256 experts) | 1 | 2.7 | 1 |
| swiglu (8 experts × 512) | 1 | 2.6 | 19 |
| add_assign (4 × 2048) | 1 | 2.3 | 42 |
| rope (32 heads × 256, 64 rotated) | 1 | 3.3 | 5 |
| get_rows bf16 (2048) | 1 | 2.5 | 5 |
| rms_norm (4 streams × 2048) | 512 | 128.4 | 261 |
| softmax (256 experts) | 512 | 8.7 | 121 |
| swiglu (8 experts × 512) | 512 | 91.9 | 274 |
| add_assign (4 × 2048) | 512 | 169.2 | 297 |
| rope (32 heads × 256, 64 rotated) | 512 | 40.7 | 206 |
| get_rows bf16 (2048) | 512 | 32.0 | 197 |

Reading:
- With 1 token every kernel costs 2.3–5.4 µs: it is launch latency, not bandwidth. In decode it is better to
  fuse (M3 item "fused hyper-connection + RMSNorm + residual kernels") than to optimize the
  individual kernels.
- With 512 tokens the elementwise kernels and RMSNorm sit at 260–300 GB/s (close to the VRAM limit);
  softmax and RoPE are lower because there is more work per byte (exp, cos/sin, angle recurrence)
  or the rows are short.

Precision against the CPU reference (`tests/basic_kernels.rs`, maximum error relative to the maximum
expected value): RMSNorm ≤ 1.9e-7, softmax ≤ 1.3e-7, SwiGLU 4e-8, RoPE ≤ 9.3e-8 (positions up to
32767), add and f32/f16/bf16 gather exact. Test thresholds: 1e-6 (RoPE 2e-6).
