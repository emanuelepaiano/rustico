# 2026-12-09 — Kernel CUDA di base (M3)

*Italiano · [English](2026-12-09-cuda-basic-kernels.md)*

Hardware: RTX 3060 Laptop 6 GB (sm_86, banda VRAM teorica ~336 GB/s), driver 595.104.02, fatbin
nvcc 13.2 `-O3`. Tempo per lancio misurato con eventi CUDA (media di 200 lanci consecutivi sullo
stesso stream); GB/s = byte letti + scritti / tempo. Dimensioni di qwen4exp.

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

Lettura:
- Con 1 token ogni kernel costa 2.3–5.4 µs: è latenza di lancio, non banda. In decode conviene
  fondere (voce M3 "kernel fusi hyper-connections + RMSNorm + residual") invece di ottimizzare i
  singoli kernel.
- Con 512 token i kernel elementwise e RMSNorm stanno a 260–300 GB/s (vicini al limite della VRAM);
  softmax e RoPE sono più bassi perché il lavoro per byte è maggiore (exp, cos/sin, ricorrenza
  dell'angolo) o le righe sono corte.

Precisione contro il riferimento CPU (`tests/basic_kernels.rs`, errore massimo relativo al massimo
valore atteso): RMSNorm ≤ 1.9e-7, softmax ≤ 1.3e-7, SwiGLU 4e-8, RoPE ≤ 9.3e-8 (posizioni fino a
32767), somma e gather f32/f16/bf16 esatti. Soglie dei test: 1e-6 (RoPE 2e-6).
