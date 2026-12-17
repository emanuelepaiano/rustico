# 2026-12-09 — `rustico run` on the CPU reference graph

*[Italiano](2026-12-09-reference-run.it.md) · English*

Model: Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (2 splits). Reference hardware (16 threads, ~38 GB RAM).
f32 reference graph (`rustico_cpu::reference::model`): matvec with per-row dequantization and
f64 accumulation, one token at a time (also in the prompt). It is not the production path: it exists
to generate correct text and golden data. `--release` build, no other load.

```bash
rustico run --model $M -p "La capitale d'Italia è Roma. The quick brown fox" -n 4 --temp 0 -t <T>
```

| threads (`-t`) | prompt (12 tokens) | generation (4 tokens) |
|---:|---:|---:|
| 1  | 91.2 s (0.13 tok/s) | 25.7 s (0.16 tok/s) |
| 16 | 21.6 s (0.56 tok/s) |  6.0 s (0.66 tok/s) |

Speedup of `set_threads(16)` (matvec rows ≥ 2²⁰ weights split among threads, identical results):
~4.2× on the prompt, ~4.3× in generation. llama.cpp reference on the same machine:
`baseline-llamacpp.md` (37.4 tok/s in decode with CUDA).
