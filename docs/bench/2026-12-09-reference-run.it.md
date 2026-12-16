# 2026-12-09 — `rustico run` sul grafo di riferimento CPU

*Italiano · [English](2026-12-09-reference-run.md)*

Modello: Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (2 split). Hardware di riferimento (16 thread, ~38 GB RAM).
Grafo di riferimento f32 (`rustico_cpu::reference::model`): matvec con dequantizzazione per riga e
accumulo f64, un token alla volta (anche nel prompt). Non è il percorso di produzione: serve a
generare testo corretto e da golden. Build `--release`, nessun altro carico.

```bash
rustico run --model $M -p "La capitale d'Italia è Roma. The quick brown fox" -n 4 --temp 0 -t <T>
```

| thread (`-t`) | prompt (12 token) | generazione (4 token) |
|---:|---:|---:|
| 1  | 91.2 s (0.13 tok/s) | 25.7 s (0.16 tok/s) |
| 16 | 21.6 s (0.56 tok/s) |  6.0 s (0.66 tok/s) |

Speedup di `set_threads(16)` (righe dei matvec ≥ 2²⁰ pesi divise fra thread, risultati identici):
~4.2× sul prompt, ~4.3× in generazione. Riferimento llama.cpp sulla stessa macchina:
`baseline-llamacpp.it.md` (37.4 tok/s in decode con CUDA).
