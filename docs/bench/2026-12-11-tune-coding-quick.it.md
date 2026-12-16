# 2026-12-11 — `rustico tune --profile coding --quick`

*Italiano · [English](2026-12-11-tune-coding-quick.md)*

Macchina di riferimento (RTX 3060 Laptop, ventole in automatico). Primo uso reale: 3 avvii del server (profilo, batch-1024, profilo di nuovo), ~100 s in tutto. Il rumore tra le due misure del profilo è 7.8%: il +7.1% di batch-1024 non basta, l'esito è «tieni il profilo».


Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (quick)

| configuration | tok/s | warm prefill ms | prefix hit | throughput tok/s | score |
|---|--:|--:|--:|--:|--:|
| profile | 28.5 | 1595 | 93% | 0.0 | 1.000 |
| batch-1024 | 27.4 | 1510 | 93% | 0.0 | 1.071 |
| profile (again) | 26.3 | 1729 | 93% | 0.0 | 0.922 |

**Result: keep the profile as it is** (nothing beat it by more than the margin; noise between the two baseline runs: 7.8%).

```
rustico serve --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --profile coding
```

The workload is synthetic (repeated code-like text): it measures speed and cache behaviour, not answer quality. A laptop that throttles makes small differences meaningless; the margin above already includes the drift seen between the two baseline runs.

