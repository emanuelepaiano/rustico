# Benchmark M22 S1 — N-gram Speculative Decoding (`SyclInkling2`, `UniversalRunner`, `MiniCpmCpu`)

- **Data**: 2026-12-30
- **Hardware**: Intel Arc Pro B60 24 GB (`--sycl 0`, Level Zero) + CPU 16 thread
- **Prompt**: Rust struct rewrite (`146–150` prompt tokens, `--temp 0`, `--ctx 4096`, `--spec ngram --spec-force --draft-max 8`)
- **Correttezza**: `diff -u` tra output greedy `plain` e `--spec ngram` **0 byte (100% bit-identico)** su tutti e 3 i modelli.

| Modello | Runner / Backend | `plain` (tok/s) | `--spec ngram` (tok/s) | Speedup | Accettazione | Tok/pass | Rollback | Bit-identico |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `Inkling-2-Mini-B60-Q4_0` | `SyclInkling2` (SYCL B60) | 28,15 | **48,33** | **1,72× (+71,7%)** | 78,1% (100/128) | 4,45 | 0,17 s (12) | ✅ |
| `MiniCPM4.1-8B-Q4_K_M` | `UniversalRunner` (SYCL B60) | 13,73 | **18,78** | **1,37× (+36,8%)** | 88,8% (87/98) | 4,95 | **0,00 s** (6, `spec_restore`) | ✅ |
| `MiniCPM4-0.5B-Q4_K_M` | `MiniCpmCpu` (CPU) | 45,93 | 45,49 | 0,99× (`--spec-force`) | 34,4% (31/90) | 1,89 | **0,00 s** (21, `spec_restore`) | ✅ |

> Nota: su `MiniCPM4-0.5B` CPU con `--spec-force` il modello è compute-bound sul batch verify; senza `--spec-force` il modello di costo dello scheduler disattiva automaticamente il drafting quando non conveniente.
