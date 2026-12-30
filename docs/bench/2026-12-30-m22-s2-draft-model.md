# Benchmark M22 S2 — Universal Draft-Model Speculative Decoding (`--draft-model`)

- **Data**: 2026-12-30
- **Coppia testata**: target `MiniCPM4.1-8B-Q4_K_M` + draft `MiniCPM4-0.5B-Q4_K_M` (`--draft-max 5 --spec-force --temp 0 --ctx 4096`)
- **Prompt**: prosa tecnica libera (spiegazione B-tree, nessuna ripetizione nel prompt, 24 prompt token)
- **Correttezza**: `diff -u` tra `plain` e `--draft-model` **0 byte (100% bit-identico)** sia su CPU che su SYCL B60.

| Backend | `plain` (tok/s) | `--draft-model` (tok/s) | Speedup | Accettazione | Tok/pass | Draft ms/pass | Verify ms/pass | Bit-identico |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **CPU** (`MiniCpmCpu` 16 thread) | 3,56 | **5,67** | **1,59× (+59,3%)** | 49,3% (36/73) | 2,33 | 48,8 ms | 350,9 ms | ✅ |
| **SYCL B60** (`UniversalRunner`, `--sycl 0`) | 19,53 | 16,17 | 0,83× (`--spec-force`) | 47,0% (70/149) | 2,23 | 19,1 ms | 112,3 ms | ✅ |

> Nota: su CPU `MiniCPM4.1-8B` è memory-bandwidth-bound e `MiniCPM4-0.5B` è ~14× più veloce → **+59,3% reale** anche su prosa non ripetitiva. Su B60 SYCL `DenseGpu` (motore universale) ha overhead host↔GPU per layer sul batch verify (`112,3 ms` per 3–4 token vs `51 ms` per 1 token), quindi senza `--spec-force` il modello di costo dello scheduler disattiva automaticamente il drafting quando non conveniente.
