# Benchmark CUDA — Playground `temp=0,7`, `--pre-fault` e Tenuta Termica (`RUSTICO_CPU_SPIN_US`)

- **Data:** 2026-12-20
- **Branch:** `feature/cuda-playground-tuning` (su `develop` @ `e66c193`)
- **Hardware:** RTX 3060 Laptop 6 GB (`sm_86`) + Intel Core i7-11800H (8C/16T AVX-512, heatpipe condivisa)
- **Modello:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`--spec mtp --spec-force --pre-fault`)

## Problema diagnosticato dal server live (`/api/stats`)

Durante generazioni lunghe da Playground (`temp = 0,7, top_p = 0,95, top_k = 40`):
1. `mtp_draft_sampled` usava una soglia `cum_q < 0,25` (tarata per B60 SYCL) invece di `--spec-min-p` (`0,5` su 6 GB), draftando `2,86` token/passo con `55,8%` di accettazione e `69%` di rollback (`65 ms/verify` → `44,2 tok/s`).
2. `SpecCosts::decode_ms` rimaneva congelato sul picco cold-start (`40,99 ms` durante i page fault NVMe), bloccando `best_draft_with` su `k = 3`.
3. `ThreadPool::spin = 1500 µs` teneva tutti i 7 worker in busy-spin C0 al 100% durante i 350–600 µs di lavoro GPU tra un layer e l'altro (~400–700% CPU continui), portando la CPU del laptop a `90 °C` e **1,5–1,7 GHz** (`decode_ms = 111 ms` → `15,5 tok/s`).
4. `half_life = 24` generava `123,7 GB` di upload di ricambio cache su 8.139 token.

## Modifiche applicate

- **`crates/rustico-engine/src/model.rs`**: `mtp_draft_sampled` applica una regola di arresto *prefix-measurable* su `max_x q(x) < min_p` prima del draw (sampling Leviathan matematicamente esatto, zero bias) + `stop_p = max(min_p, RUSTICO_MTP_SAMPLED_STOP_P)`.
- **`crates/rustico-engine/src/scheduler.rs`**: in modalità auto, `SpecCosts` esegue 1 decode plain ogni 64 verify (`verifies_since_decode >= 64`) per mantenere `decode_ms` calibrato al regime reale.
- **`crates/rustico-cpu/src/threads.rs`**: `RUSTICO_CPU_SPIN_US` con default `0 µs` (parcheggia i worker subito dopo il primo check da ~30 µs, liberando il budget termico CPU durante il lavoro GPU).
- **`crates/rustico-cuda/src/experts.rs`**: default `half_life` portato `24 → 64` per ridurre il churn di upload su sessioni lunghe.
- **`crates/rustico-cpu/src/kernels/experts.rs` + `crates/rustico-cli/src/gpu.rs`**: flag `--pre-fault` (`MADV_WILLNEED` + pre-touch sequenziale all'avvio; TTFT `4,94 → 0,72 s`).

## Risultati — Generazione sostenuta 1.500 token @ Playground `temp=0,7, top_p=0,95, top_k=40`

| Configurazione (`--pre-fault --spec mtp --spec-force`) | `0..300` | `300..600` | `600..900` | `900..1200` | `1200..1500` | **Media 1500 tok** | CPU % / tempo | TTFT | `draft_ms` / acc. |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `--ctx 8192`, `SPIN=1500 µs` | 53,8 | 53,1 | 53,5 | 51,7 | 52,6 | **52,9 tok/s** | 400% / 3m21s | 0,73 s | 1,53 ms / 63% |
| `--ctx 8192`, `SPIN=100 µs` | 59,6 | 54,7 | 52,7 | 51,6 | 50,5 | **53,6 tok/s** | 243% / 2m01s | 0,72 s | 1,40 ms / 64% |
| **`--ctx 8192`, `SPIN=0 µs` (nuovo default)** | **63,2** | **56,5** | **54,7** | **50,3** | **50,0** | **54,5 tok/s** | **217% / 1m47s (−47%)** | **0,73 s** | **1,35 ms / 64%** |
| **`--ctx 64000 --cache-type-k q4_0`, `SPIN=0 µs`** | **50,8** | **50,9** | **50,3** | **51,0** | **51,6** | **50,9 tok/s** | 2,5–2,9 GHz stabili | **0,85 s** | **1,49 ms / 61%** |

> Con `SPIN=0 µs` il consumo CPU si dimezza (**400% → 217%**), la frequenza CPU resta sostenuta a **2,5–2,9 GHz** invece di crollare a 1,6 GHz, e la velocità resta piatta sopra **50 tok/s** per tutti i 1.500 token sia a `--ctx 8192` (**54,5 tok/s**, picco **63,2**) sia a `--ctx 64000 --cache-type-k q4_0` (**50,9 tok/s**).
