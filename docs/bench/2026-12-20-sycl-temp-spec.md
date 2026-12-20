# SYCL — GPU 2-stage `matmul_top_k` + MTP speculative sampling con `temperature > 0` (2026-12-20)

Hardware: **Intel Arc Pro B60** (Battlemage / Xe2, 24 GB VRAM), Level Zero (`--sycl 0`), compilato AOT (`RUSTICO_SYCL_AOT=bmg`).
Modello: `Qwen4-35B-A3B-AutoRound-Q4_0`, `--ctx 8192`.

## Motivazione

Nel Playground web (`web/js/playground.js`) i parametri di default sono `temperature = 0.7`, `top_p = 0.95`, `top_k = 40` (senza penalità né grammar). Prima di questa modifica:
1. `lm_head` a due stadi (`matmul_argmax`) era attivo solo per `temperature == 0.0`, quindi a `temperature > 0` ogni token trasferiva l'intero vettore di 248.320 logit (`~1 MB/riga` D2H).
2. Lo speculative decoding (`Scheduler::speculate`) era disabilitato per `temperature > 0.0` (`spec_verifies = 0`).

Risultato: il Playground girava a **74,5 tok/s** contro i **95–133 tok/s** del percorso greedy.

## Cambiamenti

1. **GPU 2-stage `Backend::matmul_top_k`** (`crates/rustico-sycl/cpp/lm_head.cpp`, `src/backend.rs`, `crates/rustico-model/src/qwen4exp/graph.rs`):
   - Stage 1–2 (`W4G128` `tile_max` + selezione top-`T` tile) seguiti dal nuovo Stage 3 `rsycl_lm_head_rescore_cands` che rivaluta con i pesi originali (`Q6_K`) tutti i `T × 16` candidati senza collassare all'argmax, restituendo le coppie `(id, logit)` in un singolo trasferimento D2H (`~3 KB/riga` invece di `1 MB/riga`).
   - Con `top_t = (k * 3).div_ceil(16).clamp(24, 64).min(tiles)` per `k = 40` vengono rivalutati esattamente **384 candidati** (`24 tile × 16`).
2. **Speculative Sampling esatto (Leviathan et al., 2023)** (`crates/rustico-engine/src/sampler.rs`, `scheduler.rs`, `model.rs`):
   - `Sampler::fast_top_k()` attiva il percorso top-`k` quando `1 <= top_k <= 256` e non ci sono penalità, logit bias, grammar o `top_logprobs` (matematicamente equivalente al sampling sull'intero vocabolario).
   - `Sampler::speculative_accept(p, q, draft_id)`: rejection sampling esatto con distribuzione residua `norm(max(0, p − q))` (sia per drafter stocastico `q` da `mtp_draft_sampled` sia per drafter deterministico `q = None` come n-gram), più bonus draw da `p_k` quando tutti i `k` draft sono accettati.
   - Il percorso greedy (`temperature == 0.0`) rimane invariato e bit-identico.

## Risultati live su B60 (`temperature=0.7, top_p=0.95, top_k=40`, 512 token/prompt)

| Configurazione | Prompt | Decode (tok/s) | Wall (tok/s) | TTFT (ms) | Accettazione MTP | vs Baseline |
|---|---|---:|---:|---:|---:|---:|
| Prima (`develop` @ `f32af69`, full logits, no spec) | Playground default | 74,5 | — | — | — (`spec_verifies=0`) | 1,00× |
| Plain + `matmul_top_k` (`top_t = 48`) | `prose` | 87,4 | — | — | — | 1,17× |
| `--spec mtp --spec-force` (`top_t = 48`, 768 cand.) | `code` / `prose` | 99,8 | — | — | 38,8–39,9% | 1,34× |
| `--spec mtp --spec-force` (`top_t = 24`, 384 cand., finale) | `code` | **108,4** | 104,7 | 158 | 42,9% | **1,46×** |
| `--spec mtp --spec-force` (`top_t = 24`, 384 cand., finale) | `prose` | **108,2** | 105,4 | 135 | 42,0% | **1,45×** |
| `--spec mtp --spec-force` (`top_t = 24`, 384 cand., finale) | `code2` | **104,9** | 102,3 | 133 | 41,7% | **1,41×** |

## Validazione

- `crates/rustico-engine/src/sampler.rs`:
  - `sample_candidates_matches_full_sample_when_fast_top_k` ✅
  - `speculative_accept_preserves_target_distribution_exactly` (40.000 campioni, TVD < 0,015 per `Some(q)` e `None` Dirac) ✅
- `crates/rustico-sycl/tests/lm_head.rs`:
  - `lm_head_2stage_matches_cpu_top1_and_is_bit_identical_across_m` esteso a `matmul_top_k(k=40)` vs CPU e bit-identità fra `M = 1` e `M = 4` su B60 reale ✅
- `cargo test --workspace --exclude rustico-cuda --exclude rustico-sycl` (56/56 `rustico-engine`), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`: tutti verdi ✅.
