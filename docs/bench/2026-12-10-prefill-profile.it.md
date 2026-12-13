# 2026-12-10 — Profilo del prefill: quanto pesa la ricorrenza DeltaNet

*Italiano · [English](2026-12-10-prefill-profile.md)*

`nsys profile -t cuda rustico bench --depth 4096 --pp 512 --tg 0 --ctx 8192` (GSQ-RCO-IQ3_XXS,
budget 5.8G, macchina di riferimento): 4608 token di prefill in batch da 512, pp 185.7 tok/s a
profondità 4096, ~24.6 s di tempo reale.

| gruppo di kernel | s GPU | % del tempo kernel | % del tempo reale |
|---|--:|--:|--:|
| totale kernel | 12.42 | 100 | ~50 |
| `dequant_*` (pesi → f32 per la GEMM) | 3.39 | 27.3 | 13.8 |
| GEMM cutlass f32 (tensor core tf32) | 2.68 | 21.6 | 10.9 |
| `mmvq_*` (esperti a pochi token) | 2.18 | 17.6 | 8.9 |
| `qsa_attend_part` (attenzione sparsa) | 1.95 | 15.7 | 7.9 |
| `dn_delta` (ricorrenza Gated DeltaNet) | 1.39 | 11.2 | 5.7 |

- `dn_delta`: 270 chiamate (30 layer × 9 batch), 5.1 ms per batch da 512 token (10 µs/token per
  layer).
- La GPU lavora circa metà del tempo reale: il resto è attesa dell'host (router, esperti su CPU,
  upload) — vedi "router wait" nelle statistiche MoE.
- Conseguenza: anche una ricorrenza chunked infinitamente veloce darebbe al più ~6% sul prefill.
  dequant + GEMM f32 (49% del tempo kernel) e l'attesa dell'host valgono molto di più.
