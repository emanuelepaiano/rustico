# 2026-12-10 — Prefill profile: how much the DeltaNet recurrence weighs

*[Italiano](2026-12-10-prefill-profile.it.md) · English*

`nsys profile -t cuda rustico bench --depth 4096 --pp 512 --tg 0 --ctx 8192` (GSQ-RCO-IQ3_XXS,
budget 5.8G, reference machine): 4608 prefill tokens in batches of 512, pp 185.7 tok/s at
depth 4096, ~24.6 s of wall-clock time.

| kernel group | GPU s | % of kernel time | % of wall-clock time |
|---|--:|--:|--:|
| total kernels | 12.42 | 100 | ~50 |
| `dequant_*` (weights → f32 for the GEMM) | 3.39 | 27.3 | 13.8 |
| cutlass f32 GEMM (tf32 tensor core) | 2.68 | 21.6 | 10.9 |
| `mmvq_*` (experts with few tokens) | 2.18 | 17.6 | 8.9 |
| `qsa_attend_part` (sparse attention) | 1.95 | 15.7 | 7.9 |
| `dn_delta` (Gated DeltaNet recurrence) | 1.39 | 11.2 | 5.7 |

- `dn_delta`: 270 calls (30 layers × 9 batches), 5.1 ms per 512-token batch (10 µs/token per
  layer).
- The GPU works about half of the wall-clock time: the rest is waiting for the host (router, experts on CPU,
  uploads) — see "router wait" in the MoE statistics.
- Consequence: even an infinitely fast chunked recurrence would give at most ~6% on prefill.
  dequant + f32 GEMM (49% of kernel time) and the host wait are worth much more.
