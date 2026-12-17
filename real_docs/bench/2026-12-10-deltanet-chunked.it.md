# 2026-12-10 — Gated DeltaNet a blocchi (ADR-003)

*Italiano · [English](2026-12-10-deltanet-chunked.md)*

`bench_block_ops_gpu` (strato 0 del modello vero, op `delta_net` completa: proiezioni, conv,
norme, ricorrenza, uscita), µs per chiamata:

| configurazione | 1 token | 64 token | 512 token |
|---|--:|--:|--:|
| ricorrenza token per token | 132 | 1348 | 6733 |
| chunked 32 × 32 (letture scalari) | 118 | 994 | 6708 |
| chunked 32 × 64 (letture scalari) | 118 | 872 | 5817 |
| chunked 32 × 128 (letture scalari) | 118 | 928 | 5946 |
| chunked 16 × 64 (letture scalari) | 118 | 841 | 5189 |
| chunked 16 × 32 (letture scalari) | 118 | 839 | 5556 |
| chunked 32 × 64 (float4) | 132 | 1062 | 5008 |
| **chunked 16 × 64 (float4)** | 118 | **690** | **4023** |
| chunked 16 × 32 (float4) | 119 | 738 | 4558 |

(token per blocco × colonne dello stato per blocco CUDA; a 1 token resta la ricorrenza.)

nsys, solo il kernel: `dn_delta_chunked_16_64` ~0.95 ms a 512 token, contro 5.1 ms di `dn_delta`.

Modello completo, `rustico bench --depth 4096 --pp 512 --tg 0 --prefill-gpu-min-tokens 32`:
pp 230 → **253 tok/s** (con MMQ). Golden con il prompt in un batch: top-1 94.7% (llama.cpp 94.7%),
KL medio 2.13e-2 (llama.cpp 1.92e-2).

Restano: `dn_conv` sequenziale sui token (~0.3 ms a 512 token, parallelizzabile), le proiezioni
BF16 senza MMQ (dequant + SGEMM).
