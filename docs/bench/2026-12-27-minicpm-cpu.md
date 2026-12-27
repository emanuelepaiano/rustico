# MiniCPM su CPU-only (`FastCpuBackend`, `dot4` Q4_0/Q8_0, attenzione AVX-512 FMA) — 2026-12-27

Macchina: Intel i7-11800H (8 core fisici, AVX-512 VNNI, DDR4 ~19,2 GB/s), **senza GPU** (`--no-default-features`).
Modello: `MiniCPM4-0.5B-QAT-Int4_gptq_aware_q4_0.gguf` (265 MB, `Q4_0` + `token_embd` `Q6_K` tied, 24 layer, `embd=1024`, `16` head / `2` KV head, `minicpm` μP scaling + LongRoPE).

## Modifiche (`feature/minicpm-cpu`)

1. **Tokenizer SentencePiece (`rustico-tokenizer`)**: aggiunto supporto a `tokenizer.ggml.model == "llama"` (merge BPE per score, `▁` spazio, fallback byte `<0xXX>`).
2. **Architettura `minicpm` / `llama` densa (`rustico-model/src/minicpm.rs`, `rustico-cpu/src/minicpm.rs`, `rustico-cli/src/minicpm.rs`)**: caricamento da metadati GGUF (inclusi `embedding_scale`, `residual_scale`, `logit_scale`, `rope_factors_short`/`long`, `output.weight` opzionale/tied), `FastMatrix`, attenzione causale GQA parallela con `float::dot` + `float::axpy` AVX-512/AVX2 FMA, integrato in `run`, `bench` e `serve`.
3. **Kernel CPU `dot4` 4-righe (`crates/rustico-cpu/src/kernels/q8.rs`, `fast/matrix.rs`)**: `q4_0_vnni_dot4`, `q8_0_vnni_dot4`, `q4_0_avx2_dot4`, `q8_0_avx2_dot4` bit-identici allo scalare (4× meno load di attivazioni e 4× ILP in decode).

## Misure (`rustico bench --ctx 4096 --depth 0,1024 --pp 512 --tg 128`)

| versione | `pp512 @0` | `tg128 @0` | `pp512 @1024` | `tg128 @1024` | `fill 1024` |
|---|---:|---:|---:|---:|---:|
| prima (KV F16 con `f16_to_f32` scalare) | 91,8 tok/s | 50,71 tok/s | 27,6 tok/s | 18,79 tok/s | 19,4 s |
| **finale (KV F32 + `float::dot`/`axpy` AVX-512 + `dot4`)** | **151,9 tok/s** (**+65%**) | **51,64 tok/s** | **96,0 tok/s** (**3,48×**) | **40,82 tok/s** (**2,17×**) | **7,1 s** (**2,73×**) |

## Test
- `rustico-tokenizer`: 11/11 verdi + verifica live su `MiniCPM4-0.5B`.
- `rustico-cpu --lib`: 59/59 verdi (inclusi `dot4` e `multi_token` bit-identici per `Q4_0` e `Q8_0`).
- `rustico run --temp 0 --chat` su `MiniCPM4-0.5B`: risposta coerente, caricamento `0,0 s`, `164,9 tok/s` prompt, `52,7 tok/s` decode.
