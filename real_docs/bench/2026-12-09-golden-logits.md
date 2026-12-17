# 2026-12-09 — Golden logits harness: CPU reference against llama.cpp

*[Italiano](2026-12-09-golden-logits.it.md) · English*

Model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS. Corpus `tests/golden/logits/prompts` (7 prompts, 491 tokens).
Reference: llama.cpp CPU, f32 KV, no flash attention (`tools/logit-dump`, `cpu` mode).
Baseline for comparison: llama.cpp CUDA (experts in RAM, default KV and attention, `cuda` mode).
Command: `cargo test --release -p rustico-cpu --features golden --test golden_logits -- --ignored --nocapture`
(10–12 min, 7 prompts in parallel). Results are deterministic from one run to the next.

| prompt | tokens | rustico ref top-1 | rustico ref mean / max KL | llama CUDA top-1 | llama CUDA mean / max KL |
|---|---:|---:|---|---:|---|
| 01-it-prosa | 67 | 94.0% | 2.32e-2 / 0.675 | 92.5% | 1.91e-2 / 0.203 |
| 02-en-prose | 56 | 89.3% | 2.92e-2 / 0.145 | 92.9% | 2.47e-2 / 0.111 |
| 03-rust-code | 109 | 96.3% | 3.78e-3 / 0.070 | 96.3% | 3.70e-3 / 0.049 |
| 04-chat | 79 | 94.9% | 4.99e-2 / 1.71 | 96.2% | 3.11e-2 / 0.719 |
| 05-numbers | 110 | 95.5% | 1.10e-2 / 0.140 | 94.5% | 8.34e-3 / 0.094 |
| 06-multilingual | 39 | 92.3% | 6.88e-2 / 0.624 | 94.9% | 4.21e-2 / 0.249 |
| 07-eos-boundaries | 31 | 90.3% | 6.44e-2 / 0.260 | 93.5% | 4.38e-2 / 0.114 |
| **total** | **491** | **94.1%** | **2.74e-2 / 1.71** | **94.7%** | **1.92e-2 / 0.719** |

Analysis:
- Almost all top-1 differences are near-ties (margin between llama.cpp's top two logits
  < 0.65); 14 of our 29 fall where CUDA also differs, often on the same token.
- Per-position correlation between KL(cpu‖ours) and KL(cpu‖cuda): 0.60–0.84 on 6 prompts out of 7.
  In `04-chat` pos 13 (KL 1.71) we are closer to CUDA (0.069) than CPU is to CUDA (0.719).
- The only isolated case: `01-it-prosa` pos 57 (KL 0.675, CPU and CUDA agreeing at 0.005). Each layer
  on its own, starting from llama.cpp's input, at that position has cosine ≥ 0.9997 (ordinary error).
  Emulating ggml's activation rounding end to end, the KL at pos 57 drops to 0.0066 but
  rises to 0.18 at pos 56: unstable points where the model amplifies minimal differences, not an error.
