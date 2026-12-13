# 2026-12-09 — Harness golden dei logit: riferimento CPU contro llama.cpp

*Italiano · [English](2026-12-09-golden-logits.md)*

Modello Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS. Corpus `tests/golden/logits/prompts` (7 prompt, 491 token).
Riferimento: llama.cpp CPU, KV f32, senza flash attention (`tools/logit-dump`, modo `cpu`).
Termine di paragone: llama.cpp CUDA (esperti in RAM, KV e attenzione di default, modo `cuda`).
Comando: `cargo test --release -p rustico-cpu --features golden --test golden_logits -- --ignored --nocapture`
(10–12 min, 7 prompt in parallelo). I risultati sono deterministici fra un'esecuzione e l'altra.

| prompt | token | rustico ref top-1 | rustico ref KL media / max | llama CUDA top-1 | llama CUDA KL media / max |
|---|---:|---:|---|---:|---|
| 01-it-prosa | 67 | 94.0% | 2.32e-2 / 0.675 | 92.5% | 1.91e-2 / 0.203 |
| 02-en-prose | 56 | 89.3% | 2.92e-2 / 0.145 | 92.9% | 2.47e-2 / 0.111 |
| 03-rust-code | 109 | 96.3% | 3.78e-3 / 0.070 | 96.3% | 3.70e-3 / 0.049 |
| 04-chat | 79 | 94.9% | 4.99e-2 / 1.71 | 96.2% | 3.11e-2 / 0.719 |
| 05-numbers | 110 | 95.5% | 1.10e-2 / 0.140 | 94.5% | 8.34e-3 / 0.094 |
| 06-multilingual | 39 | 92.3% | 6.88e-2 / 0.624 | 94.9% | 4.21e-2 / 0.249 |
| 07-eos-boundaries | 31 | 90.3% | 6.44e-2 / 0.260 | 93.5% | 4.38e-2 / 0.114 |
| **totale** | **491** | **94.1%** | **2.74e-2 / 1.71** | **94.7%** | **1.92e-2 / 0.719** |

Analisi:
- Quasi tutte le differenze di top-1 sono quasi-pareggi (margine fra i primi due logit di llama.cpp
  < 0.65); 14 delle nostre 29 cadono dove anche CUDA differisce, spesso sullo stesso token.
- Correlazione per posizione fra KL(cpu‖nostro) e KL(cpu‖cuda): 0.60–0.84 su 6 prompt su 7.
  In `04-chat` pos 13 (KL 1.71) siamo più vicini a CUDA (0.069) che CPU a CUDA (0.719).
- Unico caso isolato: `01-it-prosa` pos 57 (KL 0.675, CPU e CUDA concordi a 0.005). Ogni layer
  da solo, dall'ingresso di llama.cpp, a quella posizione ha coseno ≥ 0.9997 (errore ordinario).
  Emulando l'arrotondamento delle attivazioni di ggml end to end, la KL a pos 57 scende a 0.0066 ma
  sale a 0.18 a pos 56: punti instabili in cui il modello amplifica differenze minime, non un errore.
