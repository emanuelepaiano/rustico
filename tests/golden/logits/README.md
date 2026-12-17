# Golden logits harness

*[Italiano](README.it.md) · English*

`prompts/*.txt`: a short, varied corpus (Italian, English, code, chat with reasoning, numbers,
multiple languages/scripts, `<|endoftext|>` boundaries for Engram). Control tokens written in the text
are recognized.

1. `tools/logit-dump/dump-golden.sh` writes llama.cpp's logits for every token to `~/.cache/rustico/golden/{cpu,cuda}/`
   (CPU with f32 KV = the reference configuration; CUDA = a second correct
   implementation, to measure natural variability).
2. `cargo test --release -p rustico-cpu --features golden --test golden_logits -- --ignored --nocapture`
   runs the reference graph on every prompt and compares top-1 and KL with llama.cpp CPU; it also
   prints CUDA against CPU as a baseline.

Criteria (D-017 in PROGRESS.md): top-1 ≥ that of llama.cpp CUDA − 2 points and ≥ 90%; mean KL ≤ 2×
that of llama.cpp CUDA. Results: `docs/bench/2026-12-09-golden-logits.md`. The sizes
(48 MB per 100 tokens per configuration) keep the dumps out of the repo.
