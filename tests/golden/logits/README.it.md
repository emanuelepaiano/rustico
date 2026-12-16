# Harness golden dei logit

*Italiano · [English](README.md)*

`prompts/*.txt`: corpus breve e vario (italiano, inglese, codice, chat con ragionamento, numeri,
più lingue/script, confini `<|endoftext|>` per l'Engram). I token di controllo scritti nel testo
vengono riconosciuti.

1. `tools/logit-dump/dump-golden.sh` scrive in `~/.cache/rustico/golden/{cpu,cuda}/` i logit di
   llama.cpp per ogni token (CPU con KV f32 = configurazione di riferimento; CUDA = seconda
   implementazione corretta, per misurare la variabilità naturale).
2. `cargo test --release -p rustico-cpu --features golden --test golden_logits -- --ignored --nocapture`
   esegue il grafo di riferimento su ogni prompt e confronta top-1 e KL con llama.cpp CPU; stampa
   anche CUDA contro CPU come termine di paragone.

Criteri (D-017 in PROGRESS.md): top-1 ≥ quello di llama.cpp CUDA − 2 punti e ≥ 90%; KL media ≤ 2×
quella di llama.cpp CUDA. Risultati: `docs/bench/2026-12-09-golden-logits.it.md`. Le dimensioni
(48 MB per 100 token per configurazione) tengono i dump fuori dal repo.
