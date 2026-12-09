# Codice e dati di terze parti

## llama.cpp / ggml — MIT License, Copyright (c) 2023-2026 The ggml authors

Riferimento: https://github.com/ggml-org/llama.cpp, commit `5c28615b8`.

| Dove in rustico | Cosa deriva da llama.cpp |
|-----------------|--------------------------|
| `crates/rustico-gguf/src/types.rs` | ID dei tipi ggml, dimensioni di blocco e in byte (`ggml.h`, `ggml.c`, `ggml-common.h`) |
| `crates/rustico-gguf/src/{lib,split}.rs` | Formato GGUF (`gguf.h`, `docs/gguf.md`) e convenzione dei nomi split (`llama_split_path`) |
| `crates/rustico-model/src/config.rs` | Chiavi di metadata e regole di validazione di `qwen4exp` (`src/models/qwen4exp.cpp`) |
| `tools/expert-trace/` | Strumento di misura che si collega a libllama (non distribuito con rustico) |

Il testo della licenza MIT di llama.cpp si trova nel file `LICENSE` del repository originale.
