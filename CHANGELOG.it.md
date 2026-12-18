# Changelog

*Italiano · [English](CHANGELOG.md)*

Formato [Keep a Changelog](https://keepachangelog.com/it/1.1.0/), versioni [SemVer](https://semver.org/lang/it/).
La versione è quella di `[workspace.package]` in `Cargo.toml` (mostrata da `rustico --version`).
Finché la versione maggiore è 0 l'API HTTP e i flag possono cambiare tra versioni minori.

## [Non rilasciato]

### Aggiunto
- Backend Vulkan (in sviluppo, M12): crate `rustico-vulkan`, `rustico hw` elenca i dispositivi con `--features vulkan`; matvec Q8_0 verificato su Intel Arc Pro B60.
- Chat template e reasoning come llama.cpp: `--chat-template[-file]`, `--chat-template-kwargs`, `--reasoning`, `--reasoning-effort`, `--reasoning-format`, `--reasoning-budget[-message]` (anche per richiesta), `reasoning_content` nelle risposte e budget di pensiero con chiusura forzata di `</think>`.
- Vision (sperimentale; encoder su GPU con ripiego CPU, `--cpu` per forzarlo): crate `rustico-vision` (config mmproj, preprocessing Pillow-exact, encoder CPU f32 verificato contro llama.cpp), `rustico describe`, `rustico serve --mmproj` con parti `image_url` (URL `data:`) nelle chat.
- `rustico serve --profile chat|coding|agent|batch` e `rustico profiles`.
- Suggerimenti online (`/api/advice`, scheda nella dashboard) dalle richieste reali.
- `rustico tune`: candidati dal planner, misura su un carico sintetico del profilo, verdetto con margine di rumore.
- OpenAI `tool_calls` dalla sintassi tool nativa del modello (Qwen4 emette blocchi <function=name> con gli argomenti, chiusi da </function>): le chat con `tools` restituiscono chiamate strutturate (`message.tool_calls`, in streaming `delta.tool_calls`, `finish_reason: "tool_calls"`) invece della sintassi grezza dentro `content` (ADR-007).

## [0.1.0] — 2026-12-11

Prima versione completa del motore.

### Aggiunto
- Lettura GGUF (anche split), tokenizer BPE e chat template di Qwen4-35B-A3B, riferimento CPU f32.
- Backend CUDA con offloading degli esperti MoE (cache VRAM, esperti mancanti sulla CPU), KV cache
  paginata e quantizzata, Engram, attenzione sparsa, DeltaNet.
- Server OpenAI-compatibile (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming,
  logprobs), scheduler a slot con prefix cache RAM + disco, `/slots` e `/cache/stats`.
- Decoding speculativo (n-gram e MTP, solo greedy, attivo se conviene al modello di costo).
- Dashboard e playground integrati (`/`), metriche Prometheus (`/metrics`), `/api/stats`.
- Router verso altri motori (`router.toml`): fallback, retry, health check, circuit breaker,
  `rustico serve --router` e `rustico router`.
- Immagine Docker (`docker/Dockerfile`, utente non root, volumi `/models` e `/cache`,
  `HEALTHCHECK`) e `docker/compose.yaml`.

### Noto
- Il decoding speculativo non accelera su questo hardware (verifica ≈ n × decode, vedi PROGRESS D-040).
- Gli upstream del router sono solo `http://`.
