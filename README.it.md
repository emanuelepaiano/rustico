# rustico

*Italiano · [English](README.md)*

**Sito web:** <https://emanuelepaiano.github.io/rustico>

Motore di inferenza in Rust per **Qwen4-35B-A3B** (MoE) su una GPU piccola: gli esperti vivono in
RAM, quelli caldi in una cache VRAM, il resto gira sulla CPU. Pensato per una RTX 3060 da 6 GB,
gira anche per intero su una Intel Arc Pro B60 (24 GB) con SYCL.
Espone un'API compatibile OpenAI (chat, tool calls, JSON schema e grammatiche, embeddings), una dashboard e un router verso altri motori.

**Ultima versione: 0.3.0** — [pacchetti](https://github.com/emanuelepaiano/rustico/releases/latest) per Linux: `.deb` (Ubuntu/Debian), `.tar.gz` e `.zip`, in tre varianti: CPU, CUDA (NVIDIA) e SYCL (Intel Arc). [CHANGELOG.it.md](CHANGELOG.it.md)

**Documentazione**
- [docs/GUIDA.it.md](docs/GUIDA.it.md) — installazione, setup, avvio del server, esempi, tuning su hardware diverso, problemi comuni
- [docs/tecnica.html](docs/tecnica.html) — documentazione tecnica (architettura, memoria, flussi, API, estendere)
- Libri: [docs/libro/](docs/libro/) — guida per principianti e guida per sviluppatori che passano all'AI engineering (PDF in italiano e inglese)

Specifiche: [APP.md](APP.md) · piano: [MILESTONES.md](MILESTONES.md) · stato: [PROGRESS.md](PROGRESS.md).

## Installare da una release

```bash
sudo apt install ./rustico_0.3.0_amd64.deb            # CPU; oppure rustico-cuda_… / rustico-sycl_… (uno solo)
# oppure: tar xzf rustico-0.3.0-linux-x86_64-cuda.tar.gz && ./rustico-0.3.0-linux-x86_64-cuda/bin/rustico --version
sha256sum -c SHA256SUMS --ignore-missing
```

I pacchetti `cuda` e `sycl` richiedono il driver NVIDIA o il runtime di calcolo Intel sul sistema (le librerie
oneAPI sono incluse). Il `.deb` di `sycl` è costruito su Ubuntu 24.04. Per fare i pacchetti da soli:
`scripts/package-release.sh release/0.3.0 --variant cpu,cuda,sycl --format deb,tar,zip`.

## Quickstart

Guida completa con tuning per altro hardware: [docs/GUIDA.it.md](docs/GUIDA.it.md).

```bash
make check && make build                    # controlla i prerequisiti e compila (rileva GPU e architettura)
# oppure: cargo build --release              # richiede nvcc (altrimenti NVRTC a runtime)
export RUSTICO_MODELS=~/models
./target/release/rustico serve --model $RUSTICO_MODELS/Qwen4-35B-A3B-…-00001-of-00002.gguf \
    --ctx 8192 --prefix-cache-ram 2G
```

Poi apri <http://127.0.0.1:8080/> (dashboard e playground) oppure usa un client OpenAI:

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Ciao!"}],"max_tokens":64,"stream":true}'
```

Solo CPU: `cargo build --release --no-default-features --features cpu` e `--cpu` (lento, riferimento).

Intel Arc / Xe2 (SYCL, tutto il modello sulla scheda): `source /opt/intel/oneapi/setvars.sh`, poi
`cargo build --release --features sycl -p rustico-cli`; `rustico hw` mostra l'indice del dispositivo, poi
`rustico serve --sycl <indice> …`. Su una Arc Pro B60 (24 GB) il modello IQ3_XXS va a circa 66 tok/s
(decode) e 510 tok/s (prefill), circa 72–75 tok/s in decode (client in streaming, 2026-12-19) con un file a esperti Q4_K fatto da `rustico quantize`, 72 con il checkpoint AutoRound W4A16 convertito da `rustico quantize --experts autoround`; vedi [docs/GUIDA.it.md §7.5](docs/GUIDA.it.md).

## Docker

Serve l'[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
MODELS_DIR=~/models MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml up --build
# con un llama.cpp di riserva come upstream del router:
FALLBACK_MODEL=piccolo.gguf … docker compose -f docker/compose.yaml --profile router up --build
```

L'immagine ha utente non root, volumi `/models` (sola lettura) e `/cache` (KV su disco, statistiche),
`HEALTHCHECK` su `/health`. Architetture dei kernel: `--build-arg CUDA_ARCHS=86,89` (default `86`).

## Flag principali di `rustico serve`

| Flag | Significato |
|------|-------------|
| `--model` | primo file `.gguf` (gli split si trovano da soli) |
| `--host`, `--port`, `--api-key` | rete e chiave (`RUSTICO_API_KEY`) |
| `--ctx`, `--parallel` | contesto totale e sequenze simultanee (si dividono il contesto) |
| `--vram-budget` | VRAM che il piano può usare (default `5.8G`) |
| `--expert-cache`, `--cpu-threads` | cache VRAM degli esperti e thread per quelli mancanti |
| `--cache-type-k/-v` | tipo della KV: `f32`, `f16`, `q8_0` (default), `q4_0` |
| `--kv-offload` | KV in `vram`, `ram` (pinned) o `auto` |
| `--prefix-cache-ram`, `--kv-disk-cache` | prefix cache L1 (RAM) e L2 (disco) |
| `--spec ngram\|mtp\|dflash2` | decoding speculativo (solo greedy; `ngram` e `mtp` si spengono se non conviene). `dflash2` richiede `--drafter` e conviene solo sul codice (circa ×1,9 con `--spec-force`) |
| `--drafter FILE` | drafter a blocchi DFlash 2 (GGUF creato da `rustico convert-dflash`), per `--spec dflash2` |
| `--idle-unload SECONDI` | scarica il modello (RAM e memoria del dispositivo) dopo quel tempo senza lavoro; la richiesta successiva lo ricarica ([guida §7.7](docs/GUIDA.it.md)) |
| `--sycl N` | usa il dispositivo SYCL `N` (vedi `rustico hw`); richiede la build con `--features sycl` |
| `--router router.toml` | instrada altri modelli verso altri motori ([esempio](docs/router.example.toml)) |
| `--profile chat\|coding\|agent\|batch` | valori di partenza per l'uso previsto (`rustico profiles`) |
| `--alias` | nome del modello nell'API |
| `--mmproj FILE` | abilita le immagini (`image_url` con URL `data:`); encoder su GPU con ripiego CPU |
| `--chat-template[-file]`, `--chat-template-kwargs` | sostituisce il template di chat / ne imposta le variabili |
| `--reasoning on\|off`, `--reasoning-effort`, `--reasoning-format`, `--reasoning-budget N` | controllo del pensiero; gli stessi campi si possono dare per richiesta ([guida §4.6](docs/GUIDA.it.md)) |

Tutti i flag: `rustico serve --help`. Altri comandi: `bench`, `run`, `inspect`, `tokenize`,
`perplexity`, `ngram-build`, `router`, `describe` (immagine + prompt, sperimentale), `convert-dflash`
(drafter DFlash 2 da safetensors a GGUF), `quantize` (checkpoint BF16 safetensors → GGUF, vedi [docs/GUIDA.it.md §7.6](docs/GUIDA.it.md)).

## Endpoint

`/v1/chat/completions` e `/v1/completions` (con `response_format` json_schema / json_object, `json_schema`, `grammar`: [guida §4.7](docs/GUIDA.it.md)), `/v1/models`, `/health`, `/props`, `/tokenize`,
`/detokenize`, `/slots`, `/cache/stats`, `/metrics` (Prometheus), `/api/stats`, `/api/stats/stream`
(SSE), `/api/logs`, `/api/logs/stream`, `/api/requests` (+ `/{id}`, `POST /{id}/cancel`, `/{id}/live` SSE di una richiesta in corso), `/api/config`,
`/api/model` (+ `POST /load`, `POST /unload`),
`/` (dashboard: Dashboard con tasto per scaricare/caricare il modello, Playground che segue anche una generazione avviata altrove, Slots, Logs, Requests, Config; `serve --ui-dir web` per modificarla dal vivo,
`--capture-requests N` per tenere prompt e risposte in memoria, `--log-lines N`).

## Router

`rustico serve --router router.toml` (il modello locale è un target) o `rustico router --config
router.toml` (nessun modello). Routing per `model`, alias con fallback ordinato, retry, health check e
circuit breaker; SSE passato com'è. Solo upstream `http://`. Vedi [docs/router.example.toml](docs/router.example.toml).

## Sviluppo

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --features golden -- --ignored   # richiede i modelli e llama.cpp
```

Regole per contributori e agenti: [AGENTS.md](AGENTS.md). Attribuzioni: [THIRD_PARTY.md](THIRD_PARTY.it.md)
(il codice derivato da ggml/llama.cpp è MIT). Licenza: Apache-2.0 (come dichiarato in `Cargo.toml`).
