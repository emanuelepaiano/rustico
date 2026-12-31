<p align="center">
  <img src="docs/assets/logo.jpg" alt="rustico logo" width="160" style="border-radius: 24px;" />
</p>

<h1 align="center">rustico</h1>

<p align="center">
  <em><strong>Italiano</strong> · <a href="README.md">English</a></em><br/>
  <strong>Sito web:</strong> <a href="https://emanuelepaiano.github.io/rustico/it/">emanuelepaiano.github.io/rustico</a> ·
  <strong>Ultima release:</strong> <a href="https://github.com/emanuelepaiano/rustico/releases/latest">v0.4.0</a> ·
  <strong>Changelog:</strong> <a href="CHANGELOG.it.md">CHANGELOG.it.md</a>
</p>

**rustico** è un motore di inferenza standalone in Rust per **Qwen4-35B-A3B**, **Mistral 5 Nano (`NemoChonk-95B-A7B`)**, **DeepSeek-V4.1 (`deepseek41` + `--ple` Engram)**, **Inkling 2**, **MiniCPM**, **LFM2.5** e **Qwen3 / Qwen3-MoE**, progettato per girare al massimo delle prestazioni su GPU consumer e workstation:

- **NVIDIA CUDA (da 6 GB VRAM e DGX Spark `sm_121`):** gli esperti MoE caldi stanno in una cache VRAM, mentre gli esperti freddi girano in parallelo sulla CPU (AVX2 / AVX-512) direttamente sui blocchi GGUF quantizzati; su DGX Spark 128 GB gira 100% VRAM + MTP.
- **Intel Arc / Xe2 (SYCL, 24 GB VRAM):** tutto Qwen4 gira sul dispositivo con kernel ESIMD XMX/DPAS, e **Mistral 5 Nano 95B-A7B raggiunge 40–41,5 tok/s** fino a 200K di contesto con **`--adaptive-topk` VRAM-aware**, **Vision Pixtral** e **Continuous Batching nativo** (`--parallel 2/4`: fino a **+44,5%** di throughput aggregato, 0% overhead a singola sessione).
- **DeepSeek-V4.1 (`deepseek41`):** supporto completo `mHC` + `CSA` (sliding window + compressione temporale KV + indexer DSA gerarchico) + tabella Engram esterna `--ple` su **CUDA, SYCL, Vulkan e CPU** con cache LRU expert `--vram-budget`.
- **Server pronto per la produzione:** API compatibile OpenAI con **7 dialetti di tool-calling e thinking auto-rilevati** (Qwen4, Hermes/Qwen3, Mistral 5 / Tekken, DeepSeek V3/R1, DeepSeek-V4.1 DSML, Inkling-2, LFM2/LFM2.5), JSON schema e grammatiche GBNF, vision/multimodale, **Control Vectors / activation steering**, **multi-modello con swap su singola GPU o Dual-GPU simultaneo (`models.yaml`)**, dashboard e playground integrati, metriche Prometheus e router HTTP.

---

## Prestazioni di riferimento (v0.4.0)

Tutti i numeri sono misurati e documentati nei report datati in [`docs/bench/`](docs/bench/).

| Hardware | Modello | Decode plain | Speculative (MTP) | Prefill |
| :--- | :--- | ---: | ---: | ---: |
| **NVIDIA RTX 3060 Laptop 6 GB** (`sm_86`) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` | **50,0–55,1 tok/s** | **56,5 mediani / 63,2 picco** (`1,94×` llama.cpp a 64k) | **881–978 tok/s** (`pp7.4k`) |
| **NVIDIA RTX 3060 12 GB** (`sm_86`) | `Qwen4-35B-A3B` IQ3_S | **60,8 tok/s** | **72–78 tok/s**, **fino a 202** riscrivendo codice (`--draft-max 48`) | **1.105–1.116 tok/s** (`pp6.6k`) |
| **Intel Arc Pro B60 24 GB** (`Xe2 / SYCL`) | `Qwen4-35B-A3B-AutoRound-Q4_0` | **96,2–98,0 tok/s** | **122,5–133,0 tok/s** (**166,1 picco** su codice) | **2.233 tok/s** (`pp1024`), **1.088–1.202** su testo vero |
| **Intel Arc Pro B60 24 GB** + 38 GB RAM | `NemoChonk-Nano-95B-A7B` (MXFP4) | **40,1–41,5 tok/s** (`--adaptive-topk`, 2K–200K + Vision) | **39,0 tok/s** @ 250K · **+44,5% agg.** (`--parallel 4`) | **63–89 tok/s** |

> Il decoding speculativo (`--spec mtp --spec-force`) è **3/3 bit-identico** in modalità greedy e **statisticamente esatto** (sampling di Leviathan) a `temp > 0`.

---

## Documentazione

| Risorsa | Descrizione |
| :--- | :--- |
| 🌐 **[Sito web e Tutorial](https://emanuelepaiano.github.io/rustico/it/)** | Guide pratiche per NVIDIA 6 GB e Intel Arc Pro B60, esempi e benchmark |
| 📘 **[Guida utente](docs/GUIDA.it.md)** | Installazione, configurazione del server, tuning su altro hardware e problemi comuni |
| 🛠️ **[Documentazione tecnica](https://emanuelepaiano.github.io/rustico/it/tecnica.html)** | Architettura, planner di memoria, pipeline decode/prefill, trait `Backend` e API |
| 📖 **[Libro Architettura (PDF)](https://emanuelepaiano.github.io/rustico/assets/rustico-architettura.pdf)** | Libro PDF sui crate, diagrammi vettoriali, kernel CUDA/SYCL e benchmark |
| 🚀 **[Guida Mistral 5 Nano / NemoChonk](docs/nemochonk-dgx-spark.md)** | Intel B60 (2K–400K, Vision Pixtral, 40+ tok/s, Continuous Batching) e NVIDIA DGX Spark (`sm_121`, MTP) |
| 🔀 **[Esempi Multi-modello & Dual-GPU](docs/models-b60-swap.example.yaml)** | Swap su singola B60 ([`models-b60-swap.example.yaml`](docs/models-b60-swap.example.yaml)) e Dual-GPU simultaneo ([`models-dual-gpu.example.yaml`](docs/models-dual-gpu.example.yaml)) |
| 🧭 **[Guida Control Vectors](docs/control-vectors.md)** | Activation steering (`--control-vector`, modalità `add` e `project`) su GPU e CPU |
| 📚 **[Libri](docs/libro/)** | Guida per principianti e guida per sviluppatori verso l'AI engineering (PDF IT/EN) |
| 📋 **Documenti di progetto** | [APP.md](APP.md) (specifiche) · [MILESTONES.md](MILESTONES.md) (piano) · [PROGRESS.md](PROGRESS.md) (stato) |

---

## Installare da una release

I pacchetti precompilati Linux `x86_64` sono disponibili nella [pagina Releases](https://github.com/emanuelepaiano/rustico/releases/latest) in tre varianti: **CPU**, **CUDA (NVIDIA)** e **SYCL (Intel Arc)** (`.deb`, `.tar.gz`, `.zip`, con `SHA256SUMS`).

```bash
# Debian / Ubuntu (.deb — installare una sola variante: rustico, rustico-cuda o rustico-sycl)
sudo apt install ./rustico-cuda_0.4.0_amd64.deb

# Archivio portabile (.tar.gz)
tar xzf rustico-0.4.0-linux-x86_64-cuda.tar.gz
./rustico-0.4.0-linux-x86_64-cuda/bin/rustico --version

# Verifica checksum
sha256sum -c SHA256SUMS --ignore-missing
```

> **Requisiti runtime:** i pacchetti `cuda` richiedono il driver NVIDIA; i pacchetti `sycl` richiedono il compute runtime Intel (le librerie oneAPI sono incluse; il `.deb` è compilato su Ubuntu 24.04). Per creare i pacchetti in locale: `scripts/package-release.sh release/0.4.0 --variant cpu,cuda,sycl --format deb,tar,zip`.

---

## Quickstart

### Compilazione da sorgente

```bash
# NVIDIA CUDA (rileva GPU e architettura; usa nvcc oppure fallback NVRTC)
make check && make build

# Intel Arc / Xe2 (SYCL)
source /opt/intel/oneapi/setvars.sh
cargo build --release --features sycl -p rustico-cli

# Solo CPU, senza scheda grafica (poi `--cpu`)
cargo build --release --no-default-features --features cpu
```

### Avvio del server

**NVIDIA RTX 3060 6 GB (velocità massima con MTP e avvio a freddo rapido):**
```bash
export RUSTICO_MODELS=~/models
./target/release/rustico serve \
  --model "$RUSTICO_MODELS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
  --ctx 8192 --prefix-cache-ram 2G --spec mtp --spec-force --pre-fault
```
*(Per 64k di contesto su 6 GB di VRAM, aggiungi `--ctx 64000 --cache-type-k q4_0`.)*

**Intel Arc Pro B60 24 GB (SYCL) — Qwen4-35B-A3B:**
```bash
./target/release/rustico hw   # mostra l'indice del dispositivo SYCL
./target/release/rustico serve --sycl 0 \
  --model "$RUSTICO_MODELS/Qwen4-35B-A3B-AutoRound-Q4_0.gguf" \
  --ctx 32768 --prefix-cache-ram 4G --spec mtp --spec-force
```

**Intel Arc Pro B60 24 GB (SYCL) — Mistral 5 Nano (`NemoChonk-95B-A7B`) + Vision Pixtral (200K, ~40,5 tok/s):**
```bash
# Una tantum: estrae il vision encoder Pixtral (~3,34 GB in ~10 s) dai safetensors
./target/release/rustico convert-nemochonk \
  --src "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-safetensors" \
  --out "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mmproj.gguf" \
  --vision-only

# Avvio a 200K di contesto con Vision Pixtral e Adaptive Top-K VRAM-aware
source /opt/intel/oneapi/setvars.sh
./target/release/rustico serve --sycl 0 \
  --model "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf" \
  --mmproj "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mmproj.gguf" \
  --ctx 204800 --adaptive-topk --host 0.0.0.0 --port 8080
```
*(Solo testo alla massima velocità: `--ctx 256000 --adaptive-topk` → ~39,0 tok/s; contesti estremi: `--ctx 409600` → ~26,2 tok/s, 0 OOM; sessioni parallele: aggiungi `--parallel 2` o `--parallel 4`.)*

**DeepSeek-V4.1 (`deepseek41`) con tabella Engram esterna `--ple` (CUDA / SYCL / Vulkan / CPU):**
```bash
./target/release/rustico serve \
  --model DeepSeek-V4.1-Flash-1214-GSQ-RCO-00001-of-00006.gguf \
  --ple DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --sycl 0 --vram-budget 22G --ctx 32768
```

**Multi-modello (`models.yaml`: swap su singola GPU o Dual-GPU simultaneo):**
```bash
./target/release/rustico config check --config docs/models-b60-swap.example.yaml
./target/release/rustico serve --config docs/models-b60-swap.example.yaml
```

### Dashboard e API

Apri **<http://127.0.0.1:8080/>** per la Dashboard e il Playground integrati, oppure usa l'API compatibile OpenAI:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Ciao!"}],"max_tokens":64,"stream":true}'
```

---

## Docker

Richiede [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
MODELS_DIR=~/models MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml up --build

# Con un llama.cpp di riserva come upstream del router integrato:
FALLBACK_MODEL=piccolo.gguf MODELS_DIR=~/models MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml --profile router up --build
```

Il container gira con utente non root, volumi `/models` (sola lettura) e `/cache` (KV su disco e statistiche) e `HEALTHCHECK` su `/health`. Per le architetture CUDA: `--build-arg CUDA_ARCHS=86,89` (default `86`).

<details>
<summary><b>Windows (Docker Desktop): usare un volume nominato per i modelli</b></summary>

`rustico` mappa in memoria (`mmap`) i file GGUF (inclusa la tabella Engram). Docker Desktop per Windows serve i bind mount su 9P, dove i page fault possono bloccare indefinitamente la prima richiesta di inferenza (`wchan: p9_client_rpc`). Copia i modelli in un volume nominato nativo della VM:

```bash
docker compose -f docker/compose.yaml build
docker volume create rustico-models
docker run -d --name model-copy -v rustico-models:/dst --entrypoint sleep rustico:latest 3600
docker cp "$MODELS_DIR"/Qwen4-35B-A3B-…-00001-of-00002.gguf model-copy:/dst/
docker cp "$MODELS_DIR"/Qwen4-35B-A3B-…-00002-of-00002.gguf model-copy:/dst/
docker rm -f model-copy
MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml -f docker/compose.models-volume.yaml up -d
```

</details>

---

## Flag principali (`rustico serve`)

| Categoria | Flag | Descrizione |
| :--- | :--- | :--- |
| **Modello e GPU** | `--model`, `--alias`, `--sycl N`, `--cpu`, `--vram-budget` | Primo file GGUF (split rilevati automaticamente), selezione backend, budget VRAM (default `5.8G`) |
| **Contesto e KV** | `--ctx`, `--parallel`, `--cache-type-k/-v`, `--kv-offload` | Contesto totale, slot paralleli, tipo KV (`q8_0` default, `q4_0`, `f16`, `f32`), VRAM/RAM |
| **Cache e Avvio** | `--expert-cache`, `--prefix-cache-ram`, `--kv-disk-cache`, `--pre-fault`, `--idle-unload` | Cache esperti, prefix cache L1/L2, pre-caricamento mmap (`--pre-fault`), rilascio memoria a riposo |
| **Speculative e MoE** | `--spec ngram\|mtp\|dflash2`, `--spec-force`, `--drafter`, `--adaptive-topk` | Decoding speculativo MTP/n-gram/DFlash 2; Adaptive Top-K VRAM-aware su NemoChonk |
| **Vision e Media** | `--mmproj`, `--vision-device auto\|gpu\|cpu`, `--vision-cache-ram`, `--allow-remote-media` | Supporto multimodale immagini/video (Qwen-VL, Pixtral, Inkling2V, MiniCPM-V, LFM2-V) con cache |
| **Steering** | `--control-vector`, `--steering-mode add\|project`, `--control-vector-scale`, `--control-vector-layers` | Activation steering compatibile `llama.cpp` 100% su GPU (SYCL/CUDA) e CPU |
| **Reasoning e Template** | `--chat-template[-file]`, `--reasoning`, `--reasoning-effort`, `--reasoning-budget` | Template Jinja personalizzati e controllo dei token di pensiero (anche per richiesta) |
| **Rete e Router** | `--host`, `--port`, `--api-key`, `--router router.toml`, `--profile` | Autenticazione (`RUSTICO_API_KEY`), router HTTP multi-upstream, profili (`chat\|coding\|agent\|batch`) |

Elenco completo con `rustico serve --help`. Altri sottocomandi: `bench`, `run`, `inspect`, `hw`, `profiles`, `tune`, `tokenize`, `perplexity`, `ngram-build`, `router`, `describe`, `quantize`, `convert-nemochonk`, `convert-dflash`, `control-vector`.

---

## API HTTP e Dashboard

- **Inferenza:** `POST /v1/chat/completions`, `POST /v1/completions` (streaming, `tool_calls`, `response_format` JSON schema/object, grammatiche GBNF, `reasoning_content`, `image_url` / `video`), `POST /v1/embeddings`, `POST /v1/rerank`
- **Modello e Tokenizer:** `GET /v1/models`, `GET /health`, `GET /props`, `POST /tokenize`, `POST /detokenize`, `GET/POST /api/model[/load|/unload]`
- **Slot, Cache e Telemetria:** `/slots`, `/cache/stats`, `/metrics` (Prometheus), `/api/stats[/stream]`, `/api/logs[/stream]`, `/api/requests[/{id}/live|/cancel]`, `/api/config`, `/api/advice`
- **Web UI (`/`):** Dashboard e Playground integrati con allegati file/immagini, indicatore "Thinking…" in tempo reale, mappa cache esperti, pannello memoria e vista live delle richieste (`--ui-dir web` per modifiche dal vivo).

### Router
Avvia `rustico serve --router router.toml` (include il modello locale come target) oppure `rustico router --config router.toml` standalone. Supporta routing per modello/alias con fallback ordinato, retry, health check, circuit breaker e passthrough SSE trasparente (upstream `http://`; vedi [docs/router.example.toml](docs/router.example.toml)).

---

## Sviluppo e Licenza

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --features golden -- --ignored   # richiede modelli e llama.cpp
```

- Regole per contributori e agenti: [AGENTS.md](AGENTS.md)
- Attribuzioni terze parti: [THIRD_PARTY.it.md](THIRD_PARTY.it.md) (il codice derivato da ggml/llama.cpp è MIT)
- Licenza: **Apache-2.0** (come dichiarato in `Cargo.toml`)
