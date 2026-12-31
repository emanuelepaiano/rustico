<p align="center">
  <img src="docs/assets/logo.jpg" alt="rustico logo" width="160" style="border-radius: 24px;" />
</p>

<h1 align="center">rustico</h1>

<p align="center">
  <em><a href="README.it.md">Italiano</a> · <strong>English</strong></em><br/>
  <strong>Website:</strong> <a href="https://emanuelepaiano.github.io/rustico/en/">emanuelepaiano.github.io/rustico</a> ·
  <strong>Latest release:</strong> <a href="https://github.com/emanuelepaiano/rustico/releases/latest">v0.4.0</a> ·
  <strong>Changelog:</strong> <a href="CHANGELOG.md">CHANGELOG.md</a>
</p>

**rustico** is a standalone Rust inference engine for **Qwen4-35B-A3B**, **Mistral 5 Nano (`NemoChonk-95B-A7B`)**, **DeepSeek-V4.1 (`deepseek41` + `--ple` Engram)**, **Inkling 2**, **MiniCPM**, **LFM2.5**, and **Qwen3 / Qwen3-MoE**, built to run at full speed on consumer GPUs and workstations:

- **NVIDIA CUDA (6 GB VRAM+ & DGX Spark `sm_121`):** hot MoE experts live in a VRAM cache while cold experts run in parallel on the CPU (AVX2 / AVX-512) directly on quantized GGUF blocks; 100% VRAM + MTP on 128 GB DGX Spark.
- **Intel Arc / Xe2 (SYCL, 24 GB VRAM):** full Qwen4 on-device with ESIMD XMX/DPAS kernels, and **Mistral 5 Nano 95B-A7B at 40–41.5 tok/s** up to 200K context with **VRAM-aware `--adaptive-topk`**, **Pixtral Vision**, and **native Continuous Batching** (`--parallel 2/4`: up to **+44.5%** aggregate throughput, 0% single-session overhead).
- **DeepSeek-V4.1 (`deepseek41`):** full `mHC` + `CSA` (sliding window + temporal KV compression + hierarchical DSA indexer) + `--ple` external Engram table on **CUDA, SYCL, Vulkan, and CPU** with `--vram-budget` LRU expert caching.
- **Production-ready server:** OpenAI-compatible API with **7 auto-detected tool-calling & thinking dialects** (Qwen4, Hermes/Qwen3, Mistral 5 / Tekken, DeepSeek V3/R1, DeepSeek-V4.1 DSML, Inkling-2, LFM2/LFM2.5), JSON schema & GBNF grammars, vision/multimodal, **Control Vectors / activation steering**, **multi-model single-GPU swap & dual-GPU serving (`models.yaml`)**, built-in web dashboard & playground, Prometheus metrics, and an HTTP router.

---

## Performance Highlights (v0.4.0)

All numbers are measured and backed by dated reports in [`docs/bench/`](docs/bench/).

| Hardware | Model | Plain Decode | Speculative (MTP) | Prefill |
| :--- | :--- | ---: | ---: | ---: |
| **NVIDIA RTX 3060 Laptop 6 GB** (`sm_86`) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` | **50.0–55.1 tok/s** | **56.5 median / 63.2 peak** (`1.94×` llama.cpp at 64k) | **881–978 tok/s** (`pp7.4k`) |
| **NVIDIA RTX 3060 12 GB** (`sm_86`) | `Qwen4-35B-A3B` IQ3_S | **60.8 tok/s** | **72–78 tok/s**, **up to 202** rewriting code (`--draft-max 48`) | **1,105–1,116 tok/s** (`pp6.6k`) |
| **Intel Arc Pro B60 24 GB** (`Xe2 / SYCL`) | `Qwen4-35B-A3B-AutoRound-Q4_0` | **96.2–98.0 tok/s** | **122.5–133.0 tok/s** (**166.1 peak** on code) | **2,233 tok/s** (`pp1024`), **1,088–1,202** on real text |
| **Intel Arc Pro B60 24 GB** + 38 GB RAM | `NemoChonk-Nano-95B-A7B` (MXFP4) | **40.1–41.5 tok/s** (`--adaptive-topk`, 2K–200K + Vision) | **39.0 tok/s** @ 250K · **+44.5% agg.** (`--parallel 4`) | **63–89 tok/s** |

> Speculative decoding (`--spec mtp --spec-force`) is **3/3 bit-identical** in greedy mode and **distribution-exact** (Leviathan sampling) at `temp > 0`.

---

## Documentation

| Resource | Description |
| :--- | :--- |
| 🌐 **[Website & Tutorials](https://emanuelepaiano.github.io/rustico/en/)** | Setup guides for NVIDIA 6 GB and Intel Arc Pro B60, examples, and benchmarks |
| 📘 **[User Guide](docs/GUIDA.md)** | Installation, server configuration, hardware tuning, and troubleshooting |
| 🛠️ **[Technical Documentation](https://emanuelepaiano.github.io/rustico/en/tecnica.html)** | Architecture, memory planner, decode/prefill pipelines, `Backend` trait, and APIs |
| 📖 **[Architecture Book (PDF)](https://emanuelepaiano.github.io/rustico/assets/rustico-architecture.pdf)** | Deep-dive PDF book covering all crates, diagrams, CUDA/SYCL kernels, and benchmarks |
| 🚀 **[Mistral 5 Nano / NemoChonk Guide](docs/nemochonk-dgx-spark.md)** | Intel B60 (2K–400K, Pixtral Vision, 40+ tok/s, Continuous Batching) & NVIDIA DGX Spark (`sm_121`, MTP) |
| 🔀 **[Multi-Model & Dual-GPU Examples](docs/models-b60-swap.example.yaml)** | Single-B60 auto-swap ([`models-b60-swap.example.yaml`](docs/models-b60-swap.example.yaml)) & simultaneous dual-GPU ([`models-dual-gpu.example.yaml`](docs/models-dual-gpu.example.yaml)) |
| 🧭 **[Control Vectors Guide](docs/control-vectors.md)** | Activation steering (`--control-vector`, `add` & `project` modes) on GPU/CPU |
| 📋 **Project Docs** (Italian) | [APP.md](APP.md) (specs) · [MILESTONES.md](MILESTONES.md) (plan) · [PROGRESS.md](PROGRESS.md) (status) |

---

## Install from Release

Prebuilt Linux `x86_64` packages are available on the [Releases page](https://github.com/emanuelepaiano/rustico/releases/latest) in three variants: **CPU**, **CUDA (NVIDIA)**, and **SYCL (Intel Arc)** (`.deb`, `.tar.gz`, `.zip`, plus `SHA256SUMS`).

```bash
# Debian / Ubuntu (.deb — install one variant only: rustico, rustico-cuda, or rustico-sycl)
sudo apt install ./rustico-cuda_0.4.0_amd64.deb

# Portable archive (.tar.gz)
tar xzf rustico-0.4.0-linux-x86_64-cuda.tar.gz
./rustico-0.4.0-linux-x86_64-cuda/bin/rustico --version

# Verify checksums
sha256sum -c SHA256SUMS --ignore-missing
```

> **Runtime requirements:** `cuda` packages require the NVIDIA driver; `sycl` packages require the Intel compute runtime (oneAPI libraries are bundled; `.deb` is built on Ubuntu 24.04). To package locally: `scripts/package-release.sh release/0.4.0 --variant cpu,cuda,sycl --format deb,tar,zip`.

---

## Quickstart

### Build from Source

```bash
# NVIDIA CUDA (auto-detects GPU & architecture; uses nvcc or NVRTC fallback)
make check && make build

# Intel Arc / Xe2 (SYCL)
source /opt/intel/oneapi/setvars.sh
cargo build --release --features sycl -p rustico-cli

# CPU only, no GPU needed (then `--cpu`)
cargo build --release --no-default-features --features cpu
```

### Run the Server

**NVIDIA RTX 3060 6 GB (max speed with MTP + fast cold start):**
```bash
export RUSTICO_MODELS=~/models
./target/release/rustico serve \
  --model "$RUSTICO_MODELS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
  --ctx 8192 --prefix-cache-ram 2G --spec mtp --spec-force --pre-fault
```
*(For 64k context on 6 GB VRAM, add `--ctx 64000 --cache-type-k q4_0`.)*

**Intel Arc Pro B60 24 GB (SYCL) — Qwen4-35B-A3B:**
```bash
./target/release/rustico hw   # check the SYCL device index
./target/release/rustico serve --sycl 0 \
  --model "$RUSTICO_MODELS/Qwen4-35B-A3B-AutoRound-Q4_0.gguf" \
  --ctx 32768 --prefix-cache-ram 4G --spec mtp --spec-force
```

**Intel Arc Pro B60 24 GB (SYCL) — Mistral 5 Nano (`NemoChonk-95B-A7B`) + Pixtral Vision (200K, ~40.5 tok/s):**
```bash
# One-time: extract the Pixtral vision encoder (~3.34 GB in ~10 s) from safetensors
./target/release/rustico convert-nemochonk \
  --src "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-safetensors" \
  --out "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mmproj.gguf" \
  --vision-only

# Serve at 200K context with Pixtral Vision & VRAM-aware Adaptive Top-K
source /opt/intel/oneapi/setvars.sh
./target/release/rustico serve --sycl 0 \
  --model "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf" \
  --mmproj "$RUSTICO_MODELS/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mmproj.gguf" \
  --ctx 204800 --adaptive-topk --host 0.0.0.0 --port 8080
```
*(Text-only max speed: `--ctx 256000 --adaptive-topk` → ~39.0 tok/s; extreme context: `--ctx 409600` → ~26.2 tok/s, 0 OOM; concurrent sessions: add `--parallel 2` or `--parallel 4`.)*

**DeepSeek-V4.1 (`deepseek41`) with external `--ple` Engram table (CUDA / SYCL / Vulkan / CPU):**
```bash
./target/release/rustico serve \
  --model DeepSeek-V4.1-Flash-1214-GSQ-RCO-00001-of-00006.gguf \
  --ple DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --sycl 0 --vram-budget 22G --ctx 32768
```

**Multi-model serving (single-GPU auto-swap or simultaneous Dual-GPU):**
```bash
./target/release/rustico config check --config docs/models-b60-swap.example.yaml
./target/release/rustico serve --config docs/models-b60-swap.example.yaml
```

### Use Dashboard & API

Open **<http://127.0.0.1:8080/>** for the built-in Dashboard & Playground, or call the OpenAI-compatible API:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"stream":true}'
```

---

## Docker

Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
MODELS_DIR=~/models MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml up --build

# With a fallback llama.cpp upstream via the built-in router:
FALLBACK_MODEL=small.gguf MODELS_DIR=~/models MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml --profile router up --build
```

The container runs as a non-root user with `/models` (read-only), `/cache` (disk KV & stats), and a `/health` `HEALTHCHECK`. Override CUDA targets with `--build-arg CUDA_ARCHS=86,89` (default `86`).

<details>
<summary><b>Windows (Docker Desktop): use a named volume for models</b></summary>

`rustico` memory-maps (`mmap`) GGUF files (including the Engram table). Docker Desktop for Windows exposes bind mounts over 9P, where page faults can hang indefinitely on the first inference request (`wchan: p9_client_rpc`). Copy the models into a VM-native named volume instead:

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

## Main CLI Flags (`rustico serve`)

| Category | Flags | Description |
| :--- | :--- | :--- |
| **Model & Device** | `--model`, `--alias`, `--sycl N`, `--cpu`, `--vram-budget` | GGUF entry point (splits auto-detected), backend selection, VRAM budget (default `5.8G`) |
| **Context & KV** | `--ctx`, `--parallel`, `--cache-type-k/-v`, `--kv-offload` | Total context, concurrent slots, KV quant (`q8_0` default, `q4_0`, `f16`, `f32`), VRAM/RAM placement |
| **Caching & Startup** | `--expert-cache`, `--prefix-cache-ram`, `--kv-disk-cache`, `--pre-fault`, `--idle-unload` | Expert cache, L1/L2 prefix cache, fast mmap warm-up (`--pre-fault`), idle memory release |
| **Speculative & MoE** | `--spec ngram\|mtp\|dflash2`, `--spec-force`, `--drafter`, `--adaptive-topk` | MTP/n-gram/DFlash 2 speculative decoding; VRAM-aware Adaptive Top-K pruning on NemoChonk |
| **Vision & Media** | `--mmproj`, `--vision-device auto\|gpu\|cpu`, `--vision-cache-ram`, `--allow-remote-media` | Multimodal image/video support (Qwen-VL, Pixtral, Inkling2V, MiniCPM-V, LFM2-V) with content cache |
| **Steering** | `--control-vector`, `--steering-mode add\|project`, `--control-vector-scale`, `--control-vector-layers` | `llama.cpp`-compatible activation steering on GPU (SYCL/CUDA) and CPU |
| **Reasoning & Templates** | `--chat-template[-file]`, `--reasoning`, `--reasoning-effort`, `--reasoning-budget` | Custom Jinja templates and thinking-token control (also configurable per request) |
| **Network & Routing** | `--host`, `--port`, `--api-key`, `--router router.toml`, `--profile` | Auth (`RUSTICO_API_KEY`), multi-upstream HTTP router, hardware presets (`chat\|coding\|agent\|batch`) |

Run `rustico serve --help` for the complete list. Other subcommands: `bench`, `run`, `inspect`, `hw`, `profiles`, `tune`, `tokenize`, `perplexity`, `ngram-build`, `router`, `describe`, `quantize`, `convert-nemochonk`, `convert-dflash`, `control-vector`.

---

## HTTP API & Dashboard

- **Inference:** `POST /v1/chat/completions`, `POST /v1/completions` (streaming, `tool_calls`, `response_format` JSON schema/object, GBNF `grammar`, `reasoning_content`, `image_url` / `video`), `POST /v1/embeddings`, `POST /v1/rerank`
- **Model & Tokenizer:** `GET /v1/models`, `GET /health`, `GET /props`, `POST /tokenize`, `POST /detokenize`, `GET/POST /api/model[/load|/unload]`
- **Slots, Cache & Telemetry:** `/slots`, `/cache/stats`, `/metrics` (Prometheus), `/api/stats[/stream]`, `/api/logs[/stream]`, `/api/requests[/{id}/live|/cancel]`, `/api/config`, `/api/advice`
- **Web UI (`/`):** Built-in Dashboard & Playground with file/image attachments, live thinking indicator, expert cache heatmap, memory panel, and live request follower (`--ui-dir web` for live editing).

### Router
Run `rustico serve --router router.toml` (includes the local model as a target) or standalone `rustico router --config router.toml`. Supports model/alias routing with ordered fallback, retries, health checks, circuit breakers, and transparent SSE passthrough (`http://` upstreams; see [docs/router.example.toml](docs/router.example.toml)).

---

## Development & License

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --features golden -- --ignored   # requires models & llama.cpp
```

- Contributor & agent rules: [AGENTS.md](AGENTS.md) (Italian)
- Third-party attributions: [THIRD_PARTY.md](THIRD_PARTY.md) (code derived from ggml/llama.cpp is MIT)
- License: **Apache-2.0** (as declared in `Cargo.toml`)
