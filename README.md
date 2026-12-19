# rustico

*[Italiano](README.it.md) · English*

**Website:** <https://emanuelepaiano.github.io/rustico>

An inference engine in Rust for **Qwen4-35B-A3B** (MoE) on a small GPU: the experts live in
RAM, the hot ones in a VRAM cache, and the rest runs on the CPU. Designed for a 6 GB RTX 3060,
and also running whole on an Intel Arc Pro B60 (24 GB) through SYCL.
It exposes an OpenAI-compatible API (chat, tool calls, JSON schema and grammars, embeddings), a dashboard and a router towards other engines.

**Latest release: 0.3.0** — [packages](https://github.com/emanuelepaiano/rustico/releases/latest) for Linux: `.deb` (Ubuntu/Debian), `.tar.gz` and `.zip`, in three variants: CPU, CUDA (NVIDIA) and SYCL (Intel Arc). [CHANGELOG.md](CHANGELOG.md)

**Documentation**
- [docs/GUIDA.md](docs/GUIDA.md) — installation, setup, starting the server, examples, tuning on different hardware, common problems
- [docs/tecnica.html](docs/tecnica.html) — technical documentation (architecture, memory, flows, API, extending); Italian only

Specifications: [APP.md](APP.md) · plan: [MILESTONES.md](MILESTONES.md) · status: [PROGRESS.md](PROGRESS.md) (project documents, in Italian).

## Install from a release

```bash
sudo apt install ./rustico_0.3.0_amd64.deb            # CPU; or rustico-cuda_… / rustico-sycl_… (one only)
# or: tar xzf rustico-0.3.0-linux-x86_64-cuda.tar.gz && ./rustico-0.3.0-linux-x86_64-cuda/bin/rustico --version
sha256sum -c SHA256SUMS --ignore-missing
```

The `cuda` and `sycl` packages need the NVIDIA driver or the Intel compute runtime on the system (the oneAPI
libraries are bundled). The `.deb` of `sycl` is built on Ubuntu 24.04. Build your own packages with
`scripts/package-release.sh release/0.3.0 --variant cpu,cuda,sycl --format deb,tar,zip`.

## Quickstart

Full guide, with tuning for other hardware: [docs/GUIDA.md](docs/GUIDA.md).

```bash
make check && make build                    # checks prerequisites and builds (detects GPU and architecture)
# or: cargo build --release                  # needs nvcc (otherwise NVRTC at runtime)
export RUSTICO_MODELS=~/models
./target/release/rustico serve --model $RUSTICO_MODELS/Qwen4-35B-A3B-…-00001-of-00002.gguf \
    --ctx 8192 --prefix-cache-ram 2G
```

Then open <http://127.0.0.1:8080/> (dashboard and playground) or use an OpenAI client:

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"stream":true}'
```

CPU only: `cargo build --release --no-default-features --features cpu` and `--cpu` (slow, reference).

Intel Arc / Xe2 (SYCL, the whole model on the card): `source /opt/intel/oneapi/setvars.sh`, then
`cargo build --release --features sycl -p rustico-cli`; `rustico hw` shows the device index, then
`rustico serve --sycl <index> …`. On an Arc Pro B60 (24 GB) the IQ3_XXS model runs at about 66 tok/s
(decode) and 510 tok/s (prefill), about 72–75 tok/s decode (streaming client, 2026-12-19) with a Q4_K-experts file made by `rustico quantize`, 72 with the AutoRound W4A16 checkpoint converted by `rustico quantize --experts autoround`; see [docs/GUIDA.md §7.5](docs/GUIDA.md).

## Docker

Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
MODELS_DIR=~/models MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml up --build
# with a spare llama.cpp as the router's upstream:
FALLBACK_MODEL=small.gguf … docker compose -f docker/compose.yaml --profile router up --build
```

The image has a non-root user, volumes `/models` (read-only) and `/cache` (disk KV, statistics),
and a `HEALTHCHECK` on `/health`. Kernel architectures: `--build-arg CUDA_ARCHS=86,89` (default `86`).

### Windows (Docker Desktop): models on a named volume

rustico `mmap`s the GGUF files (the Engram table in particular). Docker Desktop for Windows
serves bind mounts over 9P, whose page faults do not complete: the model *loads* (sequential
reads work) but the **first inference request hangs forever** — no error is logged and
`/health` keeps answering green (inside the container the process sits in uninterruptible
sleep, `wchan: p9_client_rpc`). Use a named volume instead — it lives on the VM-native
filesystem, where `mmap` works (and model load gets much faster):

```bash
docker compose -f docker/compose.yaml build          # build the image first
docker volume create rustico-models
docker run -d --name model-copy -v rustico-models:/dst --entrypoint sleep rustico:latest 3600
docker cp "$MODELS_DIR"/Qwen4-35B-A3B-…-00001-of-00002.gguf model-copy:/dst/
docker cp "$MODELS_DIR"/Qwen4-35B-A3B-…-00002-of-00002.gguf model-copy:/dst/
docker rm -f model-copy
MODEL_FILE=Qwen4-35B-A3B-…-00001-of-00002.gguf \
  docker compose -f docker/compose.yaml -f docker/compose.models-volume.yaml up -d
```

(`docker cp` reads the host files natively, so the copy does not go through 9P either.)

## Main flags of `rustico serve`

| Flag | Meaning |
|------|---------|
| `--model` | first `.gguf` file (split files are found automatically) |
| `--host`, `--port`, `--api-key` | network and key (`RUSTICO_API_KEY`) |
| `--ctx`, `--parallel` | total context and simultaneous sequences (they share the context) |
| `--vram-budget` | VRAM the plan may use (default `5.8G`) |
| `--expert-cache`, `--cpu-threads` | VRAM expert cache and threads for the missing ones |
| `--cache-type-k/-v` | KV type: `f32`, `f16`, `q8_0` (default), `q4_0` |
| `--kv-offload` | KV in `vram`, `ram` (pinned) or `auto` |
| `--prefix-cache-ram`, `--kv-disk-cache` | L1 (RAM) and L2 (disk) prefix cache |
| `--spec ngram\|mtp\|dflash2` | speculative decoding (greedy only; `ngram` and `mtp` turn themselves off when they do not pay). `dflash2` needs `--drafter` and pays off only on code (about ×1.9 with `--spec-force`) |
| `--drafter FILE` | DFlash 2 block drafter (GGUF from `rustico convert-dflash`), for `--spec dflash2` |
| `--idle-unload SECONDS` | drops the model (RAM and device memory) after that long without work; the next request loads it again ([guide §7.7](docs/GUIDA.md)) |
| `--sycl N` | run on the SYCL device `N` (see `rustico hw`); needs the build with `--features sycl` |
| `--router router.toml` | routes other models to other engines ([example](docs/router.example.toml)) |
| `--profile chat\|coding\|agent\|batch` | starting values for the intended use (`rustico profiles`) |
| `--alias` | model name in the API |
| `--mmproj FILE` | enables images (`image_url` with `data:` URLs); GPU encoder with CPU fallback |
| `--chat-template[-file]`, `--chat-template-kwargs` | replaces the chat template / sets its variables |
| `--reasoning on\|off`, `--reasoning-effort`, `--reasoning-format`, `--reasoning-budget N` | thinking control; the same fields can be given per request ([guide §4.6](docs/GUIDA.md)) |

All flags: `rustico serve --help`. Other commands: `bench`, `run`, `inspect`, `tokenize`,
`perplexity`, `ngram-build`, `router`, `describe` (image + prompt, experimental), `convert-dflash`
(DFlash 2 drafter from safetensors to GGUF), `quantize` (BF16 safetensors checkpoint to GGUF, see [docs/GUIDA.md §7.6](docs/GUIDA.md)).

## Endpoints

`/v1/chat/completions` and `/v1/completions` (with `response_format` json_schema / json_object, `json_schema`, `grammar`: [guide §4.7](docs/GUIDA.md)), `/v1/models`, `/health`, `/props`, `/tokenize`,
`/detokenize`, `/slots`, `/cache/stats`, `/metrics` (Prometheus), `/api/stats`, `/api/stats/stream`
(SSE), `/api/logs`, `/api/logs/stream`, `/api/requests` (+ `/{id}`, `POST /{id}/cancel`, `/{id}/live` SSE of a running request), `/api/config`,
`/api/model` (+ `POST /load`, `POST /unload`),
`/` (dashboard: Dashboard with a button to unload/load the model, Playground that also follows a generation started elsewhere, Slots, Logs, Requests, Config; `serve --ui-dir web` to edit it live,
`--capture-requests N` to keep prompts and answers in memory, `--log-lines N`).

## Router

`rustico serve --router router.toml` (the local model is a target) or `rustico router --config
router.toml` (no model). Routing by `model`, aliases with ordered fallback, retry, health checks and
circuit breaker; SSE is passed through as is. `http://` upstreams only. See [docs/router.example.toml](docs/router.example.toml).

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --features golden -- --ignored   # needs the models and llama.cpp
```

Rules for contributors and agents: [AGENTS.md](AGENTS.md) (in Italian). Attributions: [THIRD_PARTY.md](THIRD_PARTY.md)
(code derived from ggml/llama.cpp is MIT). License: Apache-2.0 (as declared in `Cargo.toml`).
