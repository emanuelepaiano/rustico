# Changelog

*[Italiano](CHANGELOG.it.md) · English*

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions: [SemVer](https://semver.org/).
The version is the one in `[workspace.package]` in `Cargo.toml` (shown by `rustico --version`).
While the major version is 0, the HTTP API and flags may change between minor versions.

## [Unreleased]

### Added
- Vulkan backend (in development, M12): `rustico-vulkan` crate, `rustico hw` lists the devices with `--features vulkan`; Q8_0 matvec verified on Intel Arc Pro B60.
- Chat template and reasoning like llama.cpp: `--chat-template[-file]`, `--chat-template-kwargs`, `--reasoning`, `--reasoning-effort`, `--reasoning-format`, `--reasoning-budget[-message]` (also per request), `reasoning_content` in responses, and a thinking budget with forced closing of `</think>`.
- Vision (experimental; GPU encoder with CPU fallback, `--cpu` to force it): `rustico-vision` crate (mmproj config, Pillow-exact preprocessing, f32 CPU encoder verified against llama.cpp), `rustico describe`, `rustico serve --mmproj` with `image_url` parts (`data:` URLs) in chats.
- `rustico serve --profile chat|coding|agent|batch` and `rustico profiles`.
- Online suggestions (`/api/advice`, dashboard card) from real requests.
- `rustico tune`: candidates from the planner, measurement on a synthetic workload of the profile, verdict with a noise margin.
- OpenAI `tool_calls` from the model's native tool syntax (Qwen4 emits <function=name> blocks with the arguments, closed by </function>): chat requests carrying `tools` return structured calls (`message.tool_calls`, streaming `delta.tool_calls`, `finish_reason: "tool_calls"`) instead of the raw syntax inside `content` (ADR-007).

## [0.1.0] — 2026-12-11

First complete version of the engine.

### Added
- GGUF reading (including split files), BPE tokenizer and chat template for Qwen4-35B-A3B, f32 CPU reference.
- CUDA backend with MoE expert offloading (VRAM cache, missing experts on the CPU), paged and
  quantized KV cache, Engram, sparse attention, DeltaNet.
- OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming,
  logprobs), slot scheduler with RAM + disk prefix cache, `/slots` and `/cache/stats`.
- Speculative decoding (n-gram and MTP, greedy only, enabled when the cost model says it pays).
- Built-in dashboard and playground (`/`), Prometheus metrics (`/metrics`), `/api/stats`.
- Router towards other engines (`router.toml`): fallback, retry, health checks, circuit breaker,
  `rustico serve --router` and `rustico router`.
- Docker image (`docker/Dockerfile`, non-root user, `/models` and `/cache` volumes,
  `HEALTHCHECK`) and `docker/compose.yaml`.

### Known issues
- Speculative decoding does not speed things up on this hardware (verification ≈ n × decode, see PROGRESS D-040).
- Router upstreams are `http://` only.
