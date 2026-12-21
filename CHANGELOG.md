# Changelog

*[Italiano](CHANGELOG.it.md) · English*

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions: [SemVer](https://semver.org/).
The version is the one in `[workspace.package]` in `Cargo.toml` (shown by `rustico --version`).
While the major version is 0, the HTTP API and flags may change between minor versions.

## [Unreleased]

## [0.3.7] — 2026-12-21

- Vision on Intel: the image tower of `--mmproj` runs on the SYCL device (`serve --sycl N --mmproj …`), 225 image tokens in about 0.5 s instead of ~12 s on the CPU; `--vision-device auto|gpu|cpu`; the weights leave the device after each image when less than 4 GiB stay free (plan `docs/piano-vision-sycl.md`)
- Dashboard: attach files in the playground (images, text; drag, paste or 📎), kept in memory only and never stored; live "Thinking…" indicator with time, tokens and tok/s; "Running now" shows the thinking state, thinking tokens and decode tok/s (thinking tokens are decoded, and counted, like any other)
- `serve --allow-remote-media`: `http://` image URLs (public addresses only, no redirects, 20 MB, 10 s); `video` content parts as a sequence of frames with their times
- Prefix cache with images: the blocks of a prompt with images are keyed by the image content, so the next turn of a conversation about the same picture restores them (`--prefix-cache-ram`)
- `serve --vision-cache-ram` (default 256M): an image sent again is not encoded again (embeddings cached by content)

## [0.3.0] — 2026-12-19

### Added
- `scripts/package-release.sh`: builds a release branch or tag into `.deb` (`rustico`, `rustico-cuda`, `rustico-sycl`), `.tar.gz` and `.zip`, with `SHA256SUMS`; the oneAPI/CUDA shared libraries are bundled, no patchelf needed.
- `rustico quantize --experts autoround`: AutoRound W4A16 (GPTQ int4 g128) checkpoint → GGUF with Q4_0 experts (exact conversion, repeated group scales), SYCL Q4_0 matvec; MTP block read from the checkpoint (`enorm`/`hnorm` carry the +1; acceptance 9% → 32%). Perplexity +1.56% against the Q4_K GGUF (`docs/bench/2026-12-19-autoround-q4_0.md`).
- SYCL: fused hyper-connection combine+norm+q8_1 (bit identical, +0.5%), 8 lanes per row for the expert matvec forms (verify at 8 rows −12%), `RUSTICO_SYCL_NO_HC_FUSE=1` to compare.
- Greedy decoding picks the arg-max on the device: plain decode (+15%, 64.8–66.7 → 75.4–75.6 tok/s on the B60), speculative verification (+28% with `--spec ngram`) and MTP drafts (+16%) no longer download logits; `RUSTICO_VERIFY_LOGITS=1` / `RUSTICO_MTP_LOGITS=1` restore the logits path. Same greedy text.
- `tests/model_compare.rs` (two GGUFs on wikitext: perplexity, top-1, KL), `tools/xmx-probe/` (XMX/joint_matrix probe, slower than dp4a: documented negative result).
- `docs/piano-xenithium.md` §7–8: state, negative results, measuring recipes and the operational plan (E0–E6) for the large ESIMD kernels.
- `/v1/embeddings` (last-token hidden state of the chat model; measured: weak discrimination) and `/v1/rerank` (pointwise yes/no judging; ranked the right document first in the check). `Forward::forward_embed`, `Client::embed`, `Logits::Hidden`.
- Structured output: `response_format` (`json_schema`, `json_object`), llama.cpp's `json_schema` and `grammar` (GBNF) on both completion endpoints; tokens that cannot continue the grammar are removed before sampling, so the output is valid by construction. A JSON-schema-to-GBNF converter for the usual keywords, errors as a 400. About 64 tok/s on the B60 with Q4_K once a state is known. Also: a test for the four reasoning efforts.
- Dashboard: load/unload the model by hand (`GET /api/model`, `POST /api/model/load|unload`) and `--idle-unload SECONDS` to free RAM and device memory after that long without work; a request that arrives while it is unloaded loads it and waits. The playground follows a generation it did not start (`GET /api/requests/{id}/live`); the Refresh button is aligned with its dropdown.
- `rustico quantize`: BF16 safetensors checkpoint → GGUF with a template GGUF for names and metadata, `--preset b60|keep`, `--type NAME=TYPE`, `--verify`; Q8_0/Q4_K/Q5_K/Q6_K quantizers byte-identical to ggml (no imatrix) and a streaming GGUF writer. On the Arc Pro B60 the Q4_K-experts file runs at 70.9 tok/s decode (IQ3_XXS: 65.6).
- SYCL backend for Intel Arc / Xe2 (M13, `--features sycl`, `--sycl N`): the whole model on the device, integer-dot matvec for every quantized type, expert slots grouped by expert in batches, tiled GEMM for the prefill; about 66 tok/s decode and 510 tok/s prefill on an Arc Pro B60 with the IQ3_XXS model.
- DFlash 2 block drafter: `rustico convert-dflash` (safetensors → GGUF) and `--spec dflash2 --drafter FILE`; the greedy output is identical with and without it; about ×1.9 on code with `--spec-force`, slower on chat and prose.
- `rustico bench --verify N --verify-text FILE`: cost of the verification pass fed with a real text.
- Dashboard: the playground's output limit starts at 8192 tokens; a reply in progress keeps streaming when you change page and is there when you come back; the Logs page shows what each slot is doing (prefill with percentage and speed, or decode with speed and context used).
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
