# Changelog

*[Italiano](CHANGELOG.it.md) · English*

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions: [SemVer](https://semver.org/).
The version is the one in `[workspace.package]` in `Cargo.toml` (shown by `rustico --version`).
While the major version is 0, the HTTP API and flags may change between minor versions.

## [Unreleased]

### 🖥️ No GPU
- 🐎 **`--cpu` is now usable**: a new backend works on the quantized weights as stored, with all the tokens of a batch together. Qwen4 35B Q4_K on an 8-core laptop: generation **0.78 → 7.1–7.4 tok/s**, short prompt **0.68 → 16–22 tok/s**, 256-token prompt 44 tok/s; `serve --spec mtp` adds about 10%, with the same text. `docs/bench/2026-12-25-cpu-only.md`.
- 🧮 AVX-512 VNNI kernels for Q4_K, Q5_K and Q6_K, bit-identical to the scalar ones; the hybrid GPU path uses them for its CPU experts (RTX 3060 6 GB, Q4_K: **14.8 → 18 tok/s**).
- 🛠️ `rustico bench --cpu` and `rustico perplexity --fast`. The f32 reference is still there with `RUSTICO_CPU_REFERENCE=1`.

## [0.4.0] — 2026-12-24

### 🐿️ New model: Mistral NemoChonk Nano 95B-A7B (Preview)
- 🎉 **A second architecture, on CUDA, SYCL and Vulkan**: Mistral's 95B MoE (7B active) runs on a single 24 GB card by splitting its **44.6 GiB of experts** between device and RAM. `rustico serve` and `rustico run`, checked against llama.cpp (**top-1 13/13**, and **24/24** on a 3,010-token context).
- 📦 **`rustico convert-nemochonk`**: from Mistral's safetensors release straight to GGUF, with the MXFP4 experts kept as they are.
- 🧭 **Experts that follow the text**: the device keeps the experts in use *now*, not the ones chosen at load. On the Arc Pro B60, five different texts: **26.8 → 29.6 tok/s (+10%)**, expert uses on the device **48% → 68%**. `--expert-cache 0` turns it off.
- ⚡ **N-gram speculation (`--spec ngram`)**: greedy text identical to a run without it; code on the B60 **31 → 37–45 tok/s** once the usage statistics fit the text.
- 💾 **Experts larger than RAM**: the most used ones are read into RAM at load and the others are fetched ahead from the disk as soon as the router picks them. First reply on a 6 GB laptop with 38 GB of RAM: first token **14.3 → 4.9 s**, **5.9 → 8.7 tok/s**; loading takes 13–20 s longer.
- 🧮 **CPU kernels for the MXFP4 experts** (AVX2 and AVX-512, four rows at a time), run while the device does the rest of the layer.
- 🛠️ Mistral's reasoning (`[THINK]`), tool calls (`[TOOL_CALLS]`) and `reasoning_effort` in the OpenAI API.

### 🚀 CUDA Performance (NVIDIA RTX 3060 12 GB · `sm_86`)
- 🏎️ **Fewer GPU waits in decode**: with MTP, new text **65–70 → 72–78 tok/s** with IQ3_S and **55–57 → 61–62 tok/s** with Q4_K_M, by running the shared expert while the host routes and starting the CPU experts beside the GPU launches.
- ✍️ **Long prompt-lookup drafts (`--draft-max 48`)**: rewriting a script with one name changed goes **107 → 202 tok/s** (IQ3_S) and **92 → 144 tok/s** (Q4_K_M); new text is unchanged.
- 🧠 **Every expert in VRAM when the plan has room**: from about 16 GB with IQ3_XXS the hybrid path is skipped altogether (from the memory planner; not measured on such a card yet).

### 🔥 SYCL Performance (Intel Arc Pro B60 24 GB)
- 📚 **2× faster prefill on real, never-seen text**: 2.4k tokens **562 → 1,186 tok/s**, 11k tokens **614 → 1,202 tok/s**, 46k tokens **596 → 1,088 tok/s**. Engram rows are read ahead from the disk, and sparse attention past 2,048 tokens now runs on XMX.
- 💨 **Faster first replies**: decode **+10–23%** on code and **+16–18%** on prose for a first request.

### 🌋 Vulkan
- ↩️ **Rollback of a rejected draft from 43–49 ms to 2.4 ms** (12 layers), with the arg-max on the device; Engram rows read ahead (prefill **+8–16%**).

### 🛡️ Reliability
- 🧯 **"CUDA out of memory" no longer takes the server down**: when another program takes part of the GPU, rustico gives up cached experts and starts the prompt again.
- ⏯️ **Replies resume**: one that runs out of device memory half-way goes on from where it was; the client only sees a pause.
- 🔧 **Tool calls read as agents and models really write them**: values that quote code or whole calls stay whole, arguments take the types the tools declare, `tool_choice` is honoured, a truncated call in the history no longer fails the request, and native call tags no longer leak into the answer.
- 🔒 **Playground**: it no longer shows generations started by other clients.
- 📝 **Log**: internal warnings and errors, failed requests included, go to stderr and so to `/api/logs`.
- 🐛 `serve` with NemoChonk names the device it really runs on, and the build without a GPU backend works again.
- 🐛 Fixed an intermittent SYCL crash at start-up (concurrent device enumeration) and a missed wake-up in the CPU thread pool.

### 🐳 Docker
- 🆕 **`docker/compose.qwen4.yaml`**: Qwen4 on a 12 GB NVIDIA card with the fastest options measured, 128k context, and expert statistics saved on stop.
- ⚙️ **Faster defaults in `docker/compose.yaml`**: MTP speculation and `--pre-fault` on, `RUSTICO_CPU_SPIN_US=0` against laptop throttling, 32k context on Intel; new `CACHE_TYPE_K`, `PREFIX_CACHE_RAM`, `SPEC` and `SYCL_AOT` variables.
- 🧩 The Intel image now carries `librsycl_xl.so`, the ESIMD/DPAS kernels.

### ⚠️ Good to know
- NemoChonk is a **preview** model, and its experts want RAM: with 24 GB of VRAM about 26 GiB of them stay in RAM, so 38 GB is barely enough. With 6 GB of VRAM it runs, partly from the disk.
- With `--spec`, NemoChonk keeps the experts chosen at load, so that the text stays identical. Without it, the experts move and the same question can get a slightly different answer.
- NemoChonk takes only `--expert-cache 0`; other values are refused (use `--vram-budget` for the size).
- The MTP head of NemoChonk is not used: measured, it would gain less than 20%.

### 📦 Packages
`.deb`, `.tar.gz` and `.zip` for `cpu`, `cuda` and `sycl` (Linux x86_64). The GPU drivers (CUDA, Intel Level Zero/OpenCL) are not bundled. Checksums in `SHA256SUMS`.

## [0.3.7] — 2026-12-21

### 🚀 CUDA & Hybrid CPU/GPU Performance (NVIDIA RTX 3060 Laptop 6 GB · `sm_86`)
- 🚀 **Decode speed up to 61–63 tok/s (+82% vs baseline)** on `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`: plain decode jumped from **31.0 → 50.0–55.1 tok/s** (`+60–66%`), and `--spec mtp --spec-force` reaches **56.5 tok/s median / 61.0 tok/s peak** (`3/3` bit-identical MD5 greedy output, ~83% of Strata on standard GGUF).
- ⚡ **3.85× faster long-prompt prefill**: layer-major MoE prefill (up to 8192 tokens), `PrefillRing`, GPU `moe_route_f32`, and `StagerPool` lift 7.4k-token prefill from **253.7 → 881–978 tok/s** and `pp512@4k` from **352 → 731 tok/s (2.07×)**, with 64k VRAM safety verified at **5.59 GB (0 OOM)**.
- 🔥 **Multi-token speculative verify (`r = 0.32`)**: decode-once `vec_dot_multi` across all 11 quant types, `mmvq_grouped_multi`, fused `hc_combine_rms_norm` + `swiglu_q8_1` (−238 kernel launches/tok), AVX-512 multi-token decode-once, and an 8-core host-participating 1-barrier `ThreadPool` cut `verify k=1..4` from **100.6 → 51.1 ms**; O(1) lazy DeltaNet + `truncate_attention` slashes rollback from **26 → 0.2 ms (−99.2%)**.
- 🧠 **Fast zero-VRAM MTP draft head & smarter hybrid cache**: 65k sub-vocab `matmul_draft_top_k` (0 MiB extra VRAM), hybrid `blk.40` budgeting (+280 VRAM expert slots: 51 → 58/layer), anti-thrashing cache admission, aux-pinned `UploadWorker`, and automatic `--spec-min-p 0.5` on hybrid GPUs (with exact prefix-measurable `max_x q(x) < min_p` stopping in sampled MTP — zero bias via Leviathan sampling).
- ❄️ **Sustained laptop thermal stability & instant TTFT (`--pre-fault`)**: `RUSTICO_CPU_SPIN_US=0` default cuts CPU burn from **400% → 217%** (eliminating thermal throttling on 1,500-token Playground runs at `temp=0.7`: **54.5 tok/s** avg / **63.2 peak** at `--ctx 8192`, **50.9 tok/s** steady at `--ctx 64000 --cache-type-k q4_0`, **1.94× llama.cpp**); new `--pre-fault` flag (`MADV_WILLNEED` + sequential page touch) drops cold TTFT from **4.94 → 0.72 s**.

### 🚀 SYCL Performance & Speculative Decoding (Intel Arc Pro B60 24 GB · Xe2 / ESIMD XMX)
- 🚀 **Plain decode up to 98.0 tok/s** warm (**96.2 tok/s** median on `AutoRound-Q4_0`, beating Xenithium's 94.6–96.2 tok/s) and **ESIMD XMX/DPAS prefill at 2,233 tok/s** (`pp1024`), with `moe_dpas` running all 40 MoE layers in **2.10 ms**.
- ⚡ **MTP & Hybrid Prompt-Lookup Speculative Decoding up to 166 tok/s**: `--spec mtp --spec-force` hits **122.5 tok/s median** (**165.5 / 166.1 peak** on code, **126.3 / 128.1 peak** on prose, `3/3` bit-identical MD5 greedy output) powered by a fast 1-stage W4G128 draft head (`131k` + 128 specials, `draft_ms = 0.94 ms`), O(1) `truncate_attention`, and `MtpState::cached_last`.
- 🔥 **Exact Leviathan Speculative Sampling at `temp=0.7`**: Playground default (`temp=0.7, top_p=0.95, top_k=40`) reaches **122.4–133.0 tok/s (+64–79% vs 74.5 tok/s plain)** and **141.4–142.4 tok/s** at `temp=0.0`, with zero distribution bias.

### 👁️ Vision, Multimodal & Dashboard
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
- Dashboard: load/unload the model by hand (`GET /api/model`, `POST /api/model/load|unload`) and `--idle-unload SECONDS` to free RAM and device memory after that long without work; a request that arrives while it is unloaded loads it and waits. `GET /api/requests/{id}/live` follows a running generation live; the Refresh button is aligned with its dropdown.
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
