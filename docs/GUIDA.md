# A practical guide to rustico

*[Italiano](GUIDA.it.md) · English*

Installation, setup, starting the server, usage examples and tuning on different hardware.
Technical documentation (architecture, flows, API): [tecnica.html](tecnica.html) (Italian only).

> **What is measured and what is not.** The performance figures quoted are those of the reference machine
> (RTX 3060 Laptop 6 GB, i7-11800H, 38 GB DDR4-2933), saved in [bench/](bench/). The notes for
> other hardware in §7 are **reasoned sizing rules, not measurements**: verify them with
> `rustico hw` and `rustico bench` before trusting them.

## 1. Requirements

| What | Minimum | Notes |
|------|---------|-------|
| OS | Linux x86-64 | tested on Pop!_OS 24.04 |
| GPU | NVIDIA with ≥ 6 GB, driver with CUDA 12.x | tested on RTX 3060 Laptop (sm_86); other architectures with `CUDA_ARCHS` |
| RAM | 32 GB recommended | the model's experts (~11.8 GiB) live in RAM; the Engram table (20.3 GiB) stays on disk |
| Disk | ~35 GB for the model, NVMe SSD | Engram is read on demand: a slow disk slows down the first tokens |
| Toolchain | Stable Rust (edition 2024), `nvcc` (CUDA Toolkit) | without `nvcc` the kernels are compiled at runtime with NVRTC |
| Model | `Qwen4-35B-A3B` in GGUF, quant `GSQ-RCO-IQ3_XXS` (2 files) | the engine reads the hyperparameters from the metadata. Supported quants: experts IQ1_M, IQ2_*, IQ3_*, IQ4_XS, Q4_K, Q5_K, Q6_K (CPU kernels); `UD-Q4_K_M` runs at ~27–29 tok/s on this machine |

The CPU-only path (`--cpu`) needs neither a GPU nor CUDA.

## 2. Installation

The simplest way, with prerequisite checks and GPU detection:

```bash
git clone <repository-url> rustico && cd rustico
make check        # cargo, C compiler, nvcc, GPU, RAM: tells you what is missing without building
make build        # builds in release; writes target/release/rustico
make install      # (optional) copies the binary to ~/.local/bin
make help         # all commands: cpu, nvrtc, test, test-cpu, lint, fmt, docker, run-docker
```

`make build` calls [scripts/build.sh](../scripts/build.sh), which chooses on its own:

| Situation found | What it does |
|-----------------|--------------|
| NVIDIA GPU and `nvcc` | CUDA build, with the architecture read from `nvidia-smi` (e.g. `sm_86`) |
| GPU but no `nvcc` | NVRTC build: kernels are compiled at startup (slower to start) |
| no GPU | CPU-only build, run with `--cpu` |

Script options (without Make: `scripts/build.sh --help`): `--cpu`, `--nvrtc`, `--archs 86,89`, `--check`, `--install`.
Prerequisites: stable Rust (<https://rustup.rs>), a C compiler (`sudo apt install build-essential`) and, for the optimized
kernels, the CUDA Toolkit. The first build takes a few minutes (it also compiles the kernels); later ones are incremental.

By hand, if you prefer cargo:

```bash
cargo build --release                        # kernels for sm_86 (default)
CUDA_ARCHS=86,89 cargo build --release       # 30xx + 40xx (the last architecture also includes PTX for newer GPUs)
NVCC=/path/to/nvcc cargo build --release     # nvcc in a non-standard path
RUSTICO_NVRTC=1 cargo build --release        # no nvcc: kernels compiled at startup with NVRTC
cargo build --release --no-default-features  # CPU only, no CUDA
```

Check:

```bash
./target/release/rustico --version
./target/release/rustico hw          # RAM, PCIe, VRAM bandwidth of your machine
```

## 2a. Installing from a release (no build)

Every release (page *Releases* of the repository, current: **0.3.0**) has packages for Linux x86_64 in three
variants, plus `SHA256SUMS`:

| Variant | Package | For |
|---|---|---|
| `cpu` | `rustico_0.3.0_amd64.deb`, `rustico-0.3.0-linux-x86_64-cpu.tar.gz` / `.zip` | any machine, slow (reference) |
| `cuda` | `rustico-cuda_0.3.0_amd64.deb`, `…-cuda.tar.gz` / `.zip` | NVIDIA GPUs (kernels for sm_75, 80, 86, 89 and PTX for newer ones) |
| `sycl` | `rustico-sycl_0.3.0_amd64.deb`, `…-sycl.tar.gz` / `.zip` | Intel Arc / Xe2 (oneAPI libraries included) |

```bash
sha256sum -c SHA256SUMS --ignore-missing
sudo apt install ./rustico-cuda_0.3.0_amd64.deb     # installs /usr/bin/rustico; the three .deb conflict: install one
rustico --version                                    # rustico 0.3.0
# or without installing:
tar xzf rustico-0.3.0-linux-x86_64-cuda.tar.gz && ./rustico-0.3.0-linux-x86_64-cuda/bin/rustico hw
```

The packages do not contain the NVIDIA driver or the Intel compute runtime (Level Zero / OpenCL): install them
from your distribution (see [sycl-setup.md](sycl-setup.md) for Intel). The `cpu` and `cuda` packages are built on
Ubuntu 22.04 (`libc6 >= 2.35`); the `sycl` one on Ubuntu 24.04 (`libc6 >= 2.39`).

**Building the packages yourself** (from a release branch or tag, in a clean worktree):

```bash
scripts/package-release.sh release/0.3.0 --variant cpu,cuda,sycl --format deb,tar,zip --out dist
```

`cuda` needs `nvcc` (`CUDA_ARCHS` changes the architectures, default `75,80,86,89`), `sycl` needs oneAPI
(`SYCL_SETVARS`), `deb` needs `dpkg-deb` and `fakeroot`. On GitHub the workflow `.github/workflows/release.yml`
does the same when a tag `release-X.Y.Z` is pushed, and prepares a draft release to review and publish.

## 2b. Installing and trying on another machine

### Repository scripts

| Script / command | What it is for |
|------------------|----------------|
| `make help` | list of the [Makefile](../Makefile) commands |
| `make check` · `scripts/build.sh --check` | checks cargo, C compiler, `nvcc`, GPU, architecture, RAM; does not build |
| `make build` · `scripts/build.sh` | builds, choosing CUDA / NVRTC / CPU-only based on the machine |
| `make test` · `make test-cpu` | workspace tests with and without CUDA (no models needed: they use fake models) |
| `make lint` · `scripts/check.sh [--cpu]` | formatting, clippy and tests like the local CI |
| `make docker` · `make run-docker …` | image and container ([§6](#6-docker)) |
| `rustico hw` | measures the machine's RAM, PCIe and VRAM bandwidth |
| `scripts/openai_client.py` | compatibility test with the official OpenAI Python client against a running server |
| `scripts/prefix_cache_check.py` | checks that the prefix cache gives the same texts and a lower TTFT |
| `scripts/needle.py` | needle in a haystack at 16k/32k/64k (needs the WikiText corpus) |
| `scripts/spec_check.py` | speculative decoding comparison (greedy) with and without |
| `scripts/bench-llamacpp.sh`, `scripts/quant-quality.sh` | references with llama.cpp (need its build and the models) |
| `scripts/gen-*.py` | regenerate code tables from llama.cpp: only for developers |

### Sequence for a new machine

```bash
# 1. Prerequisites (Ubuntu/Debian; for CUDA you need the NVIDIA driver and NVIDIA's CUDA Toolkit)
sudo apt install build-essential git curl
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh        # then reopen the shell

# 2. Code (git clone, or rsync -a --exclude target/ from another machine)
git clone <repository-url> rustico && cd rustico

# 3. Check, build, test (without a model)
make check
make build
make test              # without a GPU: make test-cpu
./target/release/rustico hw
```

`make check` says explicitly what is missing (for example «GPU found but no nvcc: using NVRTC»). If it passes without errors and
`make test` is green, the machine is ready: only the model is left.

### Trying it with the model (smoke test)

```bash
R=/folder/with/the/gguf                    # see §3 if the second file has a non-standard name
M=$R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
./target/release/rustico inspect --model $M --vram-budget 5.8G --ctx 8192      # does the memory plan fit?
./target/release/rustico bench --model $M --pp 512 --tg 64 --ctx 8192          # base speed
./target/release/rustico serve --model $M --profile coding --port 8181 &       # server
pip install openai && python3 scripts/openai_client.py --url http://127.0.0.1:8181/v1
python3 scripts/prefix_cache_check.py --url http://127.0.0.1:8181
./target/release/rustico tune --model $M --profile coding --quick              # after stopping the server
```

The OpenAI client and prefix cache tests must finish without errors; `tune` tells you whether the profile is fine or whether a
candidate is better **on that machine**. Save the output of `rustico hw` and `bench` to compare different machines
([bench/hw.md](bench/hw.md) is the reference format).

### Copying only the binary

The `target/release/rustico` binary depends only on `libc`: CUDA and the driver are loaded at runtime and the kernels are
embedded. You can therefore copy it to another Linux x86-64 machine with a **glibc equal to or newer than** yours,
as long as the NVIDIA driver is present and the GPU architecture is among those compiled (`CUDA_ARCHS`; the last one also includes PTX
for newer GPUs). If you are not sure, build there: `make check` takes a minute.

## 3. The model

The model consists of **two files**: always point to the first, the second is found by name
(`…-00001-of-00002.gguf` → `…-00002-of-00002.gguf`). If the names do not follow the convention, add
`--split <file>`.

```bash
export RUSTICO_MODELS=$HOME/Models/Qwen4-35b-a3b         # folder with the .gguf files (never inside the repo)
M=$RUSTICO_MODELS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf

./target/release/rustico inspect --model $M              # metadata and memory budget
./target/release/rustico inspect --model $M --config     # loads all splits and checks the shapes
```

### Second file with a non-standard name

The second file is found by name only if it follows `…-00002-of-00002.gguf` in the same folder. If yours is elsewhere or is
named differently (real example: `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`), you have three equivalent ways:

```bash
R=/mnt/data/ai/models/llm/gguf/Qwen4-35b-a3b        # real folder of the files

# 1. flag
./target/release/rustico serve --model $R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --split $R/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --profile coding

# 2. environment variable (several files separated by commas)
RUSTICO_SPLIT=$R/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  ./target/release/rustico serve --model $R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --profile coding

# 3. a folder of symlinks with the expected names (this is the ~/Models solution on the development machine)
mkdir -p ~/Models/Qwen4-35b-a3b && cd ~/Models/Qwen4-35b-a3b
ln -s $R/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf .
ln -s $R/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
./target/release/rustico serve --model ~/Models/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --profile coding
```

Symlinks work on the host but **not in Docker** (see §6). Do not run the server with `sudo`: it is not needed, and the profile
caches would end up in `/root/.cache/rustico` instead of `~/.cache/rustico`.

Before starting, see where the memory will end up with your VRAM budget:

```bash
./target/release/rustico inspect --model $M --vram-budget 5.8G --ctx 8192
```

It prints the plan: resident weights, KV, workspace and how much VRAM is left for the **expert cache**.

## 4. First run

### 4.1 A generation from the command line

```bash
./target/release/rustico run --model $M --chat \
    -p "Explain in three sentences what a MoE model is." -n 200 --temp 0.7 --ctx 4096
```

`--chat` applies the model's chat template. Without `--chat` the prompt is raw text.
The first start is slow (reading the model, calibrating threads); later ones take advantage of the
system page cache.

### 4.2 The server (recommended for development)

```bash
./target/release/rustico serve --model $M \
    --host 127.0.0.1 --port 8080 \
    --ctx 16384 --vram-budget 5.8G \
    --prefix-cache-ram 2G --kv-disk-cache ~/.cache/rustico \
    --expert-stats ~/.cache/rustico/experts.bin
```

What each option does here:

| Option | Effect |
|--------|--------|
| `--ctx 16384` | total context for which the plan reserves KV (with `--parallel N` it is split among sequences) |
| `--vram-budget 5.8G` | VRAM the plan may use; the rest goes to the driver and desktop |
| `--prefix-cache-ram 2G` | reuses prompt prefixes that were already computed (system prompt, repeated documents) |
| `--kv-disk-cache DIR` | the same blocks on disk: they survive restarts |
| `--expert-stats FILE` | saves at the end of a run which experts are "hot" and preloads them at the next start |

When `listening on http://127.0.0.1:8080` appears, open **<http://127.0.0.1:8080/>**: dashboard
(charts, map of the cached experts, memory, requests; a button unloads and loads the model, §7.7) and playground (chat with token probabilities; it shows only the conversations started from that page, never the requests of other clients).

The pages (side bar; from the keyboard `g` then `d`, `p`, `s`, `l`, `r`, `c`):

- **Playground**: conversations kept in the browser, Enter to send, Stop, thinking blocks, presets. The output
  limit starts at 8192 tokens (Settings). A reply in progress is not lost when you change page: it keeps
  streaming and you find it again, with the text so far, when you come back.
- **Logs**: the server's log, live, with filters. A strip above it says what each slot is doing: while the prompt
  is evaluated `prefill 37% · 7,589 / 20,480 tokens · 410 tok/s`, then `decode · 312 tokens · 62 tok/s · context 18%`
  (`idle` when nothing runs, plus the number of queued requests).
- **Slots**, **Requests** (running ones with a cancel button), **Config**.

To use it from other machines: `--host 0.0.0.0` **and** `--api-key <key>` (or `RUSTICO_API_KEY`).
Do not expose the server without a key.

### 4.3 Calling the API

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role":"user","content":"Tell me three colors."}],
  "max_tokens": 64, "temperature": 0
}'
```

Streaming (SSE) and token probabilities:

```bash
curl -N localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role":"user","content":"Hello!"}],
  "max_tokens": 32, "stream": true, "logprobs": true, "top_logprobs": 3
}'
```

With the OpenAI Python client:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="anything")  # the key only matters with --api-key
r = c.chat.completions.create(
    model="anything",
    messages=[{"role": "user", "content": "Write a haiku about Rust."}],
    max_tokens=80, stream=True,
)
for ch in r:
    print(ch.choices[0].delta.content or "", end="", flush=True)
```

Other useful endpoints: `/v1/completions`, `/v1/models`, `/health`, `/props`, `/tokenize`, `/detokenize`,
`/slots`, `/cache/stats`, `/metrics` (Prometheus), `/api/stats`, `/api/stats/stream`.

### 4.4 Quick development checks

```bash
./target/release/rustico bench --model $M --pp 512 --tg 128 --ctx 8192              # base speed
./target/release/rustico bench --model $M --depth 0,4096,16384 --pp 512 --tg 64 --ctx 20000
curl -s localhost:8080/api/stats | python3 -m json.tool | head -40                   # server state
curl -s localhost:8080/metrics | grep -E 'tokens_total|seconds_total'
```

Reference on the development machine: decode ~34–38 tok/s at contexts from 4k to 64k, prefill
~150–180 tok/s ([bench/2026-12-10-long-context.md](bench/2026-12-10-long-context.md)). With a hot CPU the
numbers fluctuate a lot: always compare alternating A/B, not runs far apart in time.

### 4.5 Images (vision, experimental)

You need the multimodal projector file, `mmproj-*.gguf` (0.9 GB, separate from the model). The vision encoder runs on the **GPU** (weights
loaded for each image, up to 1 GiB of VRAM, ~1 s for a photo of ~200 tokens); with `--cpu`, without CUDA or if VRAM is not enough
it falls back to the CPU (~12 s and 2 GB of RAM per image).

```bash
# A single image from the command line
./target/release/rustico describe --model $M --mmproj /path/to/mmproj-BF16.gguf \
    --image photo.png -p "What is in the photo?"

# Server: accepts image_url parts in chats (base64 data: URLs; http:// ones only with --allow-remote-media)
./target/release/rustico serve --model $M --mmproj /path/to/mmproj-BF16.gguf --profile coding
B64=$(base64 -w0 photo.png)
cat > req.json <<JSON
{"messages":[{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/png;base64,$B64"}},
  {"type":"text","text":"Describe the image."}]}],"max_tokens":300}
JSON
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d @req.json
```

Formats: PNG and JPEG; sides are brought to multiples of 32 (from 8 to 2116 tokens per image). The slot is emptied at the end of a request with images.

- **Where the tower runs** (`--vision-device auto|gpu|cpu`): on the GPU of the model (CUDA, or Intel with `--sycl N`: 225 image
  tokens in about 0.5 s on a B60, against ~12 s on the CPU). On SYCL the weights (0.9 GB) stay on the device only while 4 GiB remain free.
- **Same picture again** (`--vision-cache-ram`, default 256M): the embeddings are cached by the content of the file, so the next turn is not
  encoded again; with `--prefix-cache-ram` the blocks of the prompt that contain the image are cached too (keyed by the image's content),
  and a conversation about one photo only processes the new text.
- **URLs**: `data:` always. `http://` URLs only with `--allow-remote-media`: the server fetches only **public** addresses (loopback, private,
  link-local, CGNAT and cloud-metadata ranges are refused), without redirects, up to 20 MB and 10 s. `https://` is not supported (no TLS client in the build).
- **Video** (as frames): `{"type":"video","frames":[url,…],"fps":2}` (up to 32 frames) becomes a sequence of images, each preceded by its
  time (`<0.5 seconds>`); the container is not decoded, you extract the frames (e.g. with `ffmpeg`).

### 4.6 Chat template and reasoning

Like llama.cpp: the model's template can be replaced, given variables, and you control how much the model "thinks". The options apply to `serve` (server defaults), `run --chat` and `tokenize --chat` (which prints the rendered prompt: the quickest way to see the effect).

| Flag | Effect |
|---|---|
| `--chat-template TEXT` / `--chat-template-file FILE` | use this Jinja template instead of the GGUF's (`chatml` is included) |
| `--chat-template-kwargs '{"enable_thinking":false}'` | extra template variables (JSON); those in the request override them |
| `--reasoning on\|off\|auto` | sets `enable_thinking` (auto: the template decides) |
| `--reasoning-effort low\|high\|xhigh\|off` | effort for templates that support it (also OpenAI's `none`, `minimal`, `medium`, mapped to `off`, `low`, `high`) |
| `--reasoning-format auto\|deepseek\|none` | `none` leaves the thinking in `content`; the others move it to `reasoning_content` (default) |
| `--reasoning-budget N` | maximum thinking tokens: `-1` unlimited (default), `0` no thinking, `N` the server closes the `</think>` block when they are used up and the model continues with the answer (`serve` only) |
| `--reasoning-budget-message TEXT` | sentence written before `</think>` when the budget runs out |

From the harness (client) the same controls go in the body of `/v1/chat/completions`, and take precedence over the server defaults:

```json
{"messages": [...],
 "reasoning_effort": "low",              // also "off", "high", "xhigh"
 "reasoning_budget": 256,                 // alias: thinking_budget_tokens; -1 unlimited, 0 off
 "reasoning_format": "deepseek",          // or "none"
 "enable_thinking": false,                // shortcut for chat_template_kwargs.enable_thinking
 "chat_template_kwargs": {"preserve_thinking": false}}
```

The response carries `message.reasoning_content` (and, when streaming, `delta.reasoning_content`) separate from `content`. When you send the history back, the `reasoning_content` field of the model's messages is read by the template. The budget counts the generated thinking tokens; thinking forced to close counts as completion in `usage`.

### 4.7 Structured output (JSON schema and grammars)

The output can be forced to follow a grammar: at every token the tokens that cannot continue it are removed before sampling, so the text is valid by construction (and the request ends by itself once the grammar is complete). Three ways to ask, on `/v1/chat/completions` and `/v1/completions`:

| Field | Meaning |
|-------|---------|
| `response_format: {"type":"json_schema","json_schema":{"schema":{…}}}` | OpenAI's form: output that follows the schema |
| `response_format: {"type":"json_object"}` | any JSON object |
| `json_schema: {…}` | llama.cpp's extension: the schema itself |
| `grammar: "root ::= …"` | llama.cpp's extension: GBNF text, start rule `root` |

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"Describe Rome."}], "temperature":0,
  "response_format":{"type":"json_schema","json_schema":{"name":"city","schema":{
    "type":"object","properties":{"city":{"type":"string"},"landmarks":{"type":"array","items":{"type":"string"},"maxItems":4}},
    "required":["city","landmarks"]}}}}'
```

- **Schemas:** `type` (also a list), `properties` and `required` (written in the order the schema lists them; no extra properties), `items` with `minItems` / `maxItems`, `enum` / `const`, `anyOf` / `oneOf`, `allOf` with one member, `$ref` into `#/$defs` / `#/definitions` (recursion included), string `minLength` / `maxLength`. `pattern`, `format` and numeric bounds are not enforced; an unsupported keyword that changes validity (a `type` we do not know, `allOf` with several members, an external `$ref`) is a 400 with the reason, like a broken grammar.
- **GBNF:** llama.cpp's syntax (rules, literals, `[a-z]` classes, groups, `* + ? {m,n}`, `.`, comments), working on bytes: classes hold ASCII characters, a negated class takes any non-ASCII byte, a non-ASCII literal is its UTF-8 bytes.
- **Thinking:** a constrained output starts at the first token, so when you do not say how to think (`enable_thinking`, `reasoning_effort`) the server turns thinking off for these requests; otherwise the grammar would apply to the thoughts.
- **Cost:** the first time a grammar visits a state, the allowed tokens are computed from the whole vocabulary (about 10 s for the generic `json_object` over 300 tokens, 2 s for a small schema on the B60); states and masks are kept, so later tokens and requests with the same grammar run at the normal speed (64 tok/s on the B60 with Q4_K).

### 4.8 Embeddings and reranking

`POST /v1/embeddings` (OpenAI's form: `input` as a string, a list of strings, token ids or a list of those; `encoding_format` `float` / `base64`; `dimensions` cuts the vector; `normalize`, default true) and `POST /v1/rerank` (also `/rerank`; Cohere / Jina form: `query`, `documents`, `top_n`, `return_documents`, optional `instruction`). Both use the chat model itself, so there is nothing to download.

- **Embeddings:** the text plus an end-of-text token goes through the model and the vector is the final hidden state of that last token (llama.cpp's `--pooling last`), 2048 numbers. **Measured on the RTX 3060 with Q4_K: the vectors barely tell texts apart** (cosine 0.763 between "cat on the mat" and "kitten on a rug", 0.762 between the cat and "quarterly revenue"), because a generative model is not trained for this. The endpoint is there for compatibility; for search use a dedicated embedding model behind the router (`/v1/embeddings` is forwarded when a router is configured).
- **Rerank:** each document is judged in a chat turn with thinking off ("does the document answer the query? yes / no") and the score is P(yes) / (P(yes) + P(no)) of the first token. On the same model it ranked the right document first (0.57 against 0.02 and 0.001). One request per document, up to 128; the common head is served by the prefix cache.

### 4.9 Tool calls

Send `tools` in a `/v1/chat/completions` request and the template renders them into the prompt; the model answers with its native call syntax (Qwen4: a <function=name> block, the arguments, </function>) and the server parses it into the OpenAI shape. Calls leave `content` — the prose around them stays — `finish_reason` becomes `tool_calls`, and streaming sends `delta.tool_calls` chunks (`index`, an `id` like `call_0`, `function.name`, `function.arguments` as the model wrote them).

```json
{"messages": [{"role": "user", "content": "Weather in Rome?"}],
 "tools": [{"type": "function",
            "function": {"name": "get_weather",
                         "parameters": {"type": "object",
                                        "properties": {"city": {"type": "string"}},
                                        "required": ["city"]}}}],
 "max_tokens": 200}
```

The answer comes back as:

```json
{"role": "assistant", "content": "Sure!",
 "tool_calls": [{"index": 0, "id": "x3k9q0a7c", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]}
```

Continue the conversation with a `role: "tool"` message carrying the result, as the OpenAI convention does.

`tool_choice` takes `auto`, `none` (the tools stay out of the prompt), `required` or a named function: for the last two the server writes the start of the call itself and turns the thinking off (not together with a grammar). Values take the types the tool's schema declares; a slightly misspelt tool name is corrected when only one tool fits. An example of the syntax in a code block or between backticks stays text. An answer cut by `max_tokens` ends with `length` even if it holds calls; an unclosed call stays literal text in `content`. Control tokens quoted in a message (`<|im_end|>`, `<tool_call>`, …) are read as text. `/v1/completions` never parses tools. (ADR-007)

## 4b. Usage profiles (`--profile`)

A profile sets the flags that depend on **how** you use the server. The flags you write always win.

```bash
./target/release/rustico profiles          # table of profiles
./target/release/rustico serve --model $M --profile coding
./target/release/rustico serve --model $M --profile coding --ctx 20000   # your --ctx wins
```

| Profile | `--ctx` | `--parallel` | prefix cache RAM | disk tier | For |
|---------|--------:|-------------:|-----------------:|:---------:|-----|
| `chat` | 16384 | 1 | 1G | no | short prompts, growing history |
| `coding` | 32768 | 1 | 4G | yes | repository files, repeated prefixes |
| `agent` | 32768 | 2 | 4G | yes | fixed system prompt and tools, many calls, some in parallel |
| `batch` | 16384 | 4 | 1G | no | many independent requests |

Each profile also sets `--max-queue` and `--expert-stats` (in `$RUSTICO_CACHE`, default `~/.cache/rustico`,
which is also where the disk tier goes). The RAM cache is capped at 1/8 of the available memory; below 256 MiB it
switches off, and the disk tier with it. At startup the server prints what it set. They are **reasoned starting
points**, not the result of tuning: automatic tuning is planned (M14).

### Downloading a model and starting it with the coding profile

rustico supports the GGUF architecture **`qwen4exp`** (Qwen4-35B-A3B): any other model will not load. The
reference quant is `GSQ-RCO-IQ3_XXS`; alternatively the `unsloth/Qwen4-35B-A3B-GGUF` quants (for example
`UD-Q4_K_M`, ~35 GB, better quality and less fast). Check the exact file names on the model page.

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-Q4_K_M*" --local-dir $RUSTICO_MODELS
```

```bash
M=$RUSTICO_MODELS/<first-file>-00001-of-0000N.gguf        # if it is split, the first one; the others are found automatically
./target/release/rustico inspect --model $M --config      # confirms the architecture and the shapes
./target/release/rustico serve --model $M --profile coding --vram-budget 5.8G
```

For a coding client (editor, agent) point to `http://127.0.0.1:8080/v1`. The first start creates
`~/.cache/rustico/`; from the second, the expert cache starts already warm and the prefixes of re-read files
are picked up from the prefix cache instead of being reprocessed.

### Automatic tuning (`rustico tune`)

`tune` chooses the flags for a profile by **measuring**:

```bash
./target/release/rustico tune --model $M --profile coding --plan-only   # only the planner's candidates
./target/release/rustico tune --model $M --profile coding --quick       # quick measurement (2 candidates)
./target/release/rustico tune --model $M --profile coding               # full measurement (up to 4)
./target/release/rustico tune --model $M --profile agent -- --cpu-threads 8   # flags passed to every candidate
```

How it works:

1. The **planner** (no model loaded) proposes candidates and discards those that do not fit: the profile as it is,
   KV `q4_0` if it frees VRAM for the experts (≥ 8%), a larger VRAM budget if the GPU has more than 1 GiB of margin,
   `--batch 1024` for coding and agent.
2. Each candidate runs as a real `rustico serve` (**fresh** caches, so none starts from another's warm state) and
   receives a synthetic workload for the profile (turn-based chat, repeated repository, an agent's calls with some in parallel,
   independent requests), measured with the server's timings: tok/s, prefill of requests that should find the cache,
   prefix cache hits, parallel throughput.
3. The starting profile is measured **twice** (at the beginning and at the end): the difference is the noise (throttling).
   A candidate wins only if it beats the profile by more than the noise and by 5%; otherwise the verdict is "keep the profile".
4. It prints the command line and writes a report (`$RUSTICO_CACHE`, or `--out`) to copy into `docs/bench/`.

The score weights what matters for the profile: chat (decode 50%, warm prefill 50%), coding (30/70), agent
(25/35/40 with parallel throughput), batch (throughput only). The workload is **synthetic** (repeated code-like text):
it measures speed and caches, not the quality of the answers. It takes a few minutes per candidate; during measurement do not use
the GPU for anything else and fix the power profile (see §7.4).

### Suggestions from the running server

While the server works, the dashboard shows a **Suggestions** card (and `GET /api/advice` the same list as JSON)
when real requests point to a flag to change. Each suggestion carries the evidence (real numbers) and stays quiet until
there is enough: at least one minute of uptime and 10 completed requests.

| Rule | Fires when | Suggests |
|------|------------|----------|
| `ram-low` | available RAM < 2 GiB or < 5% | reduce `--prefix-cache-ram`, close other programs (swap risk) |
| `rejected` | requests rejected with 429 | `--max-queue`, `--parallel` |
| `queueing` | median wait for a slot > 2 s | `--parallel N+1` (and `--ctx` if the longest prompt does not fit in N+1 slots) |
| `context-pressure` | requests ended by context, or ≥ 20% within 10% of the limit | larger `--ctx` or less `--parallel` |
| `prefix-cache-off` | cache off, median prompt ≥ 1000 tokens and < 30% reused | `--prefix-cache-ram`, `--kv-disk-cache` |
| `prefix-cache-full` | RAM cache at 90%+ with many evictions | more `--prefix-cache-ram` or the disk tier |
| `expert-cache-cold` | < 60% of expert bytes from the VRAM cache (after ≥ 2 GiB of traffic) | `--expert-stats`, smaller `--ctx`, KV `q4_0`, `rustico tune` |

They are **hints, not measurements**: they do not know whether your requests really share a prefix. To decide with numbers use `rustico tune`.

## 4c. Several models and agentic clients

### 4c.1 `serve --config models.yaml`

One process, several models, llama-swap style. Start from [config.example.yaml](config.example.yaml) and check it before starting:

```bash
./target/release/rustico config check --config models.yaml          # errors, warnings, memory estimate
./target/release/rustico serve --config models.yaml
```

- A request names its model in `model` (id, alias or **route**). The model is loaded on demand; requests for a model that is loading wait for it.
- Models of a group with `swap: true` share one device: asking for another model unloads the one on it (requests in flight get up to `drain_timeout_s`, then they are cancelled). `pinned: true` keeps a model on the device: asking for another model of its group answers 409.
- A model not used for `ttl_s` seconds is unloaded (`default_ttl_s`, `0` = never).
- Before a swap the server checks that the device got its memory back (warning under 98% of the empty-group value, refusal under 90%).
- Routes (`routes:`) give a name to a model plus defaults (`temperature`, `top_p`, `enable_thinking`, `system_prompt`) that fill only what the request leaves out.
- `GET /v1/models` lists every name with its state; `GET /api/models` adds groups and device memory. `POST /api/models/load` and `/api/models/unload` take `{"model": "name"}`. `POST /api/config/reload` re-reads the file and replaces the **routes**; models added, removed or with other options are listed in `restart_needed` and need a restart.
- `http://host:8182/models` is a small page with the same controls. `upstreams:` and a per-route `tool_parser` are accepted but not applied yet.

### 4c.2 Clients

Every client below talks to the same server; with `--api-key KEY` give the same key to the client. The payloads of these clients are reproduced by the tests in `crates/rustico-server/src/client_compat.rs` (tool calls, streaming, tool results in the next turn, errors); **the clients themselves have not been run against a real session yet**, so treat the settings as a starting point.

| Client | Protocol | Settings |
|---|---|---|
| Claude Code | Anthropic `/v1/messages` | `ANTHROPIC_BASE_URL=http://127.0.0.1:8182`, `ANTHROPIC_AUTH_TOKEN=KEY` (any text without `--api-key`), `ANTHROPIC_MODEL=<name>` |
| OpenCode | OpenAI chat | an OpenAI-compatible provider in `opencode.json` with `baseURL` `http://127.0.0.1:8182/v1`, the key and the model names from `/v1/models` |
| Goose | OpenAI chat | provider `openai`, `OPENAI_HOST=http://127.0.0.1:8182`, `OPENAI_API_KEY=KEY`, the model name |
| `dsh` | OpenAI chat with `reasoning_content` | base URL `http://127.0.0.1:8182/v1`, key, model name; the reasoning of earlier turns is accepted back |
| OpenWebUI | OpenAI chat | `OPENAI_API_BASE_URL=http://host:8182/v1`, `OPENAI_API_KEY=KEY`; start the server with `--cors-origin '*'` (or the page's origin) for browser access |

Tips: with tool-calling clients keep `--ctx` large enough for the client's system prompt (Claude Code sends tens of thousands of tokens), and give the agent model a route with `enable_thinking: false` if its turns are too slow.

## 5. Router to other engines

To send other models to llama.cpp, vLLM, Ollama or an OpenAI-compatible API over HTTP:

```bash
cp docs/router.example.toml router.toml        # edit upstreams and aliases
./target/release/rustico serve --model $M --router router.toml          # the local model is one target
./target/release/rustico router --config router.toml --port 8081        # router alone, without a model
```

Details (priorities, weights, fallback, health checks, circuit breaker) in the comments of
[router.example.toml](router.example.toml). Upstreams must be `http://`.

## 6. Docker

You need the NVIDIA Container Toolkit and your user in the `docker` group (after `usermod -aG docker $USER` a new login is required).

```bash
docker build -f docker/Dockerfile -t rustico .        # the first time it downloads ~3 GB and builds: several minutes
docker run --rm --gpus all rustico --version
```

**Mind the model files.** Inside the container only what you mount exists. If your `.gguf` files are *symlinks*
to another folder (as in `~/Models`), mounting the folder of links is not enough: the links point to paths that
do not exist in the container. Mount the **real** folder and, if the second file is not named `…-00002-of-00002.gguf`,
indicate it with `--split`:

```bash
docker run --rm --gpus all -p 8080:8080 \
  -v /real/path/Qwen4-35b-a3b:/models:ro -v rustico-cache:/cache \
  rustico serve --model /models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --split /models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --host 0.0.0.0 --profile coding
```

With the development machine's paths:

```bash
R=/mnt/data/ai/models/llm/gguf/Qwen4-35b-a3b
docker run --rm --gpus all -p 8080:8080 -v $R:/models:ro -v rustico-cache:/cache \
  rustico serve --model /models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --split /models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --host 0.0.0.0 --profile coding
```

Then, from another tab: `curl -s localhost:8080/health`; after about 3 minutes `docker ps` shows `(healthy)`.

The container user's `HOME` is `/cache`: profile and expert caches stay in the `rustico-cache` volume.

With compose:

```bash
MODELS_DIR=/real/path/Qwen4-35b-a3b \
MODEL_FILE=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
RUSTICO_SPLIT=/models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  docker compose -f docker/compose.yaml up --build
```

`RUSTICO_SPLIT` (path *inside the container*) is only needed if the second file has a non-standard name; `RUSTICO_API_KEY`
sets the key. Other variables: `PORT`, `CTX`, `CUDA_ARCHS`, `FALLBACK_MODEL` (with `--profile router`).

**Qwen4 on a 12 GB card**, with the fastest options measured (MTP, `--draft-max 48`, 128k context):

```bash
cp docker/.env.qwen4.example docker/.env.qwen4        # then set your paths
docker compose -f docker/compose.qwen4.yaml --env-file docker/.env.qwen4 up -d --build
```

Stop it with the same command and `stop`: the compose sends SIGINT, on which rustico saves the expert statistics.

## 7. Setup and tuning on different hardware

### 7.1 Method (applies everywhere)

1. **Measure the machine**: `rustico hw` (RAM bandwidth by thread count, PCIe H2D/D2H, VRAM).
   `rustico hw --scan-gib 24` reveals RAM regions with different bandwidth (asymmetric DIMMs).
2. **Look at the plan**: `rustico inspect --model $M --vram-budget <X> --ctx <N>`.
3. **Measure the baseline**: `rustico bench` with the context you will really use.
4. **Change one thing at a time** and repeat the bench, alternating A/B.
5. **Look at the dashboard**: expert cache hit rate, experts on CPU, memory, throttling.

### 7.2 Levers and what they do

| Lever | When to raise / lower it | Cost |
|-------|--------------------------|------|
| `--vram-budget` | raise it while `nvidia-smi` shows margin (~0.3–0.5 GB for driver/desktop); lower it if you see OOM or if the desktop uses the GPU | more budget = more expert cache = higher hit rate |
| `--ctx` | only as much as needed: the KV grows with context and takes space from the expert cache | long context = less VRAM for experts |
| `--cache-type-k/-v` | `q8_0` (default) is the compromise; `q4_0` halves the KV; `f16` only if you have VRAM to spare | quality vs VRAM |
| `--kv-offload ram` | contexts beyond VRAM (decode reads the KV over PCIe) | slower decode, context limited by RAM |
| `--expert-cache` | limits the expert cache (default: every expert in VRAM if they all fit, else everything the plan leaves) | use it to reserve VRAM for something else. NemoChonk takes only `0`: the experts chosen at load stay, instead of following the text |
| `--cpu-threads` | default calibrated at startup; try 6–8 if RAM bandwidth saturates with few threads | too many threads = thermal throttling with no gain |
| `--expert-stats FILE` | always, on a machine that restarts: starts with the cache already "warm" | a small file |
| `--hugepages` | plenty of RAM and a kernel with THP: fewer TLB misses on experts | extra anonymous memory (copy from the GGUF) |
| `--mlock` | prevents the experts from swapping | needs a high `ulimit -l` and free RAM |
| `--prefix-cache-ram`, `--kv-disk-cache` | prompts with repeated prefixes | RAM/disk; ~63 MB of recurrent state per block |
| `--parallel N` | more simultaneous users | each sequence has ctx/N and a DeltaNet state (~65 MB) |
| `--engram-cache` | RAM for the Engram rows read from disk (default 256M) | raise it if you have RAM and a slow disk |
| `--batch`, `--prefill-gpu-min-tokens` | prefill: chunk size and the threshold above which experts go to the GPU | calibrated defaults; touch only with a bench in hand |
| `--idle-unload SECONDS` | drops the model after that long without work; the next request reloads it (§7.7) | frees RAM and VRAM for other jobs; a reload costs 8–22 s |
| `--spec ngram\|mtp` | greedy output only and only to experiment | **does not speed things up on this hardware** (D-040): leave it off |
| `--spec dflash2 --drafter FILE` | greedy output only, code generation | on the Intel B60 about ×1.9 on code with `--spec-force`, but ×0.6–0.7 on chat and prose, and 3–5 tok/s lost even when it does not draft: leave it off for general use |

### 7.3 Starting profiles (estimates, to be verified)

| Hardware | Starting point | What to expect |
|----------|----------------|----------------|
| **6 GB VRAM, 32–38 GB RAM** (reference, measured) | `--vram-budget 5.8G --ctx 16384 --cache-type-k q8_0 --expert-stats …` | decode 34–38 tok/s |
| **8–12 GB VRAM** | `--vram-budget` = VRAM − 0.4G, the rest the same | larger expert cache → higher hit rate, less CPU work; the gain grows until the cache covers the hot experts |
| **24 GB VRAM** | budget ~23G; consider `--cache-type-k f16` and a large `--ctx` | most experts in VRAM; the bottleneck moves from the CPU to the GPU |
| **RAM < 24 GB** | small `--engram-cache`, no `--hugepages`/`--mlock`, low `--prefix-cache-ram` | the experts (~11.8 GiB) must stay in the page cache: if RAM is not enough the system will swap and slow down a lot |
| **Slow disk (HDD/SATA)** | `--engram-cache` as high as possible, warm up with a first request | the first tokens of every new context cost Engram reads |
| **Slow PCIe (x4, eGPU)** | do not touch the prefill threshold (it recalibrates itself) | prefill with expert upload costs more |
| **CPU without AVX-512** | nothing to do: the AVX2 path exists, chosen at runtime | a bit slower on CPU experts |
| **CPU only** | `--no-default-features` build, `serve --cpu --spec mtp`; one thread per physical core, `--cpu-threads` to change it; the whole model but the Engram table should fit in RAM | bound by RAM bandwidth: 7–8 tok/s on a laptop with ~19 GB/s (`docs/bench/2026-12-25-cpu-only.md`). `RUSTICO_CPU_REFERENCE=1` runs the slow f32 reference instead, to tell a numerical difference from a bug |

RAM bandwidth: decode reads the missing experts from RAM, so it depends on bandwidth. A
single-channel machine already saturates with 1–2 threads (~20 GB/s on the reference): more threads do not help. A
dual-channel (or more) machine scales better. `rustico hw` shows you.

### 7.4 Heat and power (matters as much as the flags)

On the reference laptop the same configuration goes from 17 to 31 tok/s depending on
throttling. For repeatable measurements: *Performance* power profile, `performance` CPU governor,
fans at maximum. For normal use feel free to leave it on automatic, but know that the numbers fluctuate.

```bash
cpupower frequency-set -g performance      # or the desktop environment's "Performance" profile
```

### 7.5 Other GPUs

Besides CUDA there are two backends for other hardware (no CUDA types outside `rustico-cuda`): **Vulkan** (M12) and
**SYCL** for Intel Arc/Xe2 (M13); ROCm is not done yet ([ADR-004](adr/ADR-004-second-backend.md),
[ADR-005](adr/ADR-005-intel-stack.md)).

SYCL is the faster one on the Intel Arc Pro B60 (24 GB): the whole model sits on the card, about 66 tok/s decode and
510 tok/s prefill with the IQ3_XXS model. Build with `source /opt/intel/oneapi/setvars.sh` and
`cargo build --release --features sycl -p rustico-cli`; `rustico hw` lists the devices (the index differs between
Level Zero and OpenCL), then `rustico serve --sycl <index> …`.

Measured 2026-12-19 with `scripts/stream_bench.py` (median per user, greedy): Q4_K-experts file 72–75 tok/s (64–67 before the arg-max
was moved to the device), AutoRound Q4_0 experts 72.5; `--spec mtp` accepts 32% of the drafts and does not beat plain decode yet
(`docs/bench/2026-12-19-verify-argmax.md`, `docs/bench/2026-12-19-autoround-q4_0.md`). The IQ3_XXS figures above predate that change.

Which quantization to choose on this card: the k-quants (Q4_K, Q5_K, Q6_K, Q8_0) are read at 330–400 GB/s, the IQ
types (IQ1–IQ4_XS) at 160–210 GB/s, so a 4-bit file made of Q4_K/Q5_K experts and a Q5_K/Q6_K trunk should beat
one with IQ4_XS experts or a Q8_0 trunk ([measurements](bench/2026-12-18-b60-quant-types.md)). `Q3_K` and `Q2_K`
tensors are not supported yet, so the files that contain them do not load.

### 7.6 Making your own quantization (`rustico quantize`)

For the Intel B60 the fastest file is the one with Q4_K experts (see 7.5). None of the published files has them, so
rustico can make it from the BF16 checkpoint (the safetensors of `Qwen/Qwen4-35B-A3B`, about 114 GB):

```bash
rustico quantize --src ~/models/Qwen4-35B-A3B-safetensors \
    --template $MODELS/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --preset b60 --out ~/models/Qwen4-35B-A3B-B60-Q4_K/Qwen4-35B-A3B-B60-Q4_K-00001-of-00002.gguf
```

- `--template` is the first file of any existing quantization of the same model: it provides names, shapes, order and
  metadata (tokenizer included). The checkpoint's tensors are renamed, fused (`attn_qkv_gate`, `ssm_beta_alpha`,
  `hc_*_down_inject`), split per expert, `+1` is added to the norms and the value heads are regrouped, exactly as the
  template has them. The second file of the model (the n-gram table) is not touched: link or copy it next to the new
  one with the name `…-00002-of-00002.gguf`.
- `--preset b60`: experts Q4_K, the rest of the matrices Q5_K, `output` Q6_K; norms, router and state stay in
  F32/BF16. `--preset keep` keeps the template's type where the quantizer can write it (Q8_0, Q4_K, Q5_K, Q6_K).
  Overrides, first match wins: `--type ffn_down_exps=q5_k --type blk.0.=q6_k`.
- `--verify` writes nothing: it rebuilds every tensor and compares it with the template (identical to the bit where the
  template is BF16/F32, within the template's quantization error elsewhere). Use it before trusting a new recipe.
- The MTP head (`blk.40`) is copied from the template (`--mtp checkpoint` rebuilds it, unverified): the template's
  weights differ from the checkpoint's.
- No importance matrix is used (none exists for this model). The Q8_0, Q4_K, Q5_K and Q6_K blocks are byte-identical
  to what ggml's `quantize` writes without an imatrix. Time: about 22 minutes on 12 threads; peak memory a few GB.
- Result on the Arc Pro B60: 21.4 GB, 20.2 GB of device memory, **70.9 tok/s** decode (65.6 with IQ3_XXS) and 463 tok/s
  prefill (511). Quality against IQ3_XXS has not been measured yet.

### 7.7 Unloading the model (`--idle-unload`)

The server can drop the model while it keeps running: the dashboard has a **Unload model / Load model** button, `POST /api/model/unload` and `POST /api/model/load` do the same, and `--idle-unload SECONDS` unloads it after that long without work (`300` = 5 minutes, `0.3` = 300 ms; off by default). Unloading stops the running requests, frees the device memory and the RAM (the page cache of the model files too). The next request loads it again and waits for it; a load takes about 8–22 s on the B60 with the Q4_K model, and the prefix cache and the slots start empty.

## 8. Common problems

| Symptom | Likely cause | What to do |
|---------|--------------|------------|
| `nvcc not found` when starting the build | CUDA Toolkit missing or not in `PATH` | `make check` shows it; `NVCC=…` or `make nvrtc` |
| OOM in VRAM | `--vram-budget` too high or the desktop is using the GPU | lower the budget by 0.3–0.5G, reduce `--ctx` |
| Slower while another program (ComfyUI…) uses the same GPU | the server gives up cached experts to make room; `auto` takes all the VRAM free at start-up | set `--vram-budget` so the other program keeps the memory it needs |
| Very slow and disk always busy | not enough RAM: experts in swap | close other processes, avoid large `--prefix-cache-ram` |
| Throughput fluctuating a lot | thermal throttling | see §7.4 |
| `opening …-00001-of-00002.gguf` with `Caused by: … -00002-of-00002.gguf: No such file or directory` | the second file does not have the expected name or is in another folder | `--split` or `RUSTICO_SPLIT` (see §3) |
| In Docker `No such file` on a file that exists on the host | the `.gguf` files are symlinks outside the mounted folder | mount the real folder and use `--split` (see §6) |
| `the CPU expert kernels have no … dot product` | a quant with an expert type that has no CPU kernel (e.g. Q8_0, BF16) | use a quant whose experts are among the supported ones |
| `a value is required for '--split'` | `RUSTICO_SPLIT` variable set but empty | do not set it, or give it a path |
| `permission denied … docker.sock` | user outside the `docker` group | `sudo usermod -aG docker $USER`, then a new login |
| 429 from the server | queue full (`--max-queue`, default 64) | raise `--max-queue` or `--parallel` |
| Different output between two identical runs | execution is not bit-for-bit deterministic (experts on GPU or CPU depending on the cache) | normal with greedy on near-ties; see the prefix cache bench |
| 404 response `no upstream serves the model` | router active and model not declared | add `models = […]` to the upstream or an alias |

## 9. Checklist for a development test

- [ ] `cargo build --release` and `cargo test --workspace` green
- [ ] `rustico hw` saved (comparable with [bench/hw.md](bench/hw.md))
- [ ] `rustico inspect --model $M --vram-budget … --ctx …` read
- [ ] base `rustico bench` noted (and CPU cooled / power fixed)
- [ ] `rustico serve` + a curl request + dashboard open
- [ ] A request with a repeated prefix: the second TTFT must drop (prefix cache)
- [ ] `/metrics` and `/api/stats` consistent with what you see in the dashboard
