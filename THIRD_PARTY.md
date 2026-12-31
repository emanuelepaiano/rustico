# Third-party code and data

*[Italiano](THIRD_PARTY.it.md) · English*

## llama.cpp / ggml — MIT License, Copyright (c) 2023-2026 The ggml authors

Reference: https://github.com/ggml-org/llama.cpp, commit `5c28615b8`.

| Where in rustico | What derives from llama.cpp |
|------------------|-----------------------------|
| `crates/rustico-gguf/src/types.rs` | ggml type IDs, block and byte sizes (`ggml.h`, `ggml.c`, `ggml-common.h`) |
| `crates/rustico-gguf/src/{lib,split}.rs` | GGUF format (`gguf.h`, `docs/gguf.md`) and the split naming convention (`llama_split_path`) |
| `crates/rustico-engine/src/grammar.rs`, `grammar/json_schema.rs` | own implementation; compatible with the GBNF syntax documented in llama.cpp (`grammars/README.md`) and with the schema-to-grammar idea of `json-schema-to-grammar.cpp`; no code copied |
| `crates/rustico-quant/src/encode.rs` | Quantizers `quantize_row_{q8_0,q4_K,q5_K,q6_K}_ref` with `make_qkx2_quants` and `make_qx_quants` (`ggml/src/ggml-quants.c`): same algorithms and f32 operation order, byte-identical output without imatrix (checked against `libggml-base` through `ggml_quantize_chunk`) |
| `crates/rustico-quant/src/lib.rs` | Reference dequantization (`dequantize_row_*` in `ggml/src/ggml-quants.c`), block layouts (`ggml-common.h`) |
| `crates/rustico-quant/src/tables.rs` | IQ tables (`iq*_grid`, `ksigns_iq2xs`, `kmask_iq2xs`, `kvalues_iq4nl`) copied from `ggml-common.h` with `scripts/gen-iq-tables.py` |
| `tools/dequant-ref/` | Generator of the `tests/golden/dequant/` fixtures (links against libggml-base) |
| `crates/rustico-tokenizer/src/{lib,pretok}.rs` | BPE tokenizer, special-token splitting and the Qwen3.5 pre-tokenizer (`src/llama-vocab.cpp`, `unicode_regex_split_custom_qwen35` in `src/unicode.cpp`) |
| `crates/rustico-tokenizer/src/unicode_tables.rs` | Unicode N/L/M categories and whitespace, reduced from `src/unicode-data.cpp` with `scripts/gen-unicode-flags.py` |
| `tools/tokenizer-ref/` | Generator of the `tests/golden/tokenizer/` fixtures (links against libllama) |
| `tools/chat-template-ref/` | Generator of the `tests/golden/chat-template/` fixtures (links against libllama-common, `common/jinja` engine) |
| `crates/rustico-cpu/src/reference/mod.rs` | Semantics of ggml's CPU ops (`ggml/src/ggml-cpu/ops.cpp`: rms_norm, rope/mrope, silu) and block structure of `src/models/qwen4exp.cpp` |
| `crates/rustico-cpu/src/reference/deltanet.rs` | `build_layer_attn_linear` from `qwen4exp.cpp`, CPU ops `ssm_conv` and `gated_delta_net` |
| `crates/rustico-cpu/src/reference/engram.rs` | `llm_graph_input_qwen4exp_ple::set_input` (n-gram hash), `build_inp_ple`, `build_ple` from `qwen4exp.cpp` |
| `crates/rustico-cpu/src/reference/hc.rs` | `build_hc_mix`, `build_hc_combine` and `hc_init` from `qwen4exp.cpp` (unfused path, as on the CPU); CPU op `dsv4_hc_post` |
| `crates/rustico-tokenizer/src/lib.rs` (`EOG_TEXTS`) | end-of-generation token texts from `llama_vocab::impl::load` (`src/llama-vocab.cpp`) |
| `crates/rustico-engine/src/perplexity.rs` | method and formulas of `tools/perplexity/perplexity.cpp` (`perplexity`, `log_softmax`) |
| `crates/rustico-engine/src/sampler.rs` | default chain of `common/sampling.cpp` and the samplers of `src/llama-sampler.cpp` (top-k, top-p, min-p, temp, greedy, dist); Mersenne Twister and `generate_canonical` as in `std::mt19937` / libstdc++ |
| `crates/rustico-cpu/src/reference/model.rs` | main graph of `llama_model_qwen4exp::graph` (`qwen4exp.cpp`) |
| `crates/rustico-cpu/src/reference/ggml_round.rs` | activation rounding of ggml-cpu: `quantize_row_q8_0` (AVX2 path), `quantize_row_q8_K_ref`, `GGML_FP32_TO_BF16` |
| `crates/rustico-cpu/src/reference/moe.rs` | `build_layer_ffn` from `qwen4exp.cpp`; softmax path of `llm_graph_context::build_moe_ffn` (`src/llama-graph.cpp`) |
| `crates/rustico-cpu/src/reference/mtp.rs` | `llama_model_qwen4exp::graph_mtp` from `qwen4exp.cpp`; token/h pairing of `common_speculative_impl_draft_mtp` (`common/speculative.cpp`) |
| `crates/rustico-cpu/src/reference/qsa.rs` | `build_layer_attn`, `build_qsa_sel`, `build_attn_qsa` from `qwen4exp.cpp`; k-pool of `llama-memory-hybrid-idx.cpp` (`set_input_kpool`); CPU op `lightning_indexer` |
| `tools/act-dump/` | Extractor of intermediate activations (libllama `cb_eval` callback) |
| `crates/rustico-model/src/config.rs` | Metadata keys and validation rules of `qwen4exp` (`src/models/qwen4exp.cpp`) |
| `crates/rustico-cuda/kernels/{basic.cu,common.cuh}` | structure of ggml-cuda's per-row reductions (`ggml/src/ggml-cuda/norm.cu`, `softmax.cu`: one block per row, warp shuffle and shared memory); rope/mrope semantics from `rope.cu` |
| `crates/rustico-cuda/kernels/{quant.cu,iq_tables.cuh}` | block layout and arithmetic of `dequantize_row_*` (`ggml/src/ggml-quants.c`), IQ tables generated from `ggml-common.h` with `scripts/gen-iq-tables.py` |
| `crates/rustico-cuda/kernels/blocks.cu` | arithmetic of `build_layer_attn_linear`, `build_layer_attn`/`build_attn_qsa`, `build_hc_mix`/`build_hc_combine`, `build_moe_ffn`, `build_ple` (`src/models/qwen4exp.cpp`, `src/llama-graph.cpp`) and of the CPU ops `ssm_conv`, `gated_delta_net`, `lightning_indexer`; recurrent kernel structure from `ggml/src/ggml-cuda/gated_delta_net.cu` (one warp per state row) |
| `crates/rustico-cuda/kernels/mmvq.cu` | `vec_dot_*_q8_1` and helpers (`ggml/src/ggml-cuda/vecdotq.cuh`), structure of `mul_mat_vec_q` (`mmvq.cu`: per-warp tile, cross-warp reduction in shared memory), `quantize_q8_1` (`quantize.cu`); `quantize_row_q8_0_ref` for the q8_0 KV in `blocks.cu` |
| `crates/rustico-sycl/cpp/rsycl.cpp` (`mmvq`, `quantize_q8_1`) | `vec_dot_q6_K_q8_1`, `vec_dot_q8_0_q8_1`, `vec_dot_iq{2_xxs,2_xs,2_s,3_xxs,3_s,1_m}_q8_1`, `vec_dot_q4_K_q8_1`, `vec_dot_q5_K_q8_1`, `vec_dot_iq4_xs_q8_1` (`ggml/src/ggml-cuda/vecdotq.cuh`) and `quantize_q8_1` (`quantize.cu`), through the CUDA port in `crates/rustico-cuda/kernels/mmvq.cu`; the layout (lanes and sub-groups per row chosen by shape) is rustico's own |
| `crates/rustico-sycl/cpp/blocks.cpp` (`rsycl_qsa_select`, `rsycl_qsa_attend`) | ported from `crates/rustico-cuda/kernels/blocks.cu` (`build_qsa_sel`, `build_attn_qsa` of `src/models/qwen4exp.cpp`) |
| `crates/rustico-cuda/kernels/mmq.cu` | idea from ggml-cuda's `mmq.cuh` (each type loaded as «q8_0 with a scale per 16 values», one generic kernel on int8 `mma`); type decoding is rustico's own |
| `crates/rustico-cuda/kernels/blocks.cu` (`kv_store_q4_0`, q4_0 KV) | `quantize_row_q4_0_ref` (`ggml/src/ggml-quants.c`) and the `block_q4_0` layout |
| `crates/rustico-cpu/src/kernels/{avx2,avx512,kquants,q8}.rs` | `ggml_vec_dot_*_q8_K` from `ggml/src/ggml-cpu/arch/x86/quants.c` (integer sums per sub-block); the AVX-512 variant (sign masks, VNNI) is rustico's own |
| `crates/rustico-backend/src/host.rs` | expert routing (`build_moe_ffn`), block selection (`build_qsa_sel`), n-gram hash (`llm_graph_input_qwen4exp_ple::set_input`) |
| `crates/rustico-cpu/src/kernels/` | `quantize_row_q8_K_ref` (`ggml/src/ggml-quants.c`), generic `ggml_vec_dot_{iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s,iq1_m,q4_K}_q8_K` (`ggml/src/ggml-cpu/quants.c`) and AVX2 (`ggml/src/ggml-cpu/arch/x86/quants.c`: sign expansion with shuffle, `maddubs`/`madd`) |
| `tools/expert-trace/` | Measurement tool that links against libllama (not distributed with rustico) |

The text of llama.cpp's MIT license is in the `LICENSE` file of the original repository.

## B-Line / Xenithium — Apache License 2.0

B-Line (`nxtlvltech`, Copyright 2026 nxtlvltech, an unofficial Qwen4-35B-A3B port of Niluthon's
Xenithium, Copyright 2026 Niluthon), Apache License 2.0. Reference: the local checkout `../b-line`.

| Where in rustico | What derives from B-Line |
|------------------|--------------------------|
| `crates/rustico-cli/src/convert_dflash.rs`, `crates/rustico-model/src/dflash.rs` | the checks of `DFlashConfig::load` (`src/arch/common/dflash.cpp`): neutral values of the extra keys, two taps, head and block sizes |
| `crates/rustico-cpu/src/reference/dflash.rs` | the DFlash 2 pass of `DFlash::submit` (`src/arch/common/dflash.cpp`) and the host references `df_conv_ref`, `df_attn_ref`, `df_select_ref` (`src/kernels/drafter/dflash.cpp`): context K/V, convolution layout, windowed causal block attention, candidate selector; in f32 without B-Line's bf16 rounding points |
| `crates/rustico-model/src/qwen4exp/graph.rs` (`enable_taps`) | which tensor the drafter reads: the attention input of layer L + 1, B-Line's `--drafter-feat-tap 1` (`src/arch/qwen38/model.cpp`) |

The text of the Apache License 2.0 is in B-Line's `LICENSE`; its `NOTICE` applies to the parts above.

## Strata — MIT License

Strata (local checkout `../Strata`), MIT License.

| Where in rustico | What derives from Strata |
|------------------|--------------------------|
| `crates/rustico-server/src/{toolcalls,quote}.rs` | Rules (not code) for reading malformed tool calls and for quoted control tokens, from `terminal/serve/frontend.py` |
| `crates/rustico-cpu/src/kernels/avx512.rs` | `avx512vpopcntdq` 7-bit IQ sign-mask computation (`sign_mask_from_idx`), `IQ3_S` mask-add index decoding, and decode-once multi-token AVX-512 dot structure (`engine/src/kernels/cpu/iq_avx512.cpp`) |

## DFlash 2 drafter for Qwen4-35B-A3B (RadixArk) — Apache License 2.0

rustico ships no weights of `RadixArk/Qwen4-35B-A3B-Dflash2` (revision
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`); `rustico convert-dflash` converts a downloaded copy.
The weights and their config are RadixArk's, under the license on the model page (Apache-2.0 since
8 Dec 2026): keep it with any converted file you share.

## Qwen4-35B-A3B chat template

`tests/golden/chat-template/qwen4.jinja` is the `tokenizer.chat_template` template copied unchanged
from the model's GGUF file, used only as a test fixture. It belongs to the model's authors
and follows the model's license.

## Docker image

`docker/Dockerfile` starts from the `nvidia/cuda` images (NVIDIA CUDA EULA licenses: the CUDA
runtime and cuBLAS libraries remain NVIDIA's and are redistributed only inside the image). `docker/compose.yaml`
optionally uses the `ghcr.io/ggml-org/llama.cpp:server` image (MIT) as an example router upstream;
it is not included in rustico.

## Rust dependencies

The crates from crates.io (`minijinja`, `minijinja-contrib`, `serde_json`, `memmap2`, `clap`, `thiserror`,
`anyhow`, `hyper`, `hyper-util`, `http-body-util`, `toml`) are licensed MIT or Apache-2.0; the full list is in `Cargo.lock`.

- `crates/rustico-cli/assets/nemochonk.jinja` e le regole di `crates/rustico-cli/src/convert_nemochonk.rs` vengono da llama.cpp
  (`models/templates/mistralai-NemoChonk.jinja`, `conversion/nemochonk.py`, `gguf-py/gguf/vocab.py`), licenza MIT, commit 71cc0a444.

## NemoChonkXe2 — Apache License 2.0

Reference: https://github.com/wiesion/NemoChonkXe2 (Apache License 2.0).

| Where in rustico | What derives from NemoChonkXe2 |
|------------------|--------------------------------|
| `crates/rustico-sycl/cpp/mxfp4_esimd.cpp` | MXFP4 E2M1 → FP16 register bit-trick `((c & 7) << 9) \| ((c & 8) << 12)` (`src/kernels/mxfp4_expert_esimd.hpp`), adapted to rustico's native GGUF 17-byte MXFP4 block layout |

## Mistral5-Nano-Lean-NVFP4-DGX-Spark — Apache License 2.0

Reference: https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark (Apache License 2.0).

| Where in rustico | What derives from Mistral5-Nano-Lean-NVFP4-DGX-Spark |
|------------------|------------------------------------------------------|
| `crates/rustico-nemochonk/src/lib.rs` (`AdaptiveTopK`) | Cumulative router-mass adaptive top-k pruning algorithm (`patches/gdp-adaptive-experts.diff`, originally by `0x666c6f`) |
| `crates/rustico-nemochonk/src/mtp.rs` | MTP shortcut pre-norm ordering (`patches/drafter-shortcut.diff`) and 32K reduced draft head idea (`patches/mtp-fast-hybrid.diff`) |

## DeepSeek-V4.1-Flash-1214 — MIT License

Reference: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 (MIT License).

| Where in rustico | What derives from DeepSeek-V4.1-Flash-1214 |
|------------------|--------------------------------------------|
| `crates/rustico-deepseek41/src/{config,engram,cpu}.rs` | Architecture specification, 4-stream `mHC` Sinkhorn mixing, `CSA` (sliding window + temporal KV compression + cross-layer KV sharing + 2-level DSA indexer + grouped low-rank output), `sqrtsoftplus` MoE, and `--ple` Engram n-gram hashing (`inference/model.py`, `inference/engram.py`, `inference/kernel.py`) |
