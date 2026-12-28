# Codice e dati di terze parti

*Italiano · [English](THIRD_PARTY.md)*

## llama.cpp / ggml — MIT License, Copyright (c) 2023-2026 The ggml authors

Riferimento: https://github.com/ggml-org/llama.cpp, commit `5c28615b8`.

| Dove in rustico | Cosa deriva da llama.cpp |
|-----------------|--------------------------|
| `crates/rustico-gguf/src/types.rs` | ID dei tipi ggml, dimensioni di blocco e in byte (`ggml.h`, `ggml.c`, `ggml-common.h`) |
| `crates/rustico-gguf/src/{lib,split}.rs` | Formato GGUF (`gguf.h`, `docs/gguf.md`) e convenzione dei nomi split (`llama_split_path`) |
| `crates/rustico-engine/src/grammar.rs`, `grammar/json_schema.rs` | implementazione propria; compatibile con la sintassi GBNF documentata in llama.cpp (`grammars/README.md`) e con l'idea schema→grammatica di `json-schema-to-grammar.cpp`; nessun codice copiato |
| `crates/rustico-quant/src/encode.rs` | Quantizzatori `quantize_row_{q8_0,q4_K,q5_K,q6_K}_ref` con `make_qkx2_quants` e `make_qx_quants` (`ggml/src/ggml-quants.c`): stessi algoritmi e stesso ordine delle operazioni in f32, output identico byte per byte senza imatrix (verificato contro `libggml-base` tramite `ggml_quantize_chunk`) |
| `crates/rustico-quant/src/lib.rs` | Dequantizzazione di riferimento (`dequantize_row_*` in `ggml/src/ggml-quants.c`), layout dei blocchi (`ggml-common.h`) |
| `crates/rustico-quant/src/tables.rs` | Tabelle IQ (`iq*_grid`, `ksigns_iq2xs`, `kmask_iq2xs`, `kvalues_iq4nl`) copiate da `ggml-common.h` con `scripts/gen-iq-tables.py` |
| `tools/dequant-ref/` | Generatore delle fixture `tests/golden/dequant/` (si collega a libggml-base) |
| `crates/rustico-tokenizer/src/{lib,pretok}.rs` | Tokenizer BPE, partizione dei token speciali e pre-tokenizer Qwen3.5 (`src/llama-vocab.cpp`, `unicode_regex_split_custom_qwen35` in `src/unicode.cpp`) |
| `crates/rustico-tokenizer/src/unicode_tables.rs` | Categorie Unicode N/L/M e spazi bianchi ridotti da `src/unicode-data.cpp` con `scripts/gen-unicode-flags.py` |
| `tools/tokenizer-ref/` | Generatore delle fixture `tests/golden/tokenizer/` (si collega a libllama) |
| `tools/chat-template-ref/` | Generatore delle fixture `tests/golden/chat-template/` (si collega a libllama-common, motore `common/jinja`) |
| `crates/rustico-cpu/src/reference/mod.rs` | Semantica delle op CPU di ggml (`ggml/src/ggml-cpu/ops.cpp`: rms_norm, rope/mrope, silu) e struttura dei blocchi di `src/models/qwen4exp.cpp` |
| `crates/rustico-cpu/src/reference/deltanet.rs` | `build_layer_attn_linear` di `qwen4exp.cpp`, op CPU `ssm_conv` e `gated_delta_net` |
| `crates/rustico-cpu/src/reference/engram.rs` | `llm_graph_input_qwen4exp_ple::set_input` (hash degli n-grammi), `build_inp_ple`, `build_ple` di `qwen4exp.cpp` |
| `crates/rustico-cpu/src/reference/hc.rs` | `build_hc_mix`, `build_hc_combine` e `hc_init` di `qwen4exp.cpp` (percorso non fuso, come sulla CPU); op CPU `dsv4_hc_post` |
| `crates/rustico-tokenizer/src/lib.rs` (`EOG_TEXTS`) | testi dei token di fine generazione da `llama_vocab::impl::load` (`src/llama-vocab.cpp`) |
| `crates/rustico-engine/src/perplexity.rs` | metodo e formule di `tools/perplexity/perplexity.cpp` (`perplexity`, `log_softmax`) |
| `crates/rustico-engine/src/sampler.rs` | catena di default di `common/sampling.cpp` e campionatori di `src/llama-sampler.cpp` (top-k, top-p, min-p, temp, greedy, dist); Mersenne Twister e `generate_canonical` come `std::mt19937` / libstdc++ |
| `crates/rustico-cpu/src/reference/model.rs` | grafo principale di `llama_model_qwen4exp::graph` (`qwen4exp.cpp`) |
| `crates/rustico-cpu/src/reference/ggml_round.rs` | arrotondamento delle attivazioni di ggml-cpu: `quantize_row_q8_0` (percorso AVX2), `quantize_row_q8_K_ref`, `GGML_FP32_TO_BF16` |
| `crates/rustico-cpu/src/reference/moe.rs` | `build_layer_ffn` di `qwen4exp.cpp`; percorso softmax di `llm_graph_context::build_moe_ffn` (`src/llama-graph.cpp`) |
| `crates/rustico-cpu/src/reference/mtp.rs` | `llama_model_qwen4exp::graph_mtp` di `qwen4exp.cpp`; accoppiamento token/h di `common_speculative_impl_draft_mtp` (`common/speculative.cpp`) |
| `crates/rustico-cpu/src/reference/qsa.rs` | `build_layer_attn`, `build_qsa_sel`, `build_attn_qsa` di `qwen4exp.cpp`; k-pool di `llama-memory-hybrid-idx.cpp` (`set_input_kpool`); op CPU `lightning_indexer` |
| `tools/act-dump/` | Estrattore di attivazioni intermedie (callback `cb_eval` di libllama) |
| `crates/rustico-model/src/config.rs` | Chiavi di metadata e regole di validazione di `qwen4exp` (`src/models/qwen4exp.cpp`) |
| `crates/rustico-cuda/kernels/{basic.cu,common.cuh}` | struttura delle riduzioni per riga di ggml-cuda (`ggml/src/ggml-cuda/norm.cu`, `softmax.cu`: un blocco per riga, shuffle di warp e memoria condivisa); semantica di rope/mrope di `rope.cu` |
| `crates/rustico-cuda/kernels/{quant.cu,iq_tables.cuh}` | layout dei blocchi e aritmetica di `dequantize_row_*` (`ggml/src/ggml-quants.c`), tabelle IQ generate da `ggml-common.h` con `scripts/gen-iq-tables.py` |
| `crates/rustico-cuda/kernels/blocks.cu` | aritmetica di `build_layer_attn_linear`, `build_layer_attn`/`build_attn_qsa`, `build_hc_mix`/`build_hc_combine`, `build_moe_ffn`, `build_ple` (`src/models/qwen4exp.cpp`, `src/llama-graph.cpp`) e degli op CPU `ssm_conv`, `gated_delta_net`, `lightning_indexer`; struttura del kernel ricorrente da `ggml/src/ggml-cuda/gated_delta_net.cu` (un warp per riga dello stato) |
| `crates/rustico-cuda/kernels/mmvq.cu` | `vec_dot_*_q8_1` e helper (`ggml/src/ggml-cuda/vecdotq.cuh`), struttura di `mul_mat_vec_q` (`mmvq.cu`: tile per warp, riduzione tra warp in memoria condivisa), `quantize_q8_1` (`quantize.cu`); `quantize_row_q8_0_ref` per la KV q8_0 in `blocks.cu` |
| `crates/rustico-cuda/kernels/mmq.cu` | idea di `mmq.cuh` di ggml-cuda (ogni tipo caricato come "q8_0 con scale per 16 valori", un kernel generico su `mma` int8); la decodifica dei tipi è di rustico |
| `crates/rustico-cuda/kernels/blocks.cu` (`kv_store_q4_0`, KV q4_0) | `quantize_row_q4_0_ref` (`ggml/src/ggml-quants.c`) e layout `block_q4_0` |
| `crates/rustico-cpu/src/kernels/{avx2,avx512}.rs` | `ggml_vec_dot_*_q8_K` di `ggml/src/ggml-cpu/arch/x86/quants.c` (somme intere per sotto-blocco); la variante AVX-512 (maschere dei segni, VNNI) è di rustico |
| `crates/rustico-backend/src/host.rs` | routing degli esperti (`build_moe_ffn`), selezione dei blocchi (`build_qsa_sel`), hash n-gram (`llm_graph_input_qwen4exp_ple::set_input`) |
| `crates/rustico-cpu/src/kernels/` | `quantize_row_q8_K_ref` (`ggml/src/ggml-quants.c`), `ggml_vec_dot_{iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s,iq1_m,q4_K}_q8_K` generici (`ggml/src/ggml-cpu/quants.c`) e AVX2 (`ggml/src/ggml-cpu/arch/x86/quants.c`: espansione dei segni con shuffle, `maddubs`/`madd`) |
| `tools/expert-trace/` | Strumento di misura che si collega a libllama (non distribuito con rustico) |

Il testo della licenza MIT di llama.cpp si trova nel file `LICENSE` del repository originale.

## B-Line / Xenithium — Apache License 2.0

B-Line (`nxtlvltech`, Copyright 2026 nxtlvltech, port non ufficiale per Qwen4-35B-A3B di Xenithium di
Niluthon, Copyright 2026 Niluthon), Apache License 2.0. Riferimento: il checkout locale `../b-line`.

| Dove in rustico | Cosa deriva da B-Line |
|-----------------|-----------------------|
| `crates/rustico-cli/src/convert_dflash.rs`, `crates/rustico-model/src/dflash.rs` | i controlli di `DFlashConfig::load` (`src/arch/common/dflash.cpp`): valori neutri delle chiavi extra, due tap, dimensioni di teste e blocco |
| `crates/rustico-cpu/src/reference/dflash.rs` | la passata DFlash 2 di `DFlash::submit` (`src/arch/common/dflash.cpp`) e i riferimenti host `df_conv_ref`, `df_attn_ref`, `df_select_ref` (`src/kernels/drafter/dflash.cpp`): K/V del contesto, layout della convoluzione, attenzione causale a blocchi con finestra, selettore di candidati; in f32, senza gli arrotondamenti bf16 di B-Line |
| `crates/rustico-model/src/qwen4exp/graph.rs` (`enable_taps`) | quale tensore legge il drafter: l'input dell'attenzione del layer L + 1, `--drafter-feat-tap 1` di B-Line (`src/arch/qwen38/model.cpp`) |

Il testo della Apache License 2.0 è nel `LICENSE` di B-Line; il suo `NOTICE` vale per le parti sopra.

## Strata — Licenza MIT

Strata (checkout locale `../Strata`), licenza MIT.

| Dove in rustico | Cosa deriva da Strata |
|-----------------|-----------------------|
| `crates/rustico-server/src/{toolcalls,quote}.rs` | Regole (non codice) per leggere le chiamate malformate e per i token di controllo citati, da `terminal/serve/frontend.py` |
| `crates/rustico-cpu/src/kernels/avx512.rs` | calcolo delle maschere di segno IQ a 7 bit con `avx512vpopcntdq` (`sign_mask_from_idx`), decodifica indici `IQ3_S` con `mask_add`, e schema AVX-512 multi-token decode-once (`engine/src/kernels/cpu/iq_avx512.cpp`) |

## Drafter DFlash 2 per Qwen4-35B-A3B (RadixArk) — Apache License 2.0

rustico non distribuisce pesi di `RadixArk/Qwen4-35B-A3B-Dflash2` (revisione
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`); `rustico convert-dflash` converte una copia scaricata.
Pesi e config sono di RadixArk, con la licenza della pagina del modello (Apache-2.0 dall'8 dicembre
2026): va tenuta insieme a ogni file convertito che si condivide.

## Chat template di Qwen4-35B-A3B

`tests/golden/chat-template/qwen4.jinja` è il template `tokenizer.chat_template` copiato senza
modifiche dal file GGUF del modello, usato solo come fixture di test. Appartiene agli autori del modello
e segue la licenza del modello.

## Immagine Docker

`docker/Dockerfile` parte dalle immagini `nvidia/cuda` (licenze NVIDIA CUDA EULA: le librerie CUDA
runtime e cuBLAS restano di NVIDIA e vengono ridistribuite solo dentro l'immagine). `docker/compose.yaml`
usa a richiesta l'immagine `ghcr.io/ggml-org/llama.cpp:server` (MIT) come upstream di esempio del router;
non è inclusa in rustico.

## Dipendenze Rust

Le crate da crates.io (`minijinja`, `minijinja-contrib`, `serde_json`, `memmap2`, `clap`, `thiserror`,
`anyhow`, `hyper`, `hyper-util`, `http-body-util`, `toml`) hanno licenza MIT o Apache-2.0; l'elenco completo è in `Cargo.lock`.
