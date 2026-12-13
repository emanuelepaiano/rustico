# Modello target: Qwen4-35B-A3B — dump GGUF

*Italiano · [English](model-qwen4-35b-a3b.md)*

Generato il 2026-12-09 con `rustico inspect` (parser `rustico-gguf`) sui file presenti in locale:

- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (14.47 GiB) — split 1/2: tutto tranne Engram
- `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (20.27 GiB) — **split 2/2** (`split.no = 1`): solo la tabella Engram

Cartella: `/mnt/data/ai/models/llm/gguf/Qwen4-35b-a3b/` (fuori dal repo). Elenco completo dei tensori
in [`model-qwen4-35b-a3b-tensors.md`](model-qwen4-35b-a3b-tensors.md).

Controllo di coerenza: `data_offset` + offset dell'ultimo tensore + sua dimensione = 15 537 914 144 byte,
esattamente la dimensione del file split 1. `split.tensors.count = 912` = 911 + 1.

> ⚠️ Questo **non** è il quant di riferimento di APP.md (UD-Q4_K_M). È un quant "GSQ-RCO" con esperti
> fra IQ1_M e IQ3_S (mix per layer, imatrix). Va bene per sviluppare loader, tokenizer e riferimento
> CPU; i numeri di memoria/banda per UD-Q4_K_M vanno rifatti quando quel file sarà scaricato.

## Scoperte rispetto ad APP.md §3

| Tema | APP.md | GGUF reale | Impatto |
|------|--------|------------|---------|
| Engram | "Engram", 20B param, ~10–12 GB su disco | Nome llama.cpp: **`ple`** (per-layer embedding). Tensore `per_layer_token_embd.weight` 128 × 160 003 584, **Q8_0, 20.27 GiB**, in un file split separato | Su disco occupa ~2× la stima. Lookup per token: 16 righe × 136 B ≈ **2.2 KB/token** → da NVMe è trascurabile; D-004 confermata |
| Struttura Engram | bigrammi/trigrammi, 10M righe, 8 head per n-gram | `ple.ngram_size = 3`, `heads_per_ngram = 8`, 16 `head_vocab_sizes` (primi ≈ 10 000 019…), `head_offsets` cumulativi, `layer_multipliers` u64 (3 valori, hashing) | 2 ordini (bi/tri) × 8 head = 16 sotto-tabelle concatenate; riga = 128 dim (`embedding_length_per_layer_input`) |
| Layer di iniezione | "layer 2" | `ple.layers = [1]` (indice 0-based), tensori `blk.1.ple_*` (key 2048×8192, value 2048×2048, conv 4×8192, 3 norm) | Stesso layer, convenzione 0-based |
| MTP | file `mtp-*` separato | **incluso** nel file principale come `blk.40` (`nextn_predict_layers = 1`, `block_count = 41`): attention completa + MoE (esperti Q4_K) + `nextn.{eh_proj,enorm,hnorm,hc_head_*}` | Il loader deve escludere l'ultimo blocco dal forward principale |
| Layer di attention | 3, 7, …, 39 | `attention.recurrent_layers` (bool × 41) e `attention.compress_ratios` (0/4 × 41): attention ai layer 3,7,…,39 e 40 (MTP) | Layout da metadata, non da `full_attention_interval` |
| DeltaNet | 16 head QK / 32 V, dim 128 | `ssm.group_count 16`, `time_step_rank 32`, `state_size 128`, `inner_size 4096`, `conv_kernel 4`; proiezione fusa `attn_qkv_gate` 2048×12288, `ssm_beta_alpha` 2048×64 | Coerente |
| Hyper-connections | 4 rami, low-rank 256 | `hyper_connection.count 4`, `low_rank 256`; per layer `hc_{attn,ffn}_{norm,up,down_inject}` (down_inject 8192×260 = 256 + 4) + `output_hc_*` in testa | Stream residuo 4 × 2048 = 8192 |
| Indexer | MQA 4/1, dim 128, top 2048 | `indexer.head_count 4`, `key_length 128`, `top_k 2048`; `indexer.{q_proj 2048×512, k_proj 2048×128, q_norm, k_norm}` | Coerente |
| RoPE | sezioni [11,11,10], 64 dim, θ 1e7 | `rope.dimension_sections [11,11,10,0]`, `dimension_count 64`, `freq_base 1e7` | Coerente |
| Embedding token | RAM, ~0.3–0.5 GB | `token_embd` **BF16, 970 MiB** (in questo quant) | Lookup su CPU; occupa più RAM del previsto |
| Tokenizer | — | `gpt2` BPE, pre `qwen4`, 248 320 token, 247 587 merges, `add_bos = false`, eos 248046, pad 248044 | Input per M1 tokenizer |

## Budget di questo quant (IQ3_XXS GSQ-RCO)

| Ruolo | Tensori | GiB |
|-------|--------:|----:|
| Esperti routed (41 layer, incl. MTP) | 123 | 11.70 |
| Embedding token (BF16) | 1 | 0.95 |
| Attention / DeltaNet / indexer | 328 | 0.99 |
| `lm_head` (+ `output_hc_*`) | 4 | 0.40 |
| Hyper-connections, altro | 85 | 0.18 |
| Engram: proiezioni al layer 1 (`blk.1.ple_*`) | 6 | 0.04 |
| Shared expert | 164 | 0.13 |
| Router | 41 | 0.08 |
| Engram: tabella (split 2) | 1 | 20.27 |

Per token in decode gli esperti routed letti sono 8/256 dei layer 0–39:
(11.70 − 0.42 GiB del layer MTP) × 8/256 ≈ **0.35 GiB ≈ 378 MB/token**. Con la banda RAM misurata
(~19 GB/s, `docs/bench/hw.it.md`) il tetto "tutto su CPU, nessuna cache VRAM" è ~50 tok/s per la sola
lettura degli esperti; il quant di riferimento UD-Q4_K_M sarà circa 1.5–1.7× più pesante.

### Tipi degli esperti per layer (gate/up uguali in ogni layer)

| layer | down | gate/up |
|---|---|---|
| 0 | IQ3_S | IQ2_XXS |
| 1 | IQ2_XXS | IQ1_M |
| 2 | IQ2_XS | IQ2_XXS |
| 3 | IQ2_S | IQ2_S |
| 4 | IQ3_S | IQ2_XXS |
| 5 | IQ3_S | IQ2_XS |
| 6 | IQ3_S | IQ2_S |
| 7 | IQ3_S | IQ3_S |
| 8 | IQ3_XXS | IQ2_S |
| 9 | IQ3_S | IQ2_XXS |
| 10 | IQ3_XXS | IQ2_S |
| 11 | IQ3_S | IQ2_S |
| 12 | IQ2_S | IQ2_XS |
| 13 | IQ3_S | IQ3_XXS |
| 14 | IQ3_S | IQ2_XXS |
| 15 | IQ3_S | IQ3_S |
| 16 | IQ3_S | IQ3_S |
| 17 | IQ3_S | IQ2_S |
| 18 | IQ3_S | IQ2_S |
| 19 | IQ3_S | IQ3_S |
| 20 | IQ3_S | IQ3_S |
| 21 | IQ3_S | IQ3_S |
| 22 | IQ3_S | IQ2_XS |
| 23 | IQ3_S | IQ3_S |
| 24 | IQ3_S | IQ3_S |
| 25 | IQ3_S | IQ3_S |
| 26 | IQ3_XXS | IQ2_XS |
| 27 | IQ3_S | IQ3_S |
| 28 | IQ2_S | IQ2_S |
| 29 | IQ3_S | IQ3_S |
| 30 | IQ3_S | IQ3_S |
| 31 | IQ3_S | IQ3_S |
| 32 | IQ3_S | IQ3_S |
| 33 | IQ3_S | IQ2_S |
| 34 | IQ3_S | IQ3_XXS |
| 35 | IQ2_S | IQ3_S |
| 36 | IQ3_S | IQ3_S |
| 37 | IQ3_XXS | IQ3_XXS |
| 38 | IQ3_S | IQ3_S |
| 39 | IQ3_S | IQ3_S |
| 40 | Q4_K | Q4_K |

## Confronto con UD-Q4_K_M (header letto da Hugging Face, 2026-12-09)

Letti i primi 16 MiB di `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M/…-00001-of-00002.gguf` (richiesta HTTP
Range) e analizzati con `rustico inspect` su un file sparso della lunghezza reale. Dimensioni degli
split dall'API di Hugging Face.

| | GSQ-RCO-IQ3_XXS (locale) | UD-Q4_K_M |
|--|--:|--:|
| Split 1 (tutto tranne Engram) | 15.54 GB | 23.66 GB |
| Split 2: Engram (`per_layer_token_embd`) | 21.76 GB, Q8_0 | 11.52 GB, **Q4_K** |
| MTP (`blk.40`) incluso | sì, 487 MB | sì, 594 MB |
| Esperti routed, layer 0–39 | 11.28 GiB, **~3.0 bpw** (IQ1_M…IQ3_S) | 18.77 GiB, **~5.0 bpw** (gate/up Q4_K·IQ4_XS·Q5_K, down Q5_K·Q6_K) |
| Esperti letti per token | 378 MB | 630 MB |
| Pesi residenti in VRAM (attention, DeltaNet, `lm_head`, …) | 1.91 GB (BF16/Q4_K–Q6_K) | 2.56 GB (quasi tutto Q8_0) |
| `token_embd` | BF16, 1.02 GB | Q5_K, 0.35 GB |
| Cache esperti in VRAM disponibile @64k | ~2.3 GiB (20% dei byte) | ~1.6 GiB (8.7% dei byte) |

Il file `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` ha la stessa dimensione dello split 2 dei quant
unsloth Q8_0/UD-Q6_K/UD-Q8_K_XL: è probabilmente la stessa tabella Engram Q8_0.

## Dump: file principale (split 1/2)

| field | value |
|---|---|
| file size | 15537914144 (14.47 GiB) |
| GGUF version | 3 |
| alignment | 32 |
| data offset | 11006752 (10.5 MiB header) |
| metadata keys | 68 |
| tensors | 911 |
| parameters | 35896231808 (35.90 B) |
| tensor data | 14.46 GiB |

### Metadata

| key | type | value |
|---|---|---|
| `general.architecture` | str | "qwen4exp" |
| `general.type` | str | "model" |
| `general.sampling.top_k` | i32 | 20 |
| `general.sampling.top_p` | f32 | 0.95 |
| `general.sampling.temp` | f32 | 1 |
| `general.size_label` | str | "256x23B" |
| `general.license` | str | "apache-2.0" |
| `general.tags` | arr[str; 1] | [str; "image-text-to-text"] |
| `qwen4exp.context_length` | u32 | 1048576 |
| `qwen4exp.embedding_length` | u32 | 2048 |
| `qwen4exp.attention.head_count` | u32 | 16 |
| `qwen4exp.attention.head_count_kv` | u32 | 2 |
| `qwen4exp.rope.dimension_sections` | arr[i32; 4] | [i32; 11, 11, 10, 0] |
| `qwen4exp.rope.freq_base` | f32 | 10000000 |
| `qwen4exp.attention.layer_norm_rms_epsilon` | f32 | 0.000001 |
| `qwen4exp.expert_count` | u32 | 256 |
| `qwen4exp.expert_used_count` | u32 | 8 |
| `qwen4exp.attention.key_length` | u32 | 256 |
| `qwen4exp.attention.value_length` | u32 | 256 |
| `qwen4exp.expert_feed_forward_length` | u32 | 512 |
| `qwen4exp.expert_shared_feed_forward_length` | u32 | 512 |
| `qwen4exp.ssm.conv_kernel` | u32 | 4 |
| `qwen4exp.ssm.state_size` | u32 | 128 |
| `qwen4exp.ssm.group_count` | u32 | 16 |
| `qwen4exp.ssm.time_step_rank` | u32 | 32 |
| `qwen4exp.ssm.inner_size` | u32 | 4096 |
| `qwen4exp.full_attention_interval` | u32 | 4 |
| `qwen4exp.rope.dimension_count` | u32 | 64 |
| `qwen4exp.hyper_connection.count` | u32 | 4 |
| `qwen4exp.hyper_connection.low_rank` | u32 | 256 |
| `qwen4exp.attention.indexer.head_count` | u32 | 4 |
| `qwen4exp.attention.indexer.key_length` | u32 | 128 |
| `qwen4exp.attention.indexer.top_k` | u32 | 2048 |
| `qwen4exp.ple.layers` | arr[i32; 1] | [i32; 1] |
| `qwen4exp.ple.ngram_size` | u32 | 3 |
| `qwen4exp.ple.heads_per_ngram` | u32 | 8 |
| `qwen4exp.ple.conv_kernel` | u32 | 4 |
| `qwen4exp.ple.eos_token_id` | u32 | 248044 |
| `qwen4exp.ple.image_token_id` | u32 | 248056 |
| `qwen4exp.embedding_length_per_layer_input` | u32 | 128 |
| `qwen4exp.ple.layer_multipliers` | arr[u64; 3] | [u64; 23703573157769, 20109073645365, 8052911324071] |
| `qwen4exp.ple.head_offsets` | arr[u64; 16] | [u64; 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, … (16 items)] |
| `qwen4exp.ple.head_vocab_sizes` | arr[u64; 16] | [u64; 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, … (16 items)] |
| `tokenizer.ggml.model` | str | "gpt2" |
| `tokenizer.ggml.pre` | str | "qwen4" |
| `tokenizer.ggml.tokens` | arr[str; 248320] | [str; "!", "\"", "#", "$", "%", "&", "'", "(", … (248320 items)] |
| `tokenizer.ggml.token_type` | arr[i32; 248320] | [i32; 1, 1, 1, 1, 1, 1, 1, 1, … (248320 items)] |
| `tokenizer.ggml.merges` | arr[str; 247587] | [str; "Ġ Ġ", "ĠĠ ĠĠ", "i n", "Ġ t", "ĠĠĠĠ ĠĠĠĠ", "e r", "ĠĠ Ġ", "o n", … (247587 items)] |
| `tokenizer.ggml.eos_token_id` | u32 | 248046 |
| `tokenizer.ggml.padding_token_id` | u32 | 248044 |
| `tokenizer.ggml.add_bos_token` | bool | false |
| `tokenizer.ggml.add_eos_token` | bool | false |
| `tokenizer.chat_template` | str | "{#- Qwen4 Jinja chat template for compatibility only. Deliberate omissions:\n    - tool-result ordering is limited to text-only runs with explicit tool_call_id… |
| `quantize.imatrix.file` | str | "imatrix.gguf" |
| `quantize.imatrix.dataset` | str | "calib_qwen4-35b-a3b.tokids" |
| `quantize.imatrix.entries_count` | u32 | 632 |
| `quantize.imatrix.chunks_count` | u32 | 1000 |
| `general.quantization_version` | u32 | 2 |
| `qwen4exp.block_count` | u32 | 41 |
| `qwen4exp.nextn_predict_layers` | u32 | 1 |
| `qwen4exp.attention.compress_ratios` | arr[i32; 41] | [i32; 0, 0, 0, 4, 0, 0, 0, 4, … (41 items)] |
| `qwen4exp.attention.recurrent_layers` | arr[bool; 41] | [bool; true, true, true, false, true, true, true, false, … (41 items)] |
| `general.name` | str | "Qwen4 35B A3B GSQ-RCO" |
| `general.basename` | str | "Qwen4-35B-A3B" |
| `general.file_type` | u32 | 23 |
| `split.no` | u16 | 0 |
| `split.count` | u16 | 2 |
| `split.tensors.count` | i32 | 912 |

### Tensors by type

| type | bpw | tensors | params (M) | GiB |
|---|---:|---:|---:|---:|
| F32 | 32.00 | 335 | 23.3 | 0.087 |
| Q8_0 | 8.50 | 280 | 464.0 | 0.459 |
| Q4_K | 4.50 | 31 | 1083.2 | 0.567 |
| Q5_K | 5.50 | 37 | 570.4 | 0.365 |
| Q6_K | 6.56 | 10 | 584.1 | 0.446 |
| IQ2_XXS | 2.06 | 11 | 2952.8 | 0.709 |
| IQ2_XS | 2.31 | 9 | 2415.9 | 0.650 |
| IQ3_XXS | 3.06 | 10 | 2684.4 | 0.957 |
| IQ3_S | 3.44 | 66 | 17716.7 | 7.090 |
| IQ2_S | 2.56 | 22 | 5905.6 | 1.762 |
| IQ4_XS | 4.25 | 20 | 385.9 | 0.191 |
| IQ1_M | 1.75 | 2 | 536.9 | 0.109 |
| BF16 | 16.00 | 78 | 573.1 | 1.067 |

### Tensors by role

| role | tensors | params (M) | GiB |
|---|---:|---:|---:|
| attention / linear attention | 328 | 1499.2 | 0.993 |
| engram | 6 | 21.0 | 0.039 |
| lm head | 4 | 512.8 | 0.396 |
| norms | 159 | 0.7 | 0.003 |
| other | 85 | 185.9 | 0.176 |
| routed experts | 123 | 33017.6 | 11.699 |
| router | 41 | 21.5 | 0.080 |
| shared expert | 164 | 129.1 | 0.126 |
| token embedding | 1 | 508.6 | 0.947 |

### Tensor patterns (`blk.N.` collapsed)

| pattern | layers | shape (ggml order) | types | MiB/layer (max) | GiB total |
|---|---|---|---|---:|---:|
| `output.weight` | — | 2048×248320 | Q6_K | 397.85 | 0.389 |
| `output_hc_down.weight` | — | 8192×256 | BF16 | 4.00 | 0.004 |
| `output_hc_norm.weight` | — | 8192 | F32 | 0.03 | 0.000 |
| `output_hc_up.weight` | — | 256×8192 | BF16 | 4.00 | 0.004 |
| `token_embd.weight` | — | 2048×248320 | BF16 | 970.00 | 0.947 |
| `blk.*.attn_qkv_gate.weight` | 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 | 2048×12288 | Q4_K, IQ4_XS, Q5_K | 16.50 | 0.429 |
| `blk.*.ffn_down_exps.weight` | 0-40 | 512×2048×256 | IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q4_K | 144.00 | 4.203 |
| `blk.*.ffn_down_shexp.weight` | 0-40 | 512×2048 | Q8_0, Q4_K | 1.06 | 0.042 |
| `blk.*.ffn_gate_exps.weight` | 0-40 | 2048×512×256 | IQ2_XXS, IQ1_M, IQ2_S, IQ2_XS, IQ3_S, IQ3_XXS, Q4_K | 144.00 | 3.748 |
| `blk.*.ffn_gate_inp.weight` | 0-40 | 2048×256 | F32 | 2.00 | 0.080 |
| `blk.*.ffn_gate_inp_shexp.weight` | 0-40 | 2048 | F32 | 0.01 | 0.000 |
| `blk.*.ffn_gate_shexp.weight` | 0-40 | 2048×512 | Q8_0, Q4_K | 1.06 | 0.042 |
| `blk.*.ffn_up_exps.weight` | 0-40 | 2048×512×256 | IQ2_XXS, IQ1_M, IQ2_S, IQ2_XS, IQ3_S, IQ3_XXS, Q4_K | 144.00 | 3.748 |
| `blk.*.ffn_up_shexp.weight` | 0-40 | 2048×512 | Q8_0, Q4_K | 1.06 | 0.042 |
| `blk.*.hc_attn_down_inject.weight` | 0-40 | 8192×260 | Q8_0, Q4_K | 2.16 | 0.085 |
| `blk.*.hc_attn_norm.weight` | 0-40 | 8192 | F32 | 0.03 | 0.001 |
| `blk.*.hc_attn_up.weight` | 0-40 | 256×8192 | Q8_0, Q4_K | 2.12 | 0.084 |
| `blk.*.hc_ffn_down_inject.weight` | 0-40 | 8192×260 | Q8_0, Q4_K | 2.16 | 0.085 |
| `blk.*.hc_ffn_norm.weight` | 0-40 | 8192 | F32 | 0.03 | 0.001 |
| `blk.*.hc_ffn_up.weight` | 0-40 | 256×8192 | Q8_0, Q4_K | 2.12 | 0.084 |
| `blk.*.ssm_a` | 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 | 32 | F32 | 0.00 | 0.000 |
| `blk.*.ssm_beta_alpha.weight` | 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 | 2048×64 | BF16 | 0.25 | 0.007 |
| `blk.*.ssm_conv1d.weight` | 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 | 4×8192 | F32 | 0.12 | 0.004 |
| `blk.*.ssm_dt.bias` | 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 | 32 | F32 | 0.00 | 0.000 |
| `blk.*.ssm_norm.weight` | 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 | 128 | F32 | 0.00 | 0.000 |
| `blk.*.ssm_out.weight` | 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 | 4096×2048 | Q6_K, Q5_K, Q4_K, IQ4_XS | 6.56 | 0.161 |
| `blk.*.ple_conv1d.weight` | 1 | 4×8192 | BF16 | 0.06 | 0.000 |
| `blk.*.ple_key.weight` | 1 | 2048×8192 | BF16 | 32.00 | 0.031 |
| `blk.*.ple_norm_conv.weight` | 1 | 8192 | F32 | 0.03 | 0.000 |
| `blk.*.ple_norm_key.weight` | 1 | 8192 | F32 | 0.03 | 0.000 |
| `blk.*.ple_norm_query.weight` | 1 | 8192 | F32 | 0.03 | 0.000 |
| `blk.*.ple_value.weight` | 1 | 2048×2048 | BF16 | 8.00 | 0.008 |
| `blk.*.attn_k.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 2048×512 | BF16, Q4_K | 2.00 | 0.020 |
| `blk.*.attn_k_norm.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 256 | F32 | 0.00 | 0.000 |
| `blk.*.attn_output.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 4096×2048 | Q5_K, Q4_K, Q6_K | 6.56 | 0.056 |
| `blk.*.attn_q.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 2048×8192 | IQ4_XS, Q4_K, Q5_K | 11.00 | 0.100 |
| `blk.*.attn_q_norm.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 256 | F32 | 0.00 | 0.000 |
| `blk.*.attn_v.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 2048×512 | BF16, Q4_K | 2.00 | 0.020 |
| `blk.*.indexer.k_norm.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 128 | F32 | 0.00 | 0.000 |
| `blk.*.indexer.k_proj.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 2048×128 | BF16 | 0.50 | 0.005 |
| `blk.*.indexer.q_norm.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 128 | F32 | 0.00 | 0.000 |
| `blk.*.indexer.q_proj.weight` | 3, 7, 11, 15, 19, 23, 27, 31, 35, 39-40 | 2048×512 | BF16 | 2.00 | 0.021 |
| `blk.*.nextn.eh_proj.weight` | 40 | 4096×2048 | Q4_K | 4.50 | 0.004 |
| `blk.*.nextn.enorm.weight` | 40 | 2048 | F32 | 0.01 | 0.000 |
| `blk.*.nextn.hc_head_down.weight` | 40 | 8192×256 | Q4_K | 1.12 | 0.001 |
| `blk.*.nextn.hc_head_norm.weight` | 40 | 8192 | F32 | 0.03 | 0.000 |
| `blk.*.nextn.hc_head_up.weight` | 40 | 256×8192 | Q4_K | 1.12 | 0.001 |
| `blk.*.nextn.hnorm.weight` | 40 | 8192 | F32 | 0.03 | 0.000 |

## Dump: Engram (split 2/2)

| field | value |
|---|---|
| file size | 21760487616 (20.27 GiB) |
| GGUF version | 3 |
| alignment | 32 |
| data offset | 192 (0.0 MiB header) |
| metadata keys | 3 |
| tensors | 1 |
| parameters | 20480458752 (20.48 B) |
| tensor data | 20.27 GiB |

### Metadata

| key | type | value |
|---|---|---|
| `split.no` | u16 | 1 |
| `split.count` | u16 | 2 |
| `split.tensors.count` | i32 | 912 |

### Tensors by type

| type | bpw | tensors | params (M) | GiB |
|---|---:|---:|---:|---:|
| Q8_0 | 8.50 | 1 | 20480.5 | 20.266 |

### Tensors by role

| role | tensors | params (M) | GiB |
|---|---:|---:|---:|
| engram | 1 | 20480.5 | 20.266 |

### Tensor patterns (`blk.N.` collapsed)

| pattern | layers | shape (ggml order) | types | MiB/layer (max) | GiB total |
|---|---|---|---|---:|---:|
| `per_layer_token_embd.weight` | — | 128×160003584 | Q8_0 | 20752.42 | 20.266 |

