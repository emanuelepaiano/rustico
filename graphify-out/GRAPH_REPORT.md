# Graph Report - rustico  (2026-12-10)

## Corpus Check
- 187 files · ~303,785 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 20 file(s) not represented in the graph (top: .bin 17, .jsonl 2, (none) 1)

## Summary
- 2746 nodes · 6520 edges · 144 communities (114 shown, 30 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 270 edges (avg confidence: 0.84)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `95c2fde7`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- GraphError
- Dequantization Library
- GPU Quant & Golden Tests
- Milestones & Bench Docs
- MMVQ & Quant Kernels
- CPU SIMD Quant Kernels
- Backend Trait
- GGML Types
- CUDA Quantized Matmul
- CUDA Device & Mapped Memory
- blocks.cu
- ops.rs
- rustico-server/src/tests.rs
- GGUF Values
- Model Spec Doc
- Engine Scheduler & Run
- CPU Reference QSA
- CPU Backend
- mmq.cu
- CPU Golden Block Tests
- GPU Backend Op Tests
- Sampler
- GGUF File & Header
- plan.rs
- Chat Template
- GGUF Tests & Splits
- CPU Kernel Tests
- Scheduler Core
- dn_delta
- Progress Decisions M4
- App Spec Overview
- Inspect & KV Offload CLI
- Perplexity
- CPU Expert Kernels
- CPU Thread Pool
- Reference DeltaNet
- Reference Engram
- CachePolicy
- Expert Access Simulator
- GGUF Errors & Parsing
- Golden Harness & Template
- Scheduler Tests
- Reference Common Ops
- Model Config
- Host Hardware Bench
- GgufModel
- rustico-cuda/src/backend.rs
- GGUF Writer
- Architecture & ADRs
- BPE Tokenizer
- golden_backend.rs
- CUDA Basic Kernel Tests
- CLI Entry
- Reference Hyper-Connections
- gpu.rs
- Plan Results
- Tokenizer Encode
- kv_u8
- Config Metadata
- Activation Dump Tool
- reference/model.rs
- common.cuh
- FinishReason
- kernels/mod.rs
- run.rs
- Expert Kernel Bench
- Forward
- Template Reference Tools
- Tokenizer Loading
- Unicode Flags
- GGML Rounding Reference
- Expert Sim Deps
- MemPool
- CUDA Backend Bench Doc
- Progress Reference Blocks
- Token Types
- Reference Run Bench
- paged.rs
- Progress KV in RAM
- Host Expert Memory
- CUDA Pool Bench Doc
- Golden Logits Bench Doc
- Memory Plan Bench Doc
- Hybrid MoE Bench Doc
- Progress Hybrid MoE
- Prefill GPU Threshold
- Pinned Buffers
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- Quant Quality Bench
- Dequant C Reference
- Progress Backend & Arena
- Expert Trace Tool
- Sampler Reference Tool
- Progress Goals & Quant
- quant_kernels.rs
- CPU Experts Bench Doc
- Expert Access Doc
- Session Prompt Docs
- api.rs
- Tokenizer C++ Ref
- Activation Dump Scripts
- CUDA Basic Kernels Doc
- Check Script
- Graph Workspace
- Chat Template Ref Build
- Dequant Ref Build
- Expert Trace Build
- Sampler Ref Build
- Tokenizer Ref Build
- Web Dashboard
- rustico-server/src/lib.rs
- rustico-kv Crate
- src/kernels.rs
- rustico-spec Crate
- AppState
- golden_dequant.rs
- read_events
- stop.rs
- rustico-tokenizer/src/tests.rs
- block_scan
- .partition_special
- Bpe
- golden.rs
- 2026-12-10 — Scheduler e server: decode con più sequenze
- instant
- Model
- 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k
- cb_eval
- 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci
- types.rs
- 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- golden_sampler.rs
- 2026-12-10 — KV q4_0 e KV paginata

## God Nodes (most connected - your core abstractions)
1. `GgmlType` - 122 edges
2. `CudaBackend` - 103 edges
3. `DeviceBuf` - 93 edges
4. `WeightError` - 85 edges
5. `PROGRESS.md - rustico status and session log` - 67 edges
6. `Stream` - 65 edges
7. `GgufModel` - 51 edges
8. `QsaDims` - 47 edges
9. `Device` - 46 edges
10. `Backend` - 46 edges

## Surprising Connections (you probably didn't know these)
- `Golden tokenizer expected ids (plain vs parse_special, llama.cpp)` --shares_data_with--> `matches_llama_cpp()`  [INFERRED]
  tests/golden/tokenizer/expected.txt → crates/rustico-tokenizer/tests/golden.rs
- `Contesto` --references--> `dn_delta()`  [INFERRED]
  docs/adr/ADR-003-deltanet-chunked.md → crates/rustico-cuda/kernels/blocks.cu
- `Modello completo` --references--> `dn_delta()`  [INFERRED]
  docs/bench/2026-12-10-mmq.md → crates/rustico-cuda/kernels/blocks.cu
- `2026-12-10 — Profilo del prefill: quanto pesa la ricorrenza DeltaNet` --references--> `dn_delta()`  [INFERRED]
  docs/bench/2026-12-10-prefill-profile.md → crates/rustico-cuda/kernels/blocks.cu
- `Kernel` --references--> `qsa_select()`  [INFERRED]
  docs/bench/2026-12-10-flash-attention.md → crates/rustico-cuda/kernels/blocks.cu

## Import Cycles
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-cuda/src/device.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/device.rs`
- 2-file cycle: `crates/rustico-cuda/src/kernels.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/kernels.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/sampler.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/stop.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/threshold.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-server/src/api.rs -> crates/rustico-server/src/lib.rs -> crates/rustico-server/src/api.rs`
- 2-file cycle: `crates/rustico-backend/src/lib.rs -> crates/rustico-backend/src/tensor.rs -> crates/rustico-backend/src/lib.rs`
- 3-file cycle: `crates/rustico-backend/src/backend.rs -> crates/rustico-backend/src/tensor.rs -> crates/rustico-backend/src/lib.rs -> crates/rustico-backend/src/backend.rs`
- 3-file cycle: `crates/rustico-cuda/src/device.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/device.rs`
- 3-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`

## Hyperedges (group relationships)
- **APP.md section 3 vs real GGUF discoveries** — docs_model_qwen4_35b_a3b_app_md_section3, docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_mtp_nextn_layer, docs_model_qwen4_35b_a3b_attention_layer_layout, docs_model_qwen4_35b_a3b_deltanet, docs_model_qwen4_35b_a3b_hyper_connections, docs_model_qwen4_35b_a3b_indexer, docs_model_qwen4_35b_a3b_rope_sections [EXTRACTED 1.00]
- **Backend trait implementations (CPU reference, CUDA, block ops)** — app_backend_trait, progress_cpu_backend, progress_cuda_backend, docs_adr_adr_002_backend_trait_block_level_ops, app_rustico_cpu, app_rustico_cuda [EXTRACTED 1.00]
- **Golden logits prompt corpus (it, en, code, chat, numbers, multilingual, eos boundaries)** — tests_golden_logits_prompts_01_it_prosa_prompt, tests_golden_logits_prompts_02_en_prose_prompt, tests_golden_logits_prompts_03_rust_code_prompt, tests_golden_logits_prompts_05_numbers_prompt, tests_golden_logits_prompts_06_multilingual_prompt, tests_golden_logits_prompts_07_eos_boundaries_prompt, tests_golden_logits_readme_golden_logits_harness [EXTRACTED 1.00]
- **KV a livelli per contesti oltre 64k** — docs_bench_2026_12_10_kv_ram_kv_offload, docs_bench_2026_12_10_kv_ram_alloc_mapped, docs_bench_2026_12_10_kv_ram_prefill_window, docs_bench_2026_12_10_kv_ram_kv_block_cache, docs_bench_2026_12_10_kv_ram_pool_reserve [EXTRACTED 1.00]
- **Hybrid MoE offload (VRAM cache + CPU experts)** — progress_hybrid_moe, progress_cache_policy, progress_cpu_experts, progress_thread_pool, progress_memory_planner, progress_d_002 [EXTRACTED 1.00]
- **Long-context KV in RAM pipeline** — progress_kv_offload, progress_mapped_host, progress_kv_block_cache, progress_memory_planner, progress_d_030 [EXTRACTED 1.00]
- **M2 CPU reference blocks composing the qwen4exp graph** — progress_reference_model, progress_deltanet_reference, progress_qsa_reference, progress_hc_reference, progress_engram_reference, progress_moe_reference, progress_mtp_reference [EXTRACTED 1.00]
- **Qwen4exp architecture blocks** — app_qwen4_35b_a3b, app_gated_deltanet, app_qwen_sparse_attention, app_indexer, app_engram, app_hyper_connections, app_mtp [EXTRACTED 1.00]
- **Correctness validation vs llama.cpp (logits, perplexity, quant KL)** — docs_bench_2026_12_09_golden_logits_golden_logits_harness, docs_bench_2026_12_09_perplexity_perplexity_eval, docs_bench_2026_12_09_golden_logits_kl_divergence, docs_bench_2026_12_09_quant_quality_doc [INFERRED 0.75]
- **GPU decode optimization backlog (mmvq, kernel fusion, CUDA graphs/sync)** — docs_bench_2026_12_09_cuda_quant_matvec_mmvq, docs_bench_2026_12_09_cuda_basic_kernels_kernel_fusion, docs_bench_2026_12_09_cuda_backend_decode_bottlenecks, docs_budget_decode_levers [INFERRED 0.75]
- **Engram/PLE pipeline: split-2 hash table + layer-1 projections** — docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_tensors_ple_projection_tensors, docs_model_qwen4_35b_a3b_tensors_per_layer_token_embd, docs_model_qwen4_35b_a3b_gguf_split_files, docs_model_qwen4_35b_a3b_decision_d004 [INFERRED 0.85]
- **Hybrid expert placement: VRAM LFU cache + CPU AVX2 experts under budget** — docs_bench_2026_12_10_hybrid_moe_hybrid_moe, docs_bench_2026_12_09_memory_plan_expert_cache, docs_bench_expert_access_lfu_decay, docs_bench_2026_12_10_cpu_experts_avx2_expert_kernels, docs_bench_2026_12_09_memory_plan_memory_plan [INFERRED 0.85]
- **Ottimizzazioni decode che portano M4 a 64k in 6 GB** — docs_bench_2026_12_10_kv_64k_kv_cache_q8_0, docs_bench_2026_12_10_kv_64k_qsa_select, docs_bench_2026_12_10_kv_64k_flash_decoding, docs_bench_2026_12_10_mmvq_mmvq_kernel, docs_bench_2026_12_10_mmvq_grouped_experts, docs_bench_2026_12_10_mmvq_disable_event_tracking [INFERRED 0.85]
- **Per-layer block components of qwen4exp (mixer + hyper-connections + MoE FFN)** — docs_model_qwen4_35b_a3b_tensors_deltanet_tensors, docs_model_qwen4_35b_a3b_tensors_full_attention_tensors, docs_model_qwen4_35b_a3b_tensors_indexer_tensors, docs_model_qwen4_35b_a3b_tensors_hyper_connection_tensors, docs_model_qwen4_35b_a3b_tensors_router_tensor, docs_model_qwen4_35b_a3b_tensors_routed_expert_tensors, docs_model_qwen4_35b_a3b_tensors_shared_expert_tensors [INFERRED 0.85]
- **Tokenizer golden fixtures vs llama.cpp** — tests_golden_tokenizer_expected_expected_token_ids, tests_golden_tokenizer_attrs_token_attributes, tests_golden_tokenizer_expected_special_token_parsing [INFERRED 0.95]

## Communities (144 total, 30 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.06
Nodes (17): attend_names(), AttentionState, CudaBackend, DeltaNetState, EngramState, GpuExpert, grid2(), invalid() (+9 more)

### Community 1 - "GraphError"
Cohesion: 0.08
Nodes (16): ModelRunner, ModelRunner<'_, 'm, B>, Checkpoint, GraphError, Backend, Usage, View, LayerMark (+8 more)

### Community 2 - "Dequantization Library"
Cohesion: 0.08
Nodes (46): bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs() (+38 more)

### Community 3 - "GPU Quant & Golden Tests"
Cohesion: 0.08
Nodes (31): CudaOptions, ExpertPlacement, Hybrid, Vram, argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl() (+23 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (50): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), rustico bench (stile llama-bench), Throttling termico GPU laptop (900 MHz), 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB (+42 more)

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.11
Nodes (37): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+29 more)

### Community 6 - "CPU SIMD Quant Kernels"
Cohesion: 0.09
Nodes (54): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+46 more)

### Community 8 - "GGML Types"
Cohesion: 0.05
Nodes (38): TYPES, GgmlType, BF16, F16, F32, F64, F8_E4M3, I16 (+30 more)

### Community 9 - "CUDA Quantized Matmul"
Cohesion: 0.11
Nodes (38): Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), swiglu_f32(), Blas, dequant() (+30 more)

### Community 10 - "CUDA Device & Mapped Memory"
Cohesion: 0.04
Nodes (20): Device, DeviceInfo, Event, scalar!, MappedHost, PinnedBuf, Scalar, Sealed (+12 more)

### Community 11 - "blocks.cu"
Cohesion: 0.14
Nodes (7): bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), qsa_pool(), qsa_split_q(), sigmoidf_()

### Community 12 - "ops.rs"
Cohesion: 0.12
Nodes (18): Rope, CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, get_rows() (+10 more)

### Community 13 - "rustico-server/src/tests.rs"
Cohesion: 0.10
Nodes (13): api_key_is_required_except_for_health(), byte_chars(), call(), completion_plain_stop_and_eog(), completion_stream(), EOG, expected(), Fake (+5 more)

### Community 14 - "GGUF Values"
Cohesion: 0.05
Nodes (28): Value, Array, Bool, F32, F64, I16, I32, I64 (+20 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.11
Nodes (38): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, docs/bench/hw.md RAM bandwidth measurement, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), Qwen4-35B-A3B GGUF dump (target model) (+30 more)

### Community 16 - "Engine Scheduler & Run"
Cohesion: 0.10
Nodes (23): Active, Client, collect(), Event, Error, Started, Finish, Job (+15 more)

### Community 17 - "CPU Reference QSA"
Cohesion: 0.18
Nodes (14): AttentionMark, QsaDims, select_positions(), rms_norm(), rms_norm_groups(), attend(), attention_is_weighted_average(), block_scores() (+6 more)

### Community 18 - "CPU Backend"
Cohesion: 0.09
Nodes (12): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, EngramState, WeightError, Quant (+4 more)

### Community 19 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.26
Nodes (26): silu(), Act, act_dir(), bf16_roundtrip(), compare(), deltanet_matches_llama_cpp(), engram_matches_llama_cpp(), f32_vec() (+18 more)

### Community 21 - "GPU Backend Op Tests"
Cohesion: 0.14
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 22 - "Sampler"
Cohesion: 0.12
Nodes (13): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+5 more)

### Community 23 - "GGUF File & Header"
Cohesion: 0.07
Nodes (13): DEFAULT_ALIGNMENT, GgufFile, GgufHeader, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, TensorInfo (+5 more)

### Community 24 - "plan.rs"
Cohesion: 0.12
Nodes (24): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), buffers(), dims(), GEMM_TILE (+16 more)

### Community 25 - "Chat Template"
Cohesion: 0.10
Nodes (18): ServerConfig, ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, float_repr_like_python() (+10 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.19
Nodes (18): parse_split_path(), split_path(), bad_alignment_rejected(), custom_alignment(), every_truncation_is_an_error_not_a_panic(), inconsistent_splits_rejected(), mmap_tensor_data(), open_by_first_split_and_explicit_files() (+10 more)

### Community 27 - "CPU Kernel Tests"
Cohesion: 0.22
Nodes (19): sample_layers(), matvec_rows(), block_bytes(), FF, host_bytes_and_calibration(), kernel_throughput(), matches_serial_reference_and_f32(), matvec_rows_and_unsupported() (+11 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.13
Nodes (9): ConfigError, Done, Token, Load, Scheduler<F>, Slot<S, C>, Work, Decode (+1 more)

### Community 29 - "dn_delta"
Cohesion: 0.12
Nodes (12): dn_conv(), dn_delta(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, 2026-12-10 — Gated DeltaNet a blocchi (ADR-003) (+4 more)

### Community 30 - "Progress Decisions M4"
Cohesion: 0.11
Nodes (22): rustico_tokenizer::chat::ChatTemplate (minijinja), rustico-cuda build.rs (nvcc fatbin, NVRTC fallback), GgufModel split loader, GGUF v2/v3 parser on mmap + rustico inspect, M0 Setup e baseline, M1 GGUF + tokenizer, M2 CPU reference, M3 CUDA base (+14 more)

### Community 31 - "App Spec Overview"
Cohesion: 0.09
Nodes (25): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), Engram n-gram embedding (20B params, disk + RAM cache), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet (linear attention, 30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), GSQ-RCO-IQ3_XXS reference quant, Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual, low-rank 256) (+17 more)

### Community 32 - "Inspect & KV Offload CLI"
Cohesion: 0.12
Nodes (17): cache_type(), clip(), collapse(), collapse_and_ranges(), fmt_dims(), GIB, md_cell(), MIB (+9 more)

### Community 33 - "Perplexity"
Cohesion: 0.12
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 34 - "CPU Expert Kernels"
Cohesion: 0.15
Nodes (15): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+7 more)

### Community 35 - "CPU Thread Pool"
Cohesion: 0.17
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 36 - "Reference DeltaNet"
Cohesion: 0.15
Nodes (17): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights, DeltaNetWeights<'a> (+9 more)

### Community 37 - "Reference Engram"
Cohesion: 0.10
Nodes (13): EngramMark, EngramParams, hash_rows(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramWeights, EngramWeights<'a> (+5 more)

### Community 38 - "CachePolicy"
Cohesion: 0.06
Nodes (23): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+15 more)

### Community 39 - "Expert Access Simulator"
Cohesion: 0.08
Nodes (15): config(), advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, zero_budget_reads_through(), DecayLfu (+7 more)

### Community 40 - "GGUF Errors & Parsing"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 41 - "Golden Harness & Template"
Cohesion: 0.08
Nodes (18): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn) (+10 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.19
Nodes (23): cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), Fake, FakeError, FakeState (+15 more)

### Community 43 - "Reference Common Ops"
Cohesion: 0.11
Nodes (15): imrope_equals_neox_for_text_positions(), Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm_groups_per_head(), rms_norm_unit_rms(), Rope (+7 more)

### Community 44 - "Model Config"
Cohesion: 0.15
Nodes (14): ConfigError, Invalid, Tensor, UnsupportedArch, EngramConfig, HyperConnConfig, IndexerConfig, LayerKind (+6 more)

### Community 45 - "Host Hardware Bench"
Cohesion: 0.13
Nodes (11): hw(), scan(), HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range() (+3 more)

### Community 47 - "GgufModel"
Cohesion: 0.13
Nodes (30): DeltaNetViews, EngramViews, HcMixViews, MoeViews, MtpViews, QsaViews, SharedExpertViews, QTensor (+22 more)

### Community 48 - "rustico-cuda/src/backend.rs"
Cohesion: 0.06
Nodes (35): ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, AttentionWeights, DeltaNetWeights, dn_chunk_cfg() (+27 more)

### Community 49 - "GGUF Writer"
Cohesion: 0.22
Nodes (11): GgufWriter, PendingTensor, put_str(), put_value(), cfg(), layer_kinds_fall_back_to_interval(), no_engram_is_fine(), parses_toy_config() (+3 more)

### Community 50 - "Architecture & ADRs"
Cohesion: 0.14
Nodes (15): RUSTICO_NVRTC runtime kernel compilation fallback, Backend trait (layer-friendly ops), rustico-backend crate, rustico-cpu crate, rustico-cuda crate, rustico-gguf crate (GGUF parser, mmap), rustico-model crate, ADR-001 Stack: Rust + cudarc + own .cu kernels, no ML framework (+7 more)

### Community 51 - "BPE Tokenizer"
Cohesion: 0.20
Nodes (8): EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer, Qwen35

### Community 52 - "golden_backend.rs"
Cohesion: 0.31
Nodes (8): argmax(), batched_backend_equals_reference(), model(), same_bits(), Logits, All, Last, None

### Community 53 - "CUDA Basic Kernel Tests"
Cohesion: 0.31
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 54 - "CLI Entry"
Cohesion: 0.15
Nodes (12): Cli, Cmd, Bench, BenchExperts, Hw, Inspect, Perplexity, Run (+4 more)

### Community 55 - "Reference Hyper-Connections"
Cohesion: 0.13
Nodes (15): HcDims, combine(), gated_mean(), HcMixWeights<'a>, init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean() (+7 more)

### Community 57 - "Plan Results"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 59 - "kv_u8"
Cohesion: 0.26
Nodes (15): att_stage(), fa_pack(), kv_at(), kv_f2h(), kv_h2f(), kv_store_f16(), kv_store_q4_0(), kv_store_q8_0() (+7 more)

### Community 60 - "Config Metadata"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 61 - "Activation Dump Tool"
Cohesion: 0.16
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 62 - "reference/model.rs"
Cohesion: 0.14
Nodes (21): MtpDims, route(), HcMixWeights, Matrix, Layer, Mixer, Recurrent, Sparse (+13 more)

### Community 63 - "common.cuh"
Cohesion: 0.18
Nodes (4): rms_norm_f32(), softmax_f32(), block_max(), block_sum()

### Community 64 - "FinishReason"
Cohesion: 0.40
Nodes (5): FinishReason, Cancelled, Context, Length, Stop

### Community 65 - "kernels/mod.rs"
Cohesion: 0.36
Nodes (11): available(), dot_fn(), dot_fn(), dot_fn(), DotFn, implementation(), supported(), dot_fn() (+3 more)

### Community 66 - "run.rs"
Cohesion: 0.13
Nodes (15): Args, run(), Tokens, tokens_are_in_range_and_reproducible(), finish(), GpuArgs, load(), Args (+7 more)

### Community 67 - "Expert Kernel Bench"
Cohesion: 0.18
Nodes (8): Args, et(), Layer, Raw, rng(), run(), tensor(), ExpertTensor

### Community 68 - "Forward"
Cohesion: 0.22
Nodes (5): Forward, Reuse, Extend, Fresh, Rewind

### Community 70 - "Tokenizer Loading"
Cohesion: 0.18
Nodes (8): Result, TokenizerError, Invalid, Missing, Unsupported, byte_to_char_table(), CATEGORY_RANGES, WHITESPACE

### Community 71 - "Unicode Flags"
Cohesion: 0.17
Nodes (6): Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE

### Community 72 - "GGML Rounding Reference"
Cohesion: 0.32
Nodes (9): bf16(), enabled(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid() (+1 more)

### Community 73 - "Expert Sim Deps"
Cohesion: 0.47
Nodes (12): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-model (+4 more)

### Community 74 - "MemPool"
Cohesion: 0.08
Nodes (16): DeviceBuf, LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX (+8 more)

### Community 75 - "CUDA Backend Bench Doc"
Cohesion: 0.22
Nodes (10): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+2 more)

### Community 76 - "Progress Reference Blocks"
Cohesion: 0.22
Nodes (9): reference::deltanet Gated DeltaNet, reference::ggml_round activation rounding emulation, Golden logits harness vs llama.cpp, reference::hc hyper-connections (4 streams), reference::moe router top-8 + shared expert, reference::mtp MTP layer, rustico_engine::perplexity, reference::qsa Qwen Sparse Attention (+1 more)

### Community 77 - "Token Types"
Cohesion: 0.22
Nodes (8): TokenType, Byte, Control, Normal, Undefined, Unknown, Unused, UserDefined

### Community 78 - "Reference Run Bench"
Cohesion: 0.25
Nodes (8): rustico run on CPU Reference Graph, CPU Reference Graph (rustico_cpu::reference::model, f64 accumulation), set_threads (row-split matvec threading), llama.cpp Baseline Qwen4-35B-A3B, M4 exit criterion: >= 30 tok/s @ 64k on IQ3_XXS, Thermal Benchmark Protocol (Performance profile, 180 s cooldown, alternated configs), bench-llamacpp.sh script, temp()

### Community 79 - "paged.rs"
Cohesion: 0.06
Nodes (11): check(), page_size(), PagedRows, PagedStats, prop(), update(), main(), post() (+3 more)

### Community 80 - "Progress KV in RAM"
Cohesion: 0.28
Nodes (5): CudaOptions (kv_host, kv_cache_blocks, max_ctx), reference::engram (hash n-gram lookup, dilated conv), rustico_cpu::engram::EngramRows (CLOCK row cache on disk mmap), Device::alloc_mapped / MappedHost, rustico_moe::plan placement planner (--vram-budget)

### Community 81 - "Host Expert Memory"
Cohesion: 0.29
Nodes (6): HostBytes, Copied, HostBytes<'m>, Mapped, HostOptions, lock_range()

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.29
Nodes (8): cudarc 0.19, CUDA Memory Pool & Transfers Benchmark, rustico-cuda Memory Pool (stream-ordered cuMemAllocAsync), OutOfBudget error, Reference Machine Hardware Measurements, Asymmetric DIMM (Intel Flex Memory) single-channel RAM, PCIe 6.3 GB/s Bottleneck (~25% of Gen4 x16), rustico hw tool

### Community 83 - "Golden Logits Bench Doc"
Cohesion: 0.25
Nodes (8): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp

### Community 84 - "Memory Plan Bench Doc"
Cohesion: 0.25
Nodes (8): Memory Plan (inspect --vram-budget) Benchmark, Indexer Raw Keys (only incomplete block kept), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, Weight Arena for Resident Tensors, Decode Budget with Real Measurements, Decode Speed Levers (expert cache, sparse attention, CPU kernels, hugepages), O9 Target (>= 40 tok/s decode @ 64k)

### Community 85 - "Hybrid MoE Bench Doc"
Cohesion: 0.32
Nodes (8): Expert Cache (VRAM), AVX2 Q8_K Expert Kernels, Hybrid MoE First Full-Model Run, Persisted Expert Statistics Warm-up (--expert-stats), Hybrid MoE (VRAM expert cache + CPU missed experts), llama.cpp --n-cpu-moe (layer-static expert offload), LFU-decay Expert Cache Policy, Decode Cost Model t = G + E·W_cpu + ctx(d)

### Community 86 - "Progress Hybrid MoE"
Cohesion: 0.25
Nodes (5): rustico_moe::CachePolicy (LFU with decay), CpuExperts AVX2 expert FFN kernels (Q8_K activations), tools/expert-trace + expert-sim (expert access distribution), Prefill expert streaming with double pinned staging, threads::ThreadPool (pinned workers)

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.21
Nodes (13): qsa_attend_combine(), qsa_scores(), qsa_select(), sel_key(), 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`, Con raffreddamento: CPU in modalità performance, ventole al massimo, Confronto con llama.cpp nelle stesse condizioni, Correttezza (+5 more)

### Community 90 - "Quant Quality Bench"
Cohesion: 0.29
Nodes (6): Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL, GSQ-RCO-IQ3_XXS quant, UD-Q4_K_M quant, UD-Q8_K_XL reference quant, Decision D-013 (quant choice GSQ-RCO vs UD-Q4_K_M), quant-quality.sh script

### Community 92 - "Progress Backend & Arena"
Cohesion: 0.29
Nodes (6): rustico_backend::Backend trait, CudaBackend, Backend::Embedding token embedding kept in RAM, MemPool caching allocator with VRAM budget, rustico_model::qwen4exp production graph (Model, State, Workspace), rustico_cuda::WeightArena

### Community 93 - "Expert Trace Tool"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 94 - "Sampler Reference Tool"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 95 - "Progress Goals & Quant"
Cohesion: 0.40
Nodes (3): Reference quant GSQ-RCO-IQ3_XXS, llama.cpp baseline benchmark (30.1 tok/s @64k), Goal O9: decode >= 40 tok/s @ 64k

### Community 96 - "quant_kernels.rs"
Cohesion: 0.33
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 97 - "CPU Experts Bench Doc"
Cohesion: 0.40
Nodes (5): AVX-512 VNNI + VBMI lever, rustico bench-experts, calibrate_threads, CPU Expert Kernels (AVX2, Q8_K) Benchmark, HostOptions::hugepages (THP copy)

### Community 98 - "Expert Access Doc"
Cohesion: 0.50
Nodes (5): Byte Hit Rate metric, Expert Access Distribution & VRAM Cache Hit Rate, tools/expert-sim, tools/expert-trace, LRU Policy

### Community 99 - "Session Prompt Docs"
Cohesion: 0.50
Nodes (3): AGENTS.md (agent instructions), APP.md (rustico specification), PROMPT.md (session start prompt)

### Community 100 - "api.rs"
Cohesion: 0.12
Nodes (15): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text (+7 more)

### Community 103 - "CUDA Basic Kernels Doc"
Cohesion: 1.00
Nodes (3): CUDA Basic Kernels (rms_norm, softmax, swiglu, add_assign, rope, get_rows), CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual)

### Community 117 - "rustico-server/src/lib.rs"
Cohesion: 0.08
Nodes (4): auth(), JsonBody<T>, router(), serve()

### Community 120 - "src/kernels.rs"
Cohesion: 0.13
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 122 - "AppState"
Cohesion: 0.32
Nodes (12): ApiError, AppState, chat_completions(), completions(), detokenize(), health(), JsonBody, models() (+4 more)

### Community 123 - "golden_dequant.rs"
Cohesion: 0.24
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 124 - "read_events"
Cohesion: 0.13
Nodes (13): Timings, Usage, Kind, Chat, Completion, Piece, Done, Error (+5 more)

### Community 125 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 126 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.29
Nodes (10): split_qwen35(), bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), split_covers_input(), strs(), toy() (+2 more)

### Community 127 - "block_scan"
Cohesion: 0.20
Nodes (9): block_scan(), kvc_copy(), kvc_plan(), qsa_tile_blocks(), 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, Kernel, Prestazioni (+1 more)

### Community 128 - ".partition_special"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 129 - "Bpe"
Cohesion: 0.36
Nodes (3): Bigram, Bpe, Symbol

### Community 130 - "golden.rs"
Cohesion: 0.44
Nodes (7): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer()

### Community 131 - "2026-12-10 — Scheduler e server: decode con più sequenze"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Scheduler e server: decode con più sequenze, `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl)

### Community 132 - "instant"
Cohesion: 0.43
Nodes (5): best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport

### Community 133 - "Model"
Cohesion: 0.16
Nodes (6): ModelRunner<'a, 'm, B>, Layer, Mixer, Recurrent, Sparse, Model

### Community 134 - "2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`

### Community 136 - "2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci"
Cohesion: 0.33
Nodes (5): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`)

### Community 138 - "2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati)

### Community 140 - "golden_sampler.rs"
Cohesion: 1.00
Nodes (3): logits(), p1(), sampler_matches_llama_cpp()

### Community 141 - "2026-12-10 — KV q4_0 e KV paginata"
Cohesion: 0.50
Nodes (3): 2026-12-10 — KV q4_0 e KV paginata, KV paginata (default; `--no-paged-kv` per il vecchio comportamento), KV q4_0 (`--cache-type-k/v q4_0`)

## Knowledge Gaps
- **256 isolated node(s):** `Shape`, `Quant`, `wq`, `xq`, `ws` (+251 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 744 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **30 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GgmlType` connect `GGML Types` to `CudaBackend`, `Dequantization Library`, `GPU Quant & Golden Tests`, `CPU SIMD Quant Kernels`, `CUDA Quantized Matmul`, `CUDA Device & Mapped Memory`, `types.rs`, `.all`, `GGUF File & Header`, `plan.rs`, `CPU Kernel Tests`, `CPU Expert Kernels`, `Reference Common Ops`, `GgufModel`, `rustico-cuda/src/backend.rs`, `GGUF Writer`, `reference/model.rs`, `kernels/mod.rs`, `Expert Kernel Bench`, `GGML Rounding Reference`, `quant_kernels.rs`, `golden_dequant.rs`?**
  _High betweenness centrality (0.145) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Shape`, `Quant`, `wq` to the rest of the system?**
  _256 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.06292134831460675 - nodes in this community are weakly interconnected._
- **Why does `Backend` connect `Backend Trait` to `CudaBackend`, `GraphError`, `run.rs`, `GPU Quant & Golden Tests`, `Reference Engram`, `C++ Reference Tools`, `GgufModel`, `rustico-cuda/src/backend.rs`, `CPU Reference QSA`, `CPU Backend`, `GPU Backend Op Tests`?**
  _High betweenness centrality (0.063) - this node is a cross-community bridge._
- **Should `GraphError` be split into smaller, more focused modules?**
  _Cohesion score 0.08478513356562137 - nodes in this community are weakly interconnected._
- **Why does `CudaBackend` connect `CudaBackend` to `run.rs`, `CPU Expert Kernels`, `GPU Quant & Golden Tests`, `Backend Trait`, `CUDA Quantized Matmul`, `MemPool`, `CUDA Device & Mapped Memory`, `ops.rs`, `paged.rs`, `rustico-cuda/src/backend.rs`, `GPU Backend Op Tests`, `gpu.rs`?**
  _High betweenness centrality (0.046) - this node is a cross-community bridge._