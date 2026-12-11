# Graph Report - rustico  (2026-12-11)

## Corpus Check
- 209 files · ~346,374 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: .bin 17, (none) 3, .toml 2)

## Summary
- 3380 nodes · 7981 edges · 158 communities (131 shown, 27 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 319 edges (avg confidence: 0.84)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `dc19d835`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- State
- rustico-quant/src/lib.rs
- basic_kernels.rs
- Milestones & Bench Docs
- MMVQ & Quant Kernels
- router.rs
- Backend Trait
- GGML Types
- CUDA Quantized Matmul
- router_tests.rs
- blocks.cu
- threads.rs
- rustico-server/src/tests.rs
- GGUF Values
- Model Spec Doc
- Engine Scheduler & Run
- EngramParams
- CPU Backend
- mmq.cu
- CPU Golden Block Tests
- backend_ops.rs
- Sampler
- GGUF File & Header
- plan.rs
- kernels/tests.rs
- GGUF Tests & Splits
- avx2.rs
- Scheduler Core
- dn_delta
- Progress Decisions M4
- App Spec Overview
- Inspect & KV Offload CLI
- Perplexity
- kernels/experts.rs
- disk.rs
- Reference DeltaNet
- Fake
- CachePolicy
- respond
- GGUF Errors & Parsing
- Golden Harness & Template
- Scheduler Tests
- Device
- ModelConfig
- instant
- expert_trace.cpp
- GgufModel
- GraphError
- GGUF Writer
- Architecture & ADRs
- rustico-tokenizer/src/lib.rs
- rustico-server/src/lib.rs
- monitor.rs
- steps
- HcDims
- HostBuffer
- Plan Results
- q8_at
- Cmd
- src/kernels.rs
- Activation Dump Tool
- .bad
- common.cuh
- paged.rs
- ops.rs
- gpu.rs
- Router
- Forward
- Template Reference Tools
- bench_experts.rs
- Unicode Flags
- GGML Rounding Reference
- Expert Sim Deps
- MemPool
- CUDA Backend Bench Doc
- Progress Reference Blocks
- Guida pratica a rustico
- Reference Run Bench
- QsaDims
- Progress KV in RAM
- Model
- CUDA Pool Bench Doc
- Golden Logits Bench Doc
- Memory Plan Bench Doc
- Hybrid MoE Bench Doc
- Progress Hybrid MoE
- Prefill GPU Threshold
- expert-sim/src/main.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- AppState
- Dequant C Reference
- Progress Backend & Arena
- Expert Trace Tool
- Sampler Reference Tool
- Progress Goals & Quant
- quant_kernels.rs
- golden.rs
- rustico-cli/src/main.rs
- rustico
- golden_backend.rs
- ids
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
- prefix.rs
- api.rs
- ngram.rs
- RouterConfig
- quant.cu
- rustico-cpu/src/hwbench.rs
- vulkan-spike/src/main.rs
- rustico
- .new
- stop.rs
- ADR-004 — Secondo backend: Vulkan prima, ROCm dopo
- PinnedBuf<T>
- rustico-tokenizer/src/tests.rs
- run.rs
- pathbuf
- 2026-12-10 — Scheduler e server: decode con più sequenze
- read_events
- Fake
- ADR-005 — Stack Intel (piano futuro)
- Entry<P, C>
- 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci
- Workspace
- 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- 7. Setup e tuning su hardware diverso
- 2026-12-10 — KV q4_0 e KV paginata
- Mode
- LayerState
- QsaDims
- rustico-cuda/src/backend.rs
- Speculative decoding con drafter n-gram (M7, prima parte)
- LocalKind
- .partition_special
- Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`
- vulkan-spike
- golden_logits.rs
- .qwen4exp
- .from_gguf
- Tokenizer
- TokenType
- [0.1.0] — 2026-12-11

## God Nodes (most connected - your core abstractions)
1. `GgmlType` - 125 edges
2. `CudaBackend` - 111 edges
3. `DeviceBuf` - 94 edges
4. `WeightError` - 89 edges
5. `PROGRESS.md - rustico status and session log` - 68 edges
6. `Stream` - 65 edges
7. `QsaDims` - 54 edges
8. `GgufModel` - 52 edges
9. `Backend` - 51 edges
10. `Device` - 46 edges

## Surprising Connections (you probably didn't know these)
- `Golden tokenizer expected ids (plain vs parse_special, llama.cpp)` --shares_data_with--> `matches_llama_cpp()`  [INFERRED]
  tests/golden/tokenizer/expected.txt → crates/rustico-tokenizer/tests/golden.rs
- `Contesto` --references--> `dn_delta()`  [INFERRED]
  docs/adr/ADR-003-deltanet-chunked.md → crates/rustico-cuda/kernels/blocks.cu
- `Modello completo` --references--> `dn_delta()`  [INFERRED]
  docs/bench/2026-12-10-mmq.md → crates/rustico-cuda/kernels/blocks.cu
- `2026-12-10 — Profilo del prefill: quanto pesa la ricorrenza DeltaNet` --references--> `dn_delta()`  [INFERRED]
  docs/bench/2026-12-10-prefill-profile.md → crates/rustico-cuda/kernels/blocks.cu
- `Cache blocchi K/V in VRAM (--kv-cache-blocks, kvc_plan / kvc_copy)` --semantically_similar_to--> `Engram su disco con cache di righe CLOCK`  [INFERRED] [semantically similar]
  docs/bench/2026-12-10-kv-ram.md → MILESTONES.md

## Import Cycles
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/stop.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/sampler.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-server/src/api.rs -> crates/rustico-server/src/lib.rs -> crates/rustico-server/src/api.rs`
- 2-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/device.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/device.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/threshold.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/kernels.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/kernels.rs`
- 2-file cycle: `crates/rustico-backend/src/lib.rs -> crates/rustico-backend/src/tensor.rs -> crates/rustico-backend/src/lib.rs`
- 3-file cycle: `crates/rustico-backend/src/backend.rs -> crates/rustico-backend/src/tensor.rs -> crates/rustico-backend/src/lib.rs -> crates/rustico-backend/src/backend.rs`
- 3-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 3-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`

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

## Communities (158 total, 27 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.06
Nodes (21): attend_names(), AttentionState, AttentionWeights, CudaBackend, DeltaNetState, DeltaNetWeights, EngramState, EngramWeights (+13 more)

### Community 1 - "State"
Cohesion: 0.11
Nodes (3): ModelRunner<'_, 'm, B>, Checkpoint, State

### Community 2 - "rustico-quant/src/lib.rs"
Cohesion: 0.06
Nodes (53): bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs() (+45 more)

### Community 3 - "basic_kernels.rs"
Cohesion: 0.07
Nodes (39): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+31 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (50): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), rustico bench (stile llama-bench), Throttling termico GPU laptop (900 MHz), 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB (+42 more)

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.19
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 6 - "router.rs"
Cohesion: 0.09
Nodes (13): AliasCfg, Candidate, error(), Health, splitmix(), Target, Local, Remote (+5 more)

### Community 7 - "Backend Trait"
Cohesion: 0.08
Nodes (3): Backend, EngramMark, MoeDims

### Community 8 - "GGML Types"
Cohesion: 0.05
Nodes (37): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+29 more)

### Community 9 - "CUDA Quantized Matmul"
Cohesion: 0.07
Nodes (44): Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), swiglu_f32(), Blas, dequant() (+36 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.22
Nodes (16): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), router() (+8 more)

### Community 11 - "blocks.cu"
Cohesion: 0.12
Nodes (21): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+13 more)

### Community 12 - "threads.rs"
Cohesion: 0.17
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 13 - "rustico-server/src/tests.rs"
Cohesion: 0.14
Nodes (19): a_router_in_front_of_the_local_model_keeps_serving_it(), api_key_is_required_except_for_health(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), completion_plain_stop_and_eog(), completion_stream(), dashboard_is_public_and_self_contained() (+11 more)

### Community 14 - "GGUF Values"
Cohesion: 0.05
Nodes (28): Value, Array, Bool, F32, F64, I16, I32, I64 (+20 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.11
Nodes (38): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, docs/bench/hw.md RAM bandwidth measurement, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), Qwen4-35B-A3B GGUF dump (target model) (+30 more)

### Community 16 - "Engine Scheduler & Run"
Cohesion: 0.06
Nodes (40): Active, CacheMetrics, Client, collect(), Event, Error, Logprobs, Started (+32 more)

### Community 17 - "EngramParams"
Cohesion: 0.14
Nodes (13): EngramParams, hash_rows(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramWeights, EngramWeights<'a>, forward_token() (+5 more)

### Community 18 - "CPU Backend"
Cohesion: 0.09
Nodes (12): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, EngramState, WeightError, Quant (+4 more)

### Community 19 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.23
Nodes (28): route(), sigmoid(), forward(), Act, act_dir(), bf16_roundtrip(), compare(), deltanet_matches_llama_cpp() (+20 more)

### Community 21 - "backend_ops.rs"
Cohesion: 0.05
Nodes (62): ALL, cache_dir(), Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden() (+54 more)

### Community 22 - "Sampler"
Cohesion: 0.11
Nodes (15): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+7 more)

### Community 23 - "GGUF File & Header"
Cohesion: 0.11
Nodes (3): GgufFile, GgufHeader, TensorInfo

### Community 24 - "plan.rs"
Cohesion: 0.12
Nodes (24): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), buffers(), dims(), GEMM_TILE (+16 more)

### Community 25 - "kernels/tests.rs"
Cohesion: 0.15
Nodes (31): available(), dot_fn(), available(), dot_fn(), dot_fn(), DotFn, implementation(), matvec_rows() (+23 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.13
Nodes (23): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, parse_split_path(), split_err(), split_path(), split_u64(), bad_alignment_rejected() (+15 more)

### Community 27 - "avx2.rs"
Cohesion: 0.13
Nodes (33): entry!, apply_signs(), detected(), dot_scaled(), iq1_m_512(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512() (+25 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.10
Nodes (7): ConfigError, Done, Scheduler<F>, top_logprobs(), Work, Decode, Prefill

### Community 29 - "dn_delta"
Cohesion: 0.12
Nodes (13): dn_conv(), dn_delta(), warp_sum(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione (+5 more)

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
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 34 - "kernels/experts.rs"
Cohesion: 0.10
Nodes (21): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+13 more)

### Community 35 - "disk.rs"
Cohesion: 0.08
Nodes (36): Prefix, block(), BlockFile, Counters, damaged_or_foreign_files_are_misses(), decode(), DiskCache, DiskStats (+28 more)

### Community 36 - "Reference DeltaNet"
Cohesion: 0.15
Nodes (17): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights, DeltaNetWeights<'a> (+9 more)

### Community 37 - "Fake"
Cohesion: 0.17
Nodes (3): Fake, FakeError, FakeState

### Community 38 - "CachePolicy"
Cohesion: 0.05
Nodes (23): TABLE, Admission, CachePolicy, Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order(), ChatTemplateError (+15 more)

### Community 39 - "respond"
Cohesion: 0.25
Nodes (7): Usage, Kind, Chat, Completion, respond(), timings(), unix_now()

### Community 40 - "GGUF Errors & Parsing"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 41 - "Golden Harness & Template"
Cohesion: 0.08
Nodes (18): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn) (+10 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.19
Nodes (33): cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), finished_requests_feed_the_ngram_cache(), goes_back_to_the_prompt_checkpoint(), logprobs_events_precede_their_tokens() (+25 more)

### Community 43 - "Device"
Cohesion: 0.03
Nodes (29): MoeWeights, SharedExpertWeights, Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add() (+21 more)

### Community 44 - "ModelConfig"
Cohesion: 0.15
Nodes (14): ConfigError, Invalid, Tensor, UnsupportedArch, EngramConfig, HyperConnConfig, IndexerConfig, LayerKind (+6 more)

### Community 45 - "instant"
Cohesion: 0.36
Nodes (5): best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport

### Community 47 - "GgufModel"
Cohesion: 0.11
Nodes (36): AttentionMark, DeviceReport, Heatmap, DeltaNetViews, EngramViews, HcMixViews, MoeViews, MtpViews (+28 more)

### Community 48 - "GraphError"
Cohesion: 0.17
Nodes (5): GraphError, Backend, Usage, View, Model<'m, B>

### Community 49 - "GGUF Writer"
Cohesion: 0.19
Nodes (13): DEFAULT_ALIGNMENT, MAGIC, GgufWriter, PendingTensor, put_str(), put_value(), cfg(), layer_kinds_fall_back_to_interval() (+5 more)

### Community 50 - "Architecture & ADRs"
Cohesion: 0.14
Nodes (15): RUSTICO_NVRTC runtime kernel compilation fallback, Backend trait (layer-friendly ops), rustico-backend crate, rustico-cpu crate, rustico-cuda crate, rustico-gguf crate (GGUF parser, mmap), rustico-model crate, ADR-001 Stack: Rust + cudarc + own .cu kernels, no ML framework (+7 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.14
Nodes (11): Bigram, Bpe, EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES (+3 more)

### Community 52 - "rustico-server/src/lib.rs"
Cohesion: 0.16
Nodes (9): cache_json(), cache_stats(), dashboard(), health(), models(), props(), slot_action(), SlotQuery (+1 more)

### Community 53 - "monitor.rs"
Cohesion: 0.11
Nodes (15): FinishReason, Cancelled, Context, Length, Stop, host_memory(), host_memory_is_read_from_proc_text(), HostMemory (+7 more)

### Community 54 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 55 - "HcDims"
Cohesion: 0.08
Nodes (33): HcDims, MtpDims, combine(), gated_mean(), HcMixWeights, HcMixWeights<'a>, init(), init_repeats_and_combine_scales() (+25 more)

### Community 56 - "HostBuffer"
Cohesion: 0.21
Nodes (4): HostBuffer, Pages, Huge, Small

### Community 57 - "Plan Results"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 58 - "q8_at"
Cohesion: 0.21
Nodes (20): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+12 more)

### Community 59 - "Cmd"
Cohesion: 0.14
Nodes (13): Cli, Cmd, Bench, BenchExperts, Hw, Inspect, NgramBuild, Perplexity (+5 more)

### Community 60 - "src/kernels.rs"
Cohesion: 0.14
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 61 - "Activation Dump Tool"
Cohesion: 0.16
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 62 - ".bad"
Cohesion: 0.27
Nodes (11): ApiError, auth(), chat_completions(), completions(), detokenize(), JsonBody, JsonBody<T>, routed() (+3 more)

### Community 63 - "common.cuh"
Cohesion: 0.18
Nodes (4): rms_norm_f32(), softmax_f32(), block_max(), block_sum()

### Community 64 - "paged.rs"
Cohesion: 0.06
Nodes (14): check(), page_size(), PagedRows, prop(), update(), main(), post(), VramPeak (+6 more)

### Community 65 - "ops.rs"
Cohesion: 0.12
Nodes (18): Rope, CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, get_rows() (+10 more)

### Community 66 - "gpu.rs"
Cohesion: 0.15
Nodes (9): Args, run(), Tokens, tokens_are_in_range_and_reproducible(), finish(), GpuArgs, load(), sample_layers() (+1 more)

### Community 68 - "Forward"
Cohesion: 0.12
Nodes (7): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>, chain_keys()

### Community 70 - "bench_experts.rs"
Cohesion: 0.23
Nodes (7): Args, et(), Layer, Raw, rng(), run(), tensor()

### Community 71 - "Unicode Flags"
Cohesion: 0.17
Nodes (6): Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE

### Community 72 - "GGML Rounding Reference"
Cohesion: 0.32
Nodes (9): bf16(), enabled(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid() (+1 more)

### Community 73 - "Expert Sim Deps"
Cohesion: 0.40
Nodes (14): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+6 more)

### Community 74 - "MemPool"
Cohesion: 0.08
Nodes (16): DeviceBuf, LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX (+8 more)

### Community 75 - "CUDA Backend Bench Doc"
Cohesion: 0.22
Nodes (10): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+2 more)

### Community 76 - "Progress Reference Blocks"
Cohesion: 0.22
Nodes (9): reference::deltanet Gated DeltaNet, reference::ggml_round activation rounding emulation, Golden logits harness vs llama.cpp, reference::hc hyper-connections (4 streams), reference::moe router top-8 + shared expert, reference::mtp MTP layer, rustico_engine::perplexity, reference::qsa Qwen Sparse Attention (+1 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.13
Nodes (15): 1. Requisiti, 2. Installazione, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo, 4. Primo avvio (+7 more)

### Community 78 - "Reference Run Bench"
Cohesion: 0.25
Nodes (8): rustico run on CPU Reference Graph, CPU Reference Graph (rustico_cpu::reference::model, f64 accumulation), set_threads (row-split matvec threading), llama.cpp Baseline Qwen4-35B-A3B, M4 exit criterion: >= 30 tok/s @ 64k on IQ3_XXS, Thermal Benchmark Protocol (Performance profile, 180 s cooldown, alternated configs), bench-llamacpp.sh script, temp()

### Community 79 - "QsaDims"
Cohesion: 0.11
Nodes (15): imrope_equals_neox_for_text_positions(), Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm_groups_per_head(), rms_norm_unit_rms(), Rope (+7 more)

### Community 80 - "Progress KV in RAM"
Cohesion: 0.28
Nodes (5): CudaOptions (kv_host, kv_cache_blocks, max_ctx), reference::engram (hash n-gram lookup, dilated conv), rustico_cpu::engram::EngramRows (CLOCK row cache on disk mmap), Device::alloc_mapped / MappedHost, rustico_moe::plan placement planner (--vram-budget)

### Community 81 - "Model"
Cohesion: 0.12
Nodes (8): ModelRunner, ModelRunner<'a, 'm, B>, Layer, Mixer, Recurrent, Sparse, Model, Mtp

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.17
Nodes (13): cudarc 0.19, CUDA Memory Pool & Transfers Benchmark, rustico-cuda Memory Pool (stream-ordered cuMemAllocAsync), OutOfBudget error, AVX-512 VNNI + VBMI lever, rustico bench-experts, calibrate_threads, CPU Expert Kernels (AVX2, Q8_K) Benchmark (+5 more)

### Community 83 - "Golden Logits Bench Doc"
Cohesion: 0.15
Nodes (12): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+4 more)

### Community 84 - "Memory Plan Bench Doc"
Cohesion: 0.20
Nodes (10): Memory Plan (inspect --vram-budget) Benchmark, Indexer Raw Keys (only incomplete block kept), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, Weight Arena for Resident Tensors, GSQ-RCO-IQ3_XXS quant, Decision D-013 (quant choice GSQ-RCO vs UD-Q4_K_M), Decode Budget with Real Measurements (+2 more)

### Community 85 - "Hybrid MoE Bench Doc"
Cohesion: 0.21
Nodes (13): Expert Cache (VRAM), AVX2 Q8_K Expert Kernels, Hybrid MoE First Full-Model Run, Persisted Expert Statistics Warm-up (--expert-stats), Hybrid MoE (VRAM expert cache + CPU missed experts), llama.cpp --n-cpu-moe (layer-static expert offload), Byte Hit Rate metric, Expert Access Distribution & VRAM Cache Hit Rate (+5 more)

### Community 86 - "Progress Hybrid MoE"
Cohesion: 0.25
Nodes (5): rustico_moe::CachePolicy (LFU with decay), CpuExperts AVX2 expert FFN kernels (Q8_K activations), tools/expert-trace + expert-sim (expert access distribution), Prefill expert streaming with double pinned staging, threads::ThreadPool (pinned workers)

### Community 88 - "expert-sim/src/main.rs"
Cohesion: 0.06
Nodes (22): config(), Args, files_of(), run(), tokenizer_tag(), advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows (+14 more)

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.11
Nodes (22): block_scan(), kvc_copy(), kvc_plan(), qsa_attend_combine(), qsa_scores(), qsa_select(), qsa_tile_blocks(), sel_key() (+14 more)

### Community 90 - "AppState"
Cohesion: 0.29
Nodes (5): AppState, router(), serve(), ServerConfig, ChatTemplate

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

### Community 97 - "golden.rs"
Cohesion: 0.38
Nodes (7): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer()

### Community 98 - "rustico-cli/src/main.rs"
Cohesion: 0.31
Nodes (4): hw(), main(), scan(), tokenize()

### Community 99 - "rustico"
Cohesion: 0.18
Nodes (10): AGENTS.md (agent instructions), APP.md (rustico specification), PROMPT.md (session start prompt), Docker, Endpoint, Flag principali di `rustico serve`, Quickstart, Router (+2 more)

### Community 100 - "golden_backend.rs"
Cohesion: 0.31
Nodes (8): argmax(), batched_backend_equals_reference(), model(), same_bits(), Logits, All, Last, None

### Community 103 - "CUDA Basic Kernels Doc"
Cohesion: 1.00
Nodes (3): CUDA Basic Kernels (rms_norm, softmax, swiglu, add_assign, rope, get_rows), CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual)

### Community 116 - "prefix.rs"
Cohesion: 0.10
Nodes (20): a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED, Entry, evicts_least_recently_used_leaf_within_the_budget() (+12 more)

### Community 117 - "api.rs"
Cohesion: 0.14
Nodes (15): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text (+7 more)

### Community 118 - "ngram.rs"
Cohesion: 0.10
Nodes (21): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+13 more)

### Community 119 - "RouterConfig"
Cohesion: 0.21
Nodes (7): ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings

### Community 120 - "quant.cu"
Cohesion: 0.27
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 121 - "rustico-cpu/src/hwbench.rs"
Cohesion: 0.36
Nodes (5): read_bandwidth(), read_bandwidth_range(), sum(), sum_avx2(), sum_scalar()

### Community 122 - "vulkan-spike/src/main.rs"
Cohesion: 0.36
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 123 - "rustico"
Cohesion: 0.07
Nodes (29): CUDA_ARCHS, args, context, dockerfile, resources, RUSTICO_API_KEY, command, image (+21 more)

### Community 124 - ".new"
Cohesion: 0.32
Nodes (4): checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 125 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 126 - "ADR-004 — Secondo backend: Vulkan prima, ROCm dopo"
Cohesion: 0.33
Nodes (6): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike

### Community 128 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.26
Nodes (10): split_qwen35(), bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), split_covers_input(), strs(), toy() (+2 more)

### Community 129 - "run.rs"
Cohesion: 0.31
Nodes (5): Args, generate(), PROMPT_BATCH, run(), Utf8Stream

### Community 130 - "pathbuf"
Cohesion: 0.12
Nodes (9): open(), archs(), compile(), find_nvcc(), inline_includes(), main(), MAX_ARRAY_DEPTH, MAX_DIMS (+1 more)

### Community 131 - "2026-12-10 — Scheduler e server: decode con più sequenze"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Scheduler e server: decode con più sequenze, `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl)

### Community 132 - "read_events"
Cohesion: 0.20
Nodes (9): Timings, Piece, Done, Error, Probs, Text, read_events(), start() (+1 more)

### Community 134 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.14
Nodes (10): ADR-005 — Stack Intel (piano futuro), Aggiornamento: hardware disponibile, Contesto, Decisione proposta, Fasce hardware, Opzioni di stack, Rischi, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k (+2 more)

### Community 136 - "2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci"
Cohesion: 0.33
Nodes (5): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`)

### Community 138 - "2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati)

### Community 140 - "7. Setup e tuning su hardware diverso"
Cohesion: 0.33
Nodes (6): 7.1 Metodo (vale ovunque), 7.2 Leve e cosa fanno, 7.3 Profili di partenza (stime, da verificare), 7.4 Calore e alimentazione (pesa quanto i flag), 7.5 Altre GPU in futuro, 7. Setup e tuning su hardware diverso

### Community 141 - "2026-12-10 — KV q4_0 e KV paginata"
Cohesion: 0.50
Nodes (3): 2026-12-10 — KV q4_0 e KV paginata, KV paginata (default; `--no-paged-kv` per il vecchio comportamento), KV q4_0 (`--cache-type-k/v q4_0`)

### Community 142 - "Mode"
Cohesion: 0.40
Nodes (5): Mode, Busy429, Fail503, Ok, Stream

### Community 143 - "LayerState"
Cohesion: 0.40
Nodes (3): LayerState, Recurrent, Sparse

### Community 144 - "QsaDims"
Cohesion: 0.13
Nodes (13): QsaDims, select_positions(), rms_norm(), rms_norm_groups(), attend(), attention_is_weighted_average(), block_scores(), dims() (+5 more)

### Community 145 - "rustico-cuda/src/backend.rs"
Cohesion: 0.06
Nodes (26): ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, dn_chunk_cfg(), DN_CHUNK_MIN, EXPERT_MMVQ_MAX (+18 more)

### Community 146 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.29
Nodes (6): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte)

### Community 147 - "LocalKind"
Cohesion: 0.50
Nodes (4): LocalKind, Chat, Completion, None

### Community 148 - ".partition_special"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 152 - "golden_logits.rs"
Cohesion: 0.22
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 153 - ".qwen4exp"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 155 - ".from_gguf"
Cohesion: 0.18
Nodes (8): Result, TokenizerError, Invalid, Missing, Unsupported, byte_to_char_table(), CATEGORY_RANGES, WHITESPACE

### Community 158 - "TokenType"
Cohesion: 0.22
Nodes (8): TokenType, Byte, Control, Normal, Undefined, Unknown, Unused, UserDefined

### Community 161 - "[0.1.0] — 2026-12-11"
Cohesion: 0.29
Nodes (6): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog, [Non rilasciato], Noto

## Knowledge Gaps
- **283 isolated node(s):** `Hw`, `Bench`, `BenchExperts`, `Tokenize`, `Run` (+278 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 907 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **27 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GgmlType` connect `GGML Types` to `CudaBackend`, `pathbuf`, `rustico-quant/src/lib.rs`, `CUDA Quantized Matmul`, `rustico-cuda/src/backend.rs`, `GGUF File & Header`, `plan.rs`, `kernels/tests.rs`, `avx2.rs`, `kernels/experts.rs`, `CachePolicy`, `Device`, `GgufModel`, `GGUF Writer`, `HcDims`, `GGML Rounding Reference`, `QsaDims`, `expert-sim/src/main.rs`, `quant_kernels.rs`?**
  _High betweenness centrality (0.108) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Hw`, `Bench`, `BenchExperts` to the rest of the system?**
  _283 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.05916305916305916 - nodes in this community are weakly interconnected._
- **Why does `CudaBackend` connect `CudaBackend` to `ops.rs`, `gpu.rs`, `kernels/experts.rs`, `basic_kernels.rs`, `Backend Trait`, `CUDA Quantized Matmul`, `MemPool`, `Device`, `rustico-cuda/src/backend.rs`, `backend_ops.rs`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._
- **Should `State` be split into smaller, more focused modules?**
  _Cohesion score 0.10752688172043011 - nodes in this community are weakly interconnected._
- **Why does `Backend` connect `Backend Trait` to `CudaBackend`, `run.rs`, `basic_kernels.rs`, `GgufModel`, `QsaDims`, `rustico-cuda/src/backend.rs`, `CPU Backend`, `Model`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._