# Graph Report - rustico  (2026-12-11)

## Corpus Check
- 267 files · ~401,804 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 82 file(s) not represented in the graph (top: .comp 51, .bin 17, .glsl 6)
- WARNING: 82 of 362 files seen (23%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 4088 nodes · 9745 edges · 198 communities (165 shown, 33 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 410 edges (avg confidence: 0.83)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `f8be9102`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- VulkanBackend
- golden_dequant.rs
- golden_full.rs
- Milestones & Bench Docs
- MMVQ & Quant Kernels
- router.rs
- Backend Trait
- GGML Types
- quant.rs
- router_tests.rs
- blocks.cu
- threads.rs
- rustico-server/src/tests.rs
- GGUF Values
- Model Spec Doc
- scheduler.rs
- EngramParams
- CPU Backend
- mmq.cu
- CPU Golden Block Tests
- backend_ops.rs
- Sampler
- GgufHeader
- plan.rs
- kernels/tests.rs
- GGUF Tests & Splits
- rustico-sycl/src/lib.rs
- Scheduler Core
- ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA)
- Progress Decisions M4
- App Spec Overview
- Inspect & KV Offload CLI
- Perplexity
- kernels/experts.rs
- disk.rs
- Reference DeltaNet
- preprocess.rs
- CachePolicy
- tune.rs
- GGUF Errors & Parsing
- Golden Harness & Template
- Scheduler Tests
- Device
- ModelConfig
- GraphError
- expert_trace.cpp
- GgufModel
- reference/model.rs
- rustico-model/src/tests.rs
- Architecture & ADRs
- rustico-tokenizer/src/lib.rs
- scalar.rs
- monitor.rs
- steps
- .layer_step
- rustico-cuda/src/vision.rs
- Plan Results
- chat.rs
- Cmd
- reasoning.rs
- Activation Dump Tool
- .bad
- common.cuh
- advice.rs
- CudaError
- State
- HostBuffer
- Forward
- Template Reference Tools
- bench_experts.rs
- Unicode Flags
- GGML Rounding Reference
- Expert Sim Deps
- reference/mod.rs
- CUDA Backend Bench Doc
- Progress Reference Blocks
- Guida pratica a rustico
- Reference Run Bench
- rustico-vulkan/src/device.rs
- Progress KV in RAM
- Model
- CUDA Pool Bench Doc
- Golden Logits Bench Doc
- rustico-cuda/src/lib.rs
- Decode Budget with Real Measurements
- Progress Hybrid MoE
- Prefill GPU Threshold
- rustico-quant/src/lib.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- rustico-vulkan/src/backend.rs
- Dequant C Reference
- Progress Backend & Arena
- Expert Trace Tool
- Sampler Reference Tool
- Progress Goals & Quant
- hw.rs
- serve.rs
- gpu.rs
- rustico
- pathbuf
- svg.py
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
- rsycl.cpp
- ValueType
- rustico
- golden_gpu.rs
- stop.rs
- golden.rs
- CachePolicy
- Workspace
- VisionConfig
- scripts/build.sh
- 2026-12-10 — Scheduler e server: decode con più sequenze
- rustico-server/src/lib.rs
- Fake
- ADR-004 — Secondo backend: Vulkan prima, ROCm dopo
- Entry<P, C>
- 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci
- Media
- 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- rustico-tokenizer/src/tests.rs
- 2026-12-10 — KV q4_0 e KV paginata
- 2026-12-11-cpu-experts-q4km.md
- run.rs
- bench.rs
- rustico-cuda/src/backend.rs
- Speculative decoding con drafter n-gram (M7, prima parte)
- encoder.rs
- Buffer
- Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`
- vulkan-spike
- .run_batch
- .qwen4exp
- expert-sim/src/main.rs
- LocalKind
- Tokenizer
- instant
- TokenType
- ADR-005 — Stack Intel (piano futuro)
- VisionConfig
- [0.1.0] — 2026-12-11
- quant_kernels.rs
- paged.rs
- 2026-12-11-tune-coding-quick.md
- rustico-server/src/vision.rs
- Checkpoint
- respond
- chatopts.rs
- Matrix<'a>
- golden_logits.rs
- HcDims
- Expert Access Distribution & VRAM Cache Hit Rate
- QTensor<'m>
- 4. Primo avvio
- PinnedBuf<T>
- Result
- 2026-12-11-ctx-196k-q4km.md
- rustico-vulkan/src/tables.rs
- golden_vk.rs
- .from_header
- PreprocessedImage
- 2b. Installare e provare su un'altra macchina
- Encoder visivo su GPU (M15 voce 3) — 2026-12-11
- HostBytes
- Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11
- Bpe
- FinishReason
- .partition_special
- golden_sampler.rs
- Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11
- Backend SYCL: installazione e prova (M13)
- 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati
- Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11
- rustico-sycl

## God Nodes (most connected - your core abstractions)
1. `GgmlType` - 129 edges
2. `CudaBackend` - 112 edges
3. `DeviceBuf` - 103 edges
4. `WeightError` - 92 edges
5. `VulkanBackend` - 70 edges
6. `PROGRESS.md - rustico status and session log` - 68 edges
7. `Stream` - 67 edges
8. `QsaDims` - 62 edges
9. `Backend` - 57 edges
10. `Result` - 56 edges

## Surprising Connections (you probably didn't know these)
- `Contesto` --references--> `dn_delta()`  [INFERRED]
  docs/adr/ADR-003-deltanet-chunked.md → crates/rustico-cuda/kernels/blocks.cu
- `Modello completo` --references--> `dn_delta()`  [INFERRED]
  docs/bench/2026-12-10-mmq.md → crates/rustico-cuda/kernels/blocks.cu
- `Golden tokenizer expected ids (plain vs parse_special, llama.cpp)` --shares_data_with--> `matches_llama_cpp()`  [INFERRED]
  tests/golden/tokenizer/expected.txt → crates/rustico-tokenizer/tests/golden.rs
- `2026-12-10 — Profilo del prefill: quanto pesa la ricorrenza DeltaNet` --references--> `dn_delta()`  [INFERRED]
  docs/bench/2026-12-10-prefill-profile.md → crates/rustico-cuda/kernels/blocks.cu
- `Cache blocchi K/V in VRAM (--kv-cache-blocks, kvc_plan / kvc_copy)` --semantically_similar_to--> `Engram su disco con cache di righe CLOCK`  [INFERRED] [semantically similar]
  docs/bench/2026-12-10-kv-ram.md → MILESTONES.md

## Import Cycles
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/memory.rs -> crates/rustico-vulkan/src/lib.rs`
- 2-file cycle: `crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/pipeline.rs -> crates/rustico-vulkan/src/lib.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`
- 2-file cycle: `crates/rustico-server/src/api.rs -> crates/rustico-server/src/lib.rs -> crates/rustico-server/src/api.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/stop.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/sampler.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`
- 2-file cycle: `crates/rustico-vision/src/encoder.rs -> crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/encoder.rs`
- 2-file cycle: `crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/preprocess.rs -> crates/rustico-vision/src/lib.rs`
- 2-file cycle: `crates/rustico-vision/src/config.rs -> crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/config.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`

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

## Communities (198 total, 33 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.06
Nodes (18): attend_names(), AttentionState, CudaBackend, DeltaNetState, EngramState, EngramWeights, GpuExpert, grid2() (+10 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.14
Nodes (8): Result, VkAttnState, Other, VkBuf, VkDeltaState, VkEngramState, VkVector, VulkanBackend

### Community 2 - "golden_dequant.rs"
Cohesion: 0.24
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 3 - "golden_full.rs"
Cohesion: 0.12
Nodes (12): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats, argmax(), check() (+4 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (50): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), rustico bench (stile llama-bench), Throttling termico GPU laptop (900 MHz), 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB (+42 more)

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.18
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 6 - "router.rs"
Cohesion: 0.08
Nodes (10): Candidate, error(), Health, Router, secs(), splitmix(), Target, Local (+2 more)

### Community 7 - "Backend Trait"
Cohesion: 0.07
Nodes (3): Backend, EngramMark, QsaDims

### Community 8 - "GGML Types"
Cohesion: 0.04
Nodes (38): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+30 more)

### Community 9 - "quant.rs"
Cohesion: 0.08
Nodes (49): Rope, Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), get_rows(), grid_rows() (+41 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.17
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 11 - "blocks.cu"
Cohesion: 0.12
Nodes (20): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+12 more)

### Community 12 - "threads.rs"
Cohesion: 0.16
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 13 - "rustico-server/src/tests.rs"
Cohesion: 0.13
Nodes (27): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+19 more)

### Community 14 - "GGUF Values"
Cohesion: 0.07
Nodes (23): DEFAULT_ALIGNMENT, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, Value, Array, Bool (+15 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.11
Nodes (38): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, docs/bench/hw.md RAM bandwidth measurement, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), Qwen4-35B-A3B GGUF dump (target model) (+30 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.06
Nodes (36): Active, CacheMetrics, Client, collect(), Event, Error, Logprobs, Started (+28 more)

### Community 17 - "EngramParams"
Cohesion: 0.14
Nodes (14): EngramParams, hash_rows(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramWeights, EngramWeights<'a>, forward_token() (+6 more)

### Community 18 - "CPU Backend"
Cohesion: 0.08
Nodes (13): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, EngramState, WeightError, Quant (+5 more)

### Community 19 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.21
Nodes (29): argmax(), batched_backend_equals_reference(), model(), same_bits(), Act, act_dir(), bf16_roundtrip(), compare() (+21 more)

### Community 21 - "backend_ops.rs"
Cohesion: 0.14
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 22 - "Sampler"
Cohesion: 0.12
Nodes (12): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+4 more)

### Community 24 - "plan.rs"
Cohesion: 0.11
Nodes (26): TensorInfo, ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), buffers(), dims() (+18 more)

### Community 25 - "kernels/tests.rs"
Cohesion: 0.17
Nodes (28): available(), dot_fn(), dot_fn(), dot_fn(), DotFn, implementation(), matvec_rows(), supported() (+20 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.13
Nodes (23): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, parse_split_path(), split_err(), split_path(), split_u64(), bad_alignment_rejected() (+15 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.10
Nodes (27): chk(), DeviceBuf, devices(), is_stub(), RawCtx, Result, rsycl_alloc(), rsycl_ctx_free() (+19 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.11
Nodes (4): ConfigError, Done, Scheduler<F>, top_logprobs()

### Community 29 - "ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA)"
Cohesion: 0.33
Nodes (5): ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione

### Community 30 - "Progress Decisions M4"
Cohesion: 0.11
Nodes (22): rustico_tokenizer::chat::ChatTemplate (minijinja), rustico-cuda build.rs (nvcc fatbin, NVRTC fallback), GgufModel split loader, GGUF v2/v3 parser on mmap + rustico inspect, M0 Setup e baseline, M1 GGUF + tokenizer, M2 CPU reference, M3 CUDA base (+14 more)

### Community 31 - "App Spec Overview"
Cohesion: 0.09
Nodes (25): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), Engram n-gram embedding (20B params, disk + RAM cache), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet (linear attention, 30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), GSQ-RCO-IQ3_XXS reference quant, Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual, low-rank 256) (+17 more)

### Community 32 - "Inspect & KV Offload CLI"
Cohesion: 0.11
Nodes (18): cache_type(), clip(), collapse(), collapse_and_ranges(), config(), fmt_dims(), GIB, md_cell() (+10 more)

### Community 33 - "Perplexity"
Cohesion: 0.10
Nodes (21): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+13 more)

### Community 34 - "kernels/experts.rs"
Cohesion: 0.13
Nodes (17): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+9 more)

### Community 35 - "disk.rs"
Cohesion: 0.06
Nodes (45): archs(), compile(), find_nvcc(), inline_includes(), main(), block(), BlockFile, Counters (+37 more)

### Community 36 - "Reference DeltaNet"
Cohesion: 0.16
Nodes (16): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights<'a>, dims() (+8 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.19
Nodes (17): bicubic(), cfg(), clip8(), decode(), flat_image_stays_flat_and_normalizes(), png_roundtrip_decodes(), PRECISION_BITS, PreprocessError (+9 more)

### Community 38 - "CachePolicy"
Cohesion: 0.14
Nodes (9): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, raise_exception_is_reported(), Raised (+1 more)

### Community 39 - "tune.rs"
Cohesion: 0.06
Nodes (60): ALL, Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB (+52 more)

### Community 40 - "GGUF Errors & Parsing"
Cohesion: 0.19
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 41 - "Golden Harness & Template"
Cohesion: 0.08
Nodes (18): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn) (+10 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.09
Nodes (41): Scheduler, a_request_with_images_starts_fresh_and_leaves_no_state_behind(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), Fake (+33 more)

### Community 43 - "Device"
Cohesion: 0.04
Nodes (23): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), pinned_bytes(), PINNED_NOW (+15 more)

### Community 44 - "ModelConfig"
Cohesion: 0.18
Nodes (10): EngramConfig, HyperConnConfig, IndexerConfig, LayerKind, Recurrent, SparseAttention, ModelConfig, MoeConfig (+2 more)

### Community 45 - "GraphError"
Cohesion: 0.16
Nodes (5): GraphError, Backend, Usage, View, Model<'m, B>

### Community 46 - "expert_trace.cpp"
Cohesion: 0.14
Nodes (3): cb_eval(), ids(), main()

### Community 47 - "GgufModel"
Cohesion: 0.13
Nodes (33): AttentionMark, DeviceReport, Heatmap, DeltaNetViews, EngramViews, HcMixViews, MoeViews, MtpViews (+25 more)

### Community 48 - "reference/model.rs"
Cohesion: 0.12
Nodes (24): MoeDims, MtpDims, route(), DeltaNetWeights, HcMixWeights, Matrix, swiglu_ffn(), Layer (+16 more)

### Community 49 - "rustico-model/src/tests.rs"
Cohesion: 0.28
Nodes (11): ConfigError, Invalid, Tensor, UnsupportedArch, cfg(), layer_kinds_fall_back_to_interval(), no_engram_is_fine(), parses_toy_config() (+3 more)

### Community 50 - "Architecture & ADRs"
Cohesion: 0.14
Nodes (15): RUSTICO_NVRTC runtime kernel compilation fallback, Backend trait (layer-friendly ops), rustico-backend crate, rustico-cpu crate, rustico-cuda crate, rustico-gguf crate (GGUF parser, mmap), rustico-model crate, ADR-001 Stack: Rust + cudarc + own .cu kernels, no ML framework (+7 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.12
Nodes (14): EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer, Qwen35 (+6 more)

### Community 52 - "scalar.rs"
Cohesion: 0.08
Nodes (63): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+55 more)

### Community 53 - "monitor.rs"
Cohesion: 0.13
Nodes (14): RequestRecord, AppState, advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory() (+6 more)

### Community 54 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 55 - ".layer_step"
Cohesion: 0.18
Nodes (13): combine(), gated_mean(), init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean(), norm_streams(), sigmoid() (+5 more)

### Community 56 - "rustico-cuda/src/vision.rs"
Cohesion: 0.13
Nodes (11): kerr(), u32a(), VIT_MAX_TOKENS, VitDType, BF16, F16, F32, VitGpu (+3 more)

### Community 57 - "Plan Results"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 58 - "chat.rs"
Cohesion: 0.26
Nodes (8): float_repr_like_python(), generation_tags_become_noops(), NAME, py_float_repr(), RAISED_PREFIX, strip_generation_tags(), tojson(), write_py_json()

### Community 59 - "Cmd"
Cohesion: 0.09
Nodes (18): Cli, Cmd, Bench, BenchExperts, Describe, Hw, Inspect, NgramBuild (+10 more)

### Community 60 - "reasoning.rs"
Cohesion: 0.08
Nodes (26): collect(), budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), OPEN (+18 more)

### Community 61 - "Activation Dump Tool"
Cohesion: 0.15
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 62 - ".bad"
Cohesion: 0.32
Nodes (11): ApiError, auth(), chat_completions(), completions(), detokenize(), JsonBody, routed(), routed_chat() (+3 more)

### Community 63 - "common.cuh"
Cohesion: 0.09
Nodes (12): rms_norm_f32(), softmax_f32(), dn_conv(), dn_delta(), qsa_attend_impl(), block_max(), block_sum(), warp_sum() (+4 more)

### Community 64 - "advice.rs"
Cohesion: 0.06
Nodes (28): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+20 more)

### Community 65 - "CudaError"
Cohesion: 0.09
Nodes (17): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+9 more)

### Community 67 - "HostBuffer"
Cohesion: 0.15
Nodes (9): HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range(), sum(), sum_avx2() (+1 more)

### Community 68 - "Forward"
Cohesion: 0.12
Nodes (6): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>

### Community 70 - "bench_experts.rs"
Cohesion: 0.23
Nodes (7): Args, et(), Layer, Raw, rng(), run(), tensor()

### Community 71 - "Unicode Flags"
Cohesion: 0.11
Nodes (10): split_qwen35(), split_covers_input(), Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE (+2 more)

### Community 72 - "GGML Rounding Reference"
Cohesion: 0.36
Nodes (8): bf16(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid(), q8_k()

### Community 73 - "Expert Sim Deps"
Cohesion: 0.37
Nodes (16): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+8 more)

### Community 74 - "reference/mod.rs"
Cohesion: 0.10
Nodes (32): select_positions(), imrope_equals_neox_for_text_positions(), PARALLEL_MIN, rms_norm(), rms_norm_groups(), rms_norm_groups_per_head(), rms_norm_unit_rms(), Rope (+24 more)

### Community 75 - "CUDA Backend Bench Doc"
Cohesion: 0.22
Nodes (10): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+2 more)

### Community 76 - "Progress Reference Blocks"
Cohesion: 0.22
Nodes (9): reference::deltanet Gated DeltaNet, reference::ggml_round activation rounding emulation, Golden logits harness vs llama.cpp, reference::hc hyper-connections (4 streams), reference::moe router top-8 + shared expert, reference::mtp MTP layer, rustico_engine::perplexity, reference::qsa Qwen Sparse Attention (+1 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.11
Nodes (19): 1. Requisiti, 2. Installazione, 3. Il modello, 4b. Profili d'uso (`--profile`), 5. Router verso altri motori, 6. Docker, 7.1 Metodo (vale ovunque), 7.2 Leve e cosa fanno (+11 more)

### Community 78 - "Reference Run Bench"
Cohesion: 0.25
Nodes (8): rustico run on CPU Reference Graph, CPU Reference Graph (rustico_cpu::reference::model, f64 accumulation), set_threads (row-split matvec threading), llama.cpp Baseline Qwen4-35B-A3B, M4 exit criterion: >= 30 tok/s @ 64k on IQ3_XXS, Thermal Benchmark Protocol (Performance profile, 180 s cooldown, alternated configs), bench-llamacpp.sh script, temp()

### Community 79 - "rustico-vulkan/src/device.rs"
Cohesion: 0.06
Nodes (23): VkBackendError, Host, Vk, coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo (+15 more)

### Community 80 - "Progress KV in RAM"
Cohesion: 0.28
Nodes (5): CudaOptions (kv_host, kv_cache_blocks, max_ctx), reference::engram (hash n-gram lookup, dilated conv), rustico_cpu::engram::EngramRows (CLOCK row cache on disk mmap), Device::alloc_mapped / MappedHost, rustico_moe::plan placement planner (--vram-budget)

### Community 81 - "Model"
Cohesion: 0.13
Nodes (8): finish(), ModelRunner<'a, 'm, B>, Layer, Mixer, Recurrent, Sparse, Model, Mtp

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.17
Nodes (13): cudarc 0.19, CUDA Memory Pool & Transfers Benchmark, rustico-cuda Memory Pool (stream-ordered cuMemAllocAsync), OutOfBudget error, AVX-512 VNNI + VBMI lever, rustico bench-experts, calibrate_threads, CPU Expert Kernels (AVX2, Q8_K) Benchmark (+5 more)

### Community 83 - "Golden Logits Bench Doc"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 84 - "rustico-cuda/src/lib.rs"
Cohesion: 0.06
Nodes (20): DeviceBuf, LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX (+12 more)

### Community 85 - "Decode Budget with Real Measurements"
Cohesion: 0.25
Nodes (8): Memory Plan (inspect --vram-budget) Benchmark, Indexer Raw Keys (only incomplete block kept), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, Weight Arena for Resident Tensors, Decode Budget with Real Measurements, Decode Speed Levers (expert cache, sparse attention, CPU kernels, hugepages), O9 Target (>= 40 tok/s decode @ 64k)

### Community 86 - "Progress Hybrid MoE"
Cohesion: 0.25
Nodes (5): rustico_moe::CachePolicy (LFU with decay), CpuExperts AVX2 expert FFN kernels (Q8_K activations), tools/expert-trace + expert-sim (expert access distribution), Prefill expert streaming with double pinned staging, threads::ThreadPool (pinned workers)

### Community 88 - "rustico-quant/src/lib.rs"
Cohesion: 0.08
Nodes (46): bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs() (+38 more)

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.11
Nodes (22): block_scan(), kvc_copy(), kvc_plan(), qsa_attend_combine(), qsa_scores(), qsa_select(), qsa_tile_blocks(), sel_key() (+14 more)

### Community 90 - "rustico-vulkan/src/backend.rs"
Cohesion: 0.12
Nodes (18): GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, shader_of(), STAGE_BYTES (+10 more)

### Community 91 - "Dequant C Reference"
Cohesion: 0.22
Nodes (3): rsycl_ctx, main(), next_byte()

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

### Community 96 - "hw.rs"
Cohesion: 0.15
Nodes (22): main(), main(), main(), main(), pick(), random_q8_0(), random_weights(), Rng (+14 more)

### Community 97 - "serve.rs"
Cohesion: 0.29
Nodes (9): apply_profile(), Args, disk_tag(), engram_stats_file(), ENGRAM_STATS_ROWS, engram_tag(), model_files(), run() (+1 more)

### Community 98 - "gpu.rs"
Cohesion: 0.11
Nodes (6): Args, BATCH, run(), GpuArgs, load(), sample_layers()

### Community 99 - "rustico"
Cohesion: 0.18
Nodes (10): AGENTS.md (agent instructions), APP.md (rustico specification), PROMPT.md (session start prompt), Docker, Endpoint, Flag principali di `rustico serve`, Quickstart, Router (+2 more)

### Community 100 - "pathbuf"
Cohesion: 0.17
Nodes (5): open(), Args, files_of(), run(), tokenizer_tag()

### Community 101 - "svg.py"
Cohesion: 0.19
Nodes (10): figs(), figs(), figs(), figs(), figs(), arrow(), box(), cap() (+2 more)

### Community 103 - "CUDA Basic Kernels Doc"
Cohesion: 1.00
Nodes (3): CUDA Basic Kernels (rms_norm, softmax, swiglu, add_assign, rope, get_rows), CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual)

### Community 116 - "prefix.rs"
Cohesion: 0.10
Nodes (22): Prefix, a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED (+14 more)

### Community 117 - "api.rs"
Cohesion: 0.14
Nodes (14): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, Prompt, Text, Texts (+6 more)

### Community 118 - "ngram.rs"
Cohesion: 0.09
Nodes (21): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+13 more)

### Community 119 - "RouterConfig"
Cohesion: 0.14
Nodes (12): AliasCfg, ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings (+4 more)

### Community 120 - "quant.cu"
Cohesion: 0.30
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 121 - "rsycl.cpp"
Cohesion: 0.17
Nodes (14): rsycl_ctx, gpus(), half_to_float(), rsycl_alloc(), rsycl_ctx_free(), rsycl_ctx_new(), q, rsycl_device_count() (+6 more)

### Community 122 - "ValueType"
Cohesion: 0.11
Nodes (14): ValueType, Array, Bool, F32, F64, I16, I32, I64 (+6 more)

### Community 123 - "rustico"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 124 - "golden_gpu.rs"
Cohesion: 0.28
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 125 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 126 - "golden.rs"
Cohesion: 0.44
Nodes (7): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer()

### Community 127 - "CachePolicy"
Cohesion: 0.12
Nodes (7): Admission, CachePolicy, CacheStats, Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 128 - "Workspace"
Cohesion: 0.17
Nodes (6): ModelRunner, LayerState, Recurrent, Sparse, MtpWs, Workspace

### Community 129 - "VisionConfig"
Cohesion: 0.12
Nodes (8): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, GgufFile, Preprocessor

### Community 130 - "scripts/build.sh"
Cohesion: 0.70
Nodes (4): fail(), ok(), build.sh script, warn()

### Community 131 - "2026-12-10 — Scheduler e server: decode con più sequenze"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Scheduler e server: decode con più sequenze, `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl)

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.12
Nodes (11): cache_json(), cache_stats(), dashboard(), health(), JsonBody<T>, models(), props(), router() (+3 more)

### Community 134 - "ADR-004 — Secondo backend: Vulkan prima, ROCm dopo"
Cohesion: 0.15
Nodes (9): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`) (+1 more)

### Community 136 - "2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci"
Cohesion: 0.33
Nodes (5): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`)

### Community 137 - "Media"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 138 - "2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati)

### Community 140 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.31
Nodes (8): bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), strs(), toy(), unsupported_pre_tokenizer(), words()

### Community 141 - "2026-12-10 — KV q4_0 e KV paginata"
Cohesion: 0.50
Nodes (3): 2026-12-10 — KV q4_0 e KV paginata, KV paginata (default; `--no-paged-kv` per il vecchio comportamento), KV q4_0 (`--cache-type-k/v q4_0`)

### Community 143 - "run.rs"
Cohesion: 0.17
Nodes (6): Args, generate(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, run(), Utf8Stream

### Community 144 - "bench.rs"
Cohesion: 0.29
Nodes (8): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible()

### Community 145 - "rustico-cuda/src/backend.rs"
Cohesion: 0.05
Nodes (34): ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, AttentionWeights, DeltaNetWeights, dn_chunk_cfg() (+26 more)

### Community 146 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.29
Nodes (6): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte)

### Community 147 - "encoder.rs"
Cohesion: 0.33
Nodes (11): attention(), dot(), gelu(), InputPrep, interpolated_positions(), layer_norm(), linear(), par_chunks() (+3 more)

### Community 148 - "Buffer"
Cohesion: 0.17
Nodes (3): Buffer, VkDevice, Pipeline

### Community 152 - ".run_batch"
Cohesion: 0.22
Nodes (4): SpecCosts, Work, Decode, Prefill

### Community 153 - ".qwen4exp"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 154 - "expert-sim/src/main.rs"
Cohesion: 0.09
Nodes (17): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+9 more)

### Community 155 - "LocalKind"
Cohesion: 0.50
Nodes (4): LocalKind, Chat, Completion, None

### Community 157 - "instant"
Cohesion: 0.36
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 158 - "TokenType"
Cohesion: 0.22
Nodes (8): TokenType, Byte, Control, Normal, Undefined, Unknown, Unused, UserDefined

### Community 159 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.25
Nodes (8): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Contesto, Decisione proposta, Fasce hardware, Opzioni di stack, Rischi

### Community 160 - "VisionConfig"
Cohesion: 0.20
Nodes (10): VisionConfig, Block, EncoderError, Missing, Shape, Size, Type, load() (+2 more)

### Community 161 - "[0.1.0] — 2026-12-11"
Cohesion: 0.29
Nodes (6): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog, [Non rilasciato], Noto

### Community 162 - "quant_kernels.rs"
Cohesion: 0.33
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 163 - "paged.rs"
Cohesion: 0.20
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 165 - "rustico-server/src/vision.rs"
Cohesion: 0.22
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 166 - "Checkpoint"
Cohesion: 0.21
Nodes (5): Checkpoint, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 167 - "respond"
Cohesion: 0.10
Nodes (19): GenParams, Timings, Usage, Kind, Chat, Completion, Piece, Done (+11 more)

### Community 169 - "Matrix<'a>"
Cohesion: 0.23
Nodes (5): Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial(), threads(), Missing

### Community 170 - "golden_logits.rs"
Cohesion: 0.22
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 172 - "Expert Access Distribution & VRAM Cache Hit Rate"
Cohesion: 0.21
Nodes (13): Expert Cache (VRAM), AVX2 Q8_K Expert Kernels, Hybrid MoE First Full-Model Run, Persisted Expert Statistics Warm-up (--expert-stats), Hybrid MoE (VRAM expert cache + CPU missed experts), llama.cpp --n-cpu-moe (layer-static expert offload), Byte Hit Rate metric, Expert Access Distribution & VRAM Cache Hit Rate (+5 more)

### Community 173 - "QTensor<'m>"
Cohesion: 0.24
Nodes (3): QTensor<'m>, Missing, views_check_sizes_and_split_matrices()

### Community 174 - "4. Primo avvio"
Cohesion: 0.29
Nodes (7): 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo, 4.5 Immagini (vision, sperimentale), 4.6 Template di chat e reasoning, 4. Primo avvio

### Community 176 - "Result"
Cohesion: 0.33
Nodes (7): hw(), best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport, Result

### Community 179 - "rustico-vulkan/src/tables.rs"
Cohesion: 0.17
Nodes (9): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+1 more)

### Community 180 - "golden_vk.rs"
Cohesion: 0.44
Nodes (8): argmax(), check(), LAYERS, model(), run(), sparse_selection_on_vulkan_matches_cpu(), truncated(), truncated_model_on_vulkan_matches_cpu()

### Community 181 - ".from_header"
Cohesion: 0.39
Nodes (6): ConfigError, Deepstack, Key, NotMmproj, Projector, reads_the_qwen4_mmproj()

### Community 182 - "PreprocessedImage"
Cohesion: 0.43
Nodes (4): main(), PreprocessedImage, pixel(), synthetic()

### Community 183 - "2b. Installare e provare su un'altra macchina"
Cohesion: 0.40
Nodes (5): 2b. Installare e provare su un'altra macchina, Copiare solo il binario, Prova con il modello (smoke test), Script del repository, Sequenza per una macchina nuova

### Community 184 - "Encoder visivo su GPU (M15 voce 3) — 2026-12-11"
Cohesion: 0.50
Nodes (3): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Tempi

### Community 185 - "HostBytes"
Cohesion: 0.29
Nodes (6): HostBytes, Copied, HostBytes<'m>, Mapped, HostOptions, lock_range()

### Community 186 - "Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11"
Cohesion: 0.50
Nodes (3): Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11

### Community 187 - "Bpe"
Cohesion: 0.36
Nodes (3): Bigram, Bpe, Symbol

### Community 189 - "FinishReason"
Cohesion: 0.33
Nodes (6): FinishReason, Cancelled, Context, Length, Stop, reason()

### Community 190 - ".partition_special"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 191 - "golden_sampler.rs"
Cohesion: 1.00
Nodes (3): logits(), p1(), sampler_matches_llama_cpp()

### Community 192 - "Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11"
Cohesion: 0.33
Nodes (5): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11

### Community 194 - "Backend SYCL: installazione e prova (M13)"
Cohesion: 0.50
Nodes (3): 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04), 2. Compilare e provare, Backend SYCL: installazione e prova (M13)

### Community 195 - "2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, Micro-benchmark (`bench_quant_products`, RTX 3060 Laptop), Modello completo

### Community 196 - "Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11"
Cohesion: 0.50
Nodes (3): Correttezza, Ottimizzazione: letture a 32 bit (stessa sessione), Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

## Knowledge Gaps
- **314 isolated node(s):** `rustico-sycl`, `q`, `Entry<P, C>`, `Slot<S, C>`, `Busy429` (+309 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1069 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **33 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GgmlType` connect `GGML Types` to `CudaBackend`, `golden_dequant.rs`, `quant.rs`, `GGUF Values`, `rustico-cuda/src/backend.rs`, `encoder.rs`, `plan.rs`, `kernels/tests.rs`, `expert-sim/src/main.rs`, `VisionConfig`, `kernels/experts.rs`, `quant_kernels.rs`, `Matrix<'a>`, `Device`, `QTensor<'m>`, `GgufModel`, `reference/model.rs`, `scalar.rs`, `GGML Rounding Reference`, `reference/mod.rs`, `rustico-cuda/src/lib.rs`, `rustico-quant/src/lib.rs`, `rustico-vulkan/src/backend.rs`?**
  _High betweenness centrality (0.120) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `rustico-sycl`, `q`, `Entry<P, C>` to the rest of the system?**
  _314 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.05653912050256996 - nodes in this community are weakly interconnected._
- **Why does `Backend` connect `Backend Trait` to `CudaBackend`, `serve.rs`, `Workspace`, `VulkanBackend`, `run.rs`, `reference/model.rs`, `GgufModel`, `CPU Backend`, `rustico-cuda/src/backend.rs`, `golden_vk.rs`, `backend_ops.rs`, `rustico-vulkan/src/backend.rs`, `golden_gpu.rs`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.14027149321266968 - nodes in this community are weakly interconnected._
- **Why does `CudaBackend` connect `CudaBackend` to `gpu.rs`, `kernels/experts.rs`, `paged.rs`, `golden_full.rs`, `Backend Trait`, `quant.rs`, `Device`, `Model`, `rustico-cuda/src/backend.rs`, `rustico-cuda/src/lib.rs`, `backend_ops.rs`, `golden_gpu.rs`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._