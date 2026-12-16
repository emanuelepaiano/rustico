# Graph Report - rustico  (2026-12-16)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 5024 nodes · 11973 edges · 218 communities (181 shown, 37 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 505 edges (avg confidence: 0.82)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1cf85cac`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- VulkanBackend
- mount
- golden_gpu.rs
- Milestones & Bench Docs
- MMVQ & Quant Kernels
- router.rs
- Backend Trait
- GGML Types
- Stream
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
- blocks.cpp
- kernels/tests.rs
- GGUF Tests & Splits
- rustico-sycl/src/lib.rs
- Scheduler Core
- warp_sum
- Progress Decisions M4
- App Spec Overview
- Inspect & KV Offload CLI
- Model
- kernels/experts.rs
- disk.rs
- rustico-cuda/src/backend.rs
- preprocess.rs
- chat.rs
- CachePolicy
- GGUF Errors & Parsing
- Golden Harness & Template
- Scheduler Tests
- Device
- ModelConfig
- GraphError
- act_dump.cpp
- GgufModel
- QsaDims
- rustico-model/src/tests.rs
- Architecture & ADRs
- rustico-tokenizer/src/lib.rs
- scalar.rs
- AppState
- steps
- SyclBackend
- rustico-cuda/src/lib.rs
- Plan Results
- 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought
- Cmd
- reasoning.rs
- Activation Dump Tool
- tune.rs
- common.cuh
- sys
- CudaError
- State
- instant
- Forward
- Template Reference Tools
- bench_experts.rs
- Unicode Flags
- GGML Rounding Reference
- Expert Sim Deps
- .from_model
- CUDA Backend Bench Doc
- logs.rs
- Guida pratica a rustico
- Reference Run Bench
- rustico-vulkan/src/device.rs
- Progress KV in RAM
- inflight.rs
- CUDA Pool Bench Doc
- Golden Logits Bench Doc
- MemPool
- Decode Budget with Real Measurements
- Fake
- Prefill GPU Threshold
- rustico-quant/src/lib.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- pathbuf
- advice.rs
- rustico-vulkan/src/lib.rs
- Expert Trace Tool
- Sampler Reference Tool
- Progress Goals & Quant
- random_weights
- serve.rs
- DeviceBuf
- MILESTONES.md - Piano di sviluppo
- src/engram.rs
- path
- Activation Dump Scripts
- CUDA Basic Kernels Doc
- Check Script
- Graph Workspace
- Chat Template Ref Build
- Dequant Ref Build
- Expert Trace Build
- Sampler Ref Build
- Tokenizer Ref Build
- Correct Before Fast
- Kernel Policy
- No Decode Allocation
- VRAM Via Planner
- Web Dashboard
- prefix.rs
- api.rs
- ngram.rs
- RouterConfig
- quant.cu
- rsycl.cpp
- profile.rs
- rustico
- rustico-sycl/src/kernels.rs
- stop.rs
- ValueType
- measure
- tests/hw.rs
- GgufFile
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
- gpu.rs
- QMatrix
- Speculative decoding con drafter n-gram (M7, prima parte)
- encoder.rs
- VkDevice
- rustico-spec/src/lib.rs
- Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`
- vulkan-spike
- basic_kernels.rs
- .qwen4exp
- expert-sim/src/main.rs
- LocalKind
- Tokenizer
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
- ngram_build.rs
- Profile
- .from_gguf
- VkDevice
- Expert Access Distribution & VRAM Cache Hit Rate
- Pipeline
- 4. Primo avvio
- vision_resize_check.py
- Workspace
- resize.rs
- 2026-12-11-ctx-196k-q4km.md
- iq_buffer.rs
- HcDims
- .from_header
- PreprocessedImage
- 2b. Installare e provare su un'altra macchina
- Encoder visivo su GPU (M15 voce 3) — 2026-12-11
- plan.rs
- Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11
- golden_dequant.rs
- info.rs
- rustico-quant/src/tables.rs
- propose
- golden_backend.rs
- Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- HostBytes
- Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11
- rustico-sycl/src/backend.rs
- 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB
- rustico
- rustico
- .partition_special
- 2026-12-16 — Decode workspace: what the pool costs per token
- 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement
- TensorInfo
- super
- openai_client.py
- .from_model
- rustico tune coding quick
- Vision encoder on GPU (M15)
- Vulkan B60 Q8_0 matvec
- vulkan-spike

## God Nodes (most connected - your core abstractions)
1. `CudaBackend` - 112 edges
2. `DeviceBuf` - 103 edges
3. `WeightError` - 94 edges
4. `SyclBackend` - 70 edges
5. `VulkanBackend` - 70 edges
6. `PROGRESS.md - rustico status and session log` - 69 edges
7. `DeviceBuf` - 68 edges
8. `Stream` - 67 edges
9. `Backend` - 66 edges
10. `GgmlType` - 60 edges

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
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/preprocess.rs -> crates/rustico-vision/src/lib.rs`
- 2-file cycle: `crates/rustico-vision/src/config.rs -> crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/config.rs`
- 2-file cycle: `crates/rustico-vision/src/encoder.rs -> crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/encoder.rs`
- 2-file cycle: `crates/rustico-cpu/src/backend.rs -> crates/rustico-cpu/src/lib.rs -> crates/rustico-cpu/src/backend.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`
- 2-file cycle: `crates/rustico-server/src/api.rs -> crates/rustico-server/src/lib.rs -> crates/rustico-server/src/api.rs`
- 2-file cycle: `crates/rustico-cuda/src/kernels.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/kernels.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/threshold.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/device.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/device.rs`

## Hyperedges (group relationships)
- **APP.md section 3 vs real GGUF discoveries** — docs_model_qwen4_35b_a3b_app_md_section3, docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_mtp_nextn_layer, docs_model_qwen4_35b_a3b_attention_layer_layout, docs_model_qwen4_35b_a3b_deltanet, docs_model_qwen4_35b_a3b_hyper_connections, docs_model_qwen4_35b_a3b_indexer, docs_model_qwen4_35b_a3b_rope_sections [EXTRACTED 1.00]
- **Backend trait implementations (CPU reference, CUDA, block ops)** — app_backend_trait, progress_cpu_backend, progress_cuda_backend, docs_adr_adr_002_backend_trait_block_level_ops, app_rustico_cpu, app_rustico_cuda [EXTRACTED 1.00]
- **Golden logits prompt corpus (it, en, code, chat, numbers, multilingual, eos boundaries)** — tests_golden_logits_prompts_01_it_prosa_prompt, tests_golden_logits_prompts_02_en_prose_prompt, tests_golden_logits_prompts_03_rust_code_prompt, tests_golden_logits_prompts_05_numbers_prompt, tests_golden_logits_prompts_06_multilingual_prompt, tests_golden_logits_prompts_07_eos_boundaries_prompt, tests_golden_logits_readme_golden_logits_harness [EXTRACTED 1.00]
- **Intel stack: Vulkan and SYCL on Arc B60 evolution** — docs_adr_adr_005_intel_stack_vulkan_then_sycl_decision, docs_bench_2026_12_16_sycl_vulkan_opt_sycl_pp512_468_tg_39_7, docs_bench_2026_12_16_sycl_vulkan_opt_vulkan_pp512_267_tg_29_5, progress_d_043 [EXTRACTED 1.00]
- **KV a livelli per contesti oltre 64k** — docs_bench_2026_12_10_kv_ram_kv_offload, docs_bench_2026_12_10_kv_ram_alloc_mapped, docs_bench_2026_12_10_kv_ram_prefill_window, docs_bench_2026_12_10_kv_ram_kv_block_cache, docs_bench_2026_12_10_kv_ram_pool_reserve [EXTRACTED 1.00]
- **Hybrid MoE offload (VRAM cache + CPU experts)** — progress_hybrid_moe, progress_cache_policy, progress_cpu_experts, progress_thread_pool, progress_memory_planner, progress_d_002 [EXTRACTED 1.00]
- **Long-context KV in RAM pipeline** — progress_kv_offload, progress_mapped_host, progress_kv_block_cache, progress_memory_planner, progress_d_030 [EXTRACTED 1.00]
- **M2 CPU reference blocks composing the qwen4exp graph** — progress_reference_model, progress_deltanet_reference, progress_qsa_reference, progress_hc_reference, progress_engram_reference, progress_moe_reference, progress_mtp_reference [EXTRACTED 1.00]
- **Qwen4exp architecture blocks** — app_qwen4_35b_a3b, app_gated_deltanet, app_qwen_sparse_attention, app_indexer, app_engram, app_hyper_connections, app_mtp [EXTRACTED 1.00]
- **Speculative decoding negative result chain** — docs_bench_2026_12_11_speculative_ngram_verification_cost_149ms_vs_26ms, docs_bench_2026_12_11_speculative_ngram_mtp_break_even_98, progress_d_040, docs_bench_2026_12_11_speculative_ngram_cost_model_speccosts [EXTRACTED 1.00]
- **Correctness validation vs llama.cpp (logits, perplexity, quant KL)** — docs_bench_2026_12_09_golden_logits_golden_logits_harness, docs_bench_2026_12_09_perplexity_perplexity_eval, docs_bench_2026_12_09_golden_logits_kl_divergence, docs_bench_2026_12_09_quant_quality_doc [INFERRED 0.75]
- **GPU decode optimization backlog (mmvq, kernel fusion, CUDA graphs/sync)** — docs_bench_2026_12_09_cuda_quant_matvec_mmvq, docs_bench_2026_12_09_cuda_basic_kernels_kernel_fusion, docs_bench_2026_12_09_cuda_backend_decode_bottlenecks, docs_budget_decode_levers [INFERRED 0.75]
- **Intel B60 backends: Vulkan vs SYCL** — docs_bench_2026_12_11_vulkan_model_b60_vulkan_model, docs_bench_2026_12_16_sycl_model_b60_sycl_model, docs_sycl_setup_sycl_setup_guide, docs_adr_adr_004_second_backend_adr_004 [INFERRED 0.85]
- **Correctness validation against llama.cpp** — docs_bench_2026_12_09_golden_logits_golden_logits, docs_bench_2026_12_09_perplexity_perplexity, docs_bench_2026_12_09_quant_quality_quant_quality [INFERRED 0.85]
- **CUDA decode speedup chain (mmvq, grouped experts, no event tracking)** — docs_bench_2026_12_10_hybrid_moe_hybrid_moe, docs_bench_2026_12_10_mmvq_mmvq, docs_bench_2026_12_10_mmvq_grouped_experts, docs_bench_2026_12_10_decode_sync_decode_sync [INFERRED 0.85]
- **Dashboard v2 components** — docs_adr_adr_006_dashboard_assets_and_logs_embedded_assets, docs_adr_adr_006_dashboard_assets_and_logs_stderr_tee, docs_adr_adr_006_dashboard_assets_and_logs_request_registry, web_index_html_dashboard_shell [INFERRED 0.85]
- **Engram/PLE pipeline: split-2 hash table + layer-1 projections** — docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_tensors_ple_projection_tensors, docs_model_qwen4_35b_a3b_tensors_per_layer_token_embd, docs_model_qwen4_35b_a3b_gguf_split_files, docs_model_qwen4_35b_a3b_decision_d004 [INFERRED 0.85]
- **Hybrid expert placement: VRAM LFU cache + CPU AVX2 experts under budget** — docs_bench_2026_12_10_hybrid_moe_hybrid_moe, docs_bench_2026_12_09_memory_plan_expert_cache, docs_bench_expert_access_lfu_decay, docs_bench_2026_12_10_cpu_experts_avx2_expert_kernels, docs_bench_2026_12_09_memory_plan_memory_plan [INFERRED 0.85]
- **Hybrid MoE decode: GPU router, cached experts on GPU, cold experts on CPU** — app_expert_placement, app_expert_cache_lfu_decay, app_hybrid_decode_flow, docs_bench_2026_12_10_cpu_experts_compute_bound_cpu_kernels [INFERRED 0.85]
- **Ottimizzazioni decode che portano M4 a 64k in 6 GB** — docs_bench_2026_12_10_kv_64k_kv_cache_q8_0, docs_bench_2026_12_10_kv_64k_qsa_select, docs_bench_2026_12_10_kv_64k_flash_decoding, docs_bench_2026_12_10_mmvq_mmvq_kernel, docs_bench_2026_12_10_mmvq_grouped_experts, docs_bench_2026_12_10_mmvq_disable_event_tracking [INFERRED 0.85]
- **Per-layer block components of qwen4exp (mixer + hyper-connections + MoE FFN)** — docs_model_qwen4_35b_a3b_tensors_deltanet_tensors, docs_model_qwen4_35b_a3b_tensors_full_attention_tensors, docs_model_qwen4_35b_a3b_tensors_indexer_tensors, docs_model_qwen4_35b_a3b_tensors_hyper_connection_tensors, docs_model_qwen4_35b_a3b_tensors_router_tensor, docs_model_qwen4_35b_a3b_tensors_routed_expert_tensors, docs_model_qwen4_35b_a3b_tensors_shared_expert_tensors [INFERRED 0.85]
- **Tokenizer golden fixtures vs llama.cpp** — tests_golden_tokenizer_expected_expected_token_ids, tests_golden_tokenizer_attrs_token_attributes, tests_golden_tokenizer_expected_special_token_parsing [INFERRED 0.95]

## Communities (218 total, 37 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.07
Nodes (16): attend_names(), AttentionWeights, CudaBackend, DeltaNetState, DeltaNetWeights, EngramState, EngramWeights, GpuExpert (+8 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.05
Nodes (55): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, main(), ConfigError (+47 more)

### Community 2 - "mount"
Cohesion: 0.07
Nodes (78): connState(), ctxBox, go(), routes, mount(), chart(), hardware(), heat() (+70 more)

### Community 3 - "golden_gpu.rs"
Cohesion: 0.05
Nodes (76): items(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+68 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (3): Backend, DeviceReport, Heatmap

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.06
Nodes (49): archs(), compile(), find_nvcc(), inline_includes(), main(), block(), BlockFile, Counters (+41 more)

### Community 6 - "router.rs"
Cohesion: 0.05
Nodes (47): Active, CacheMetrics, Client, collect(), Event, Error, Logprobs, Started (+39 more)

### Community 7 - "Backend Trait"
Cohesion: 0.06
Nodes (60): ALL, Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB (+52 more)

### Community 8 - "GGML Types"
Cohesion: 0.04
Nodes (18): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), PINNED_NOW, PINNED_PEAK (+10 more)

### Community 9 - "Stream"
Cohesion: 0.05
Nodes (33): best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport, a_quiet_healthy_server_gets_no_advice(), Advice, advise() (+25 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.08
Nodes (12): AttentionMark, EngramMark, batched_ops_equal_reference(), CpuBackend, fits(), shape(), view(), WeightError (+4 more)

### Community 11 - "blocks.cu"
Cohesion: 0.10
Nodes (9): bytes_f32(), f32_bytes(), other(), Result, SyclAttnState, SyclBackend, SyclBuf, SyclDeltaState (+1 more)

### Community 12 - "threads.rs"
Cohesion: 0.10
Nodes (40): Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), swiglu_f32(), Blas, dequant() (+32 more)

### Community 13 - "rustico-server/src/tests.rs"
Cohesion: 0.06
Nodes (29): ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, AttentionState, dn_chunk_cfg(), DN_CHUNK_MIN (+21 more)

### Community 14 - "GGUF Values"
Cohesion: 0.06
Nodes (47): rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), CpuExperts AVX2 expert FFN kernels (Q8_K activations), CudaBackend, rustico-cuda build.rs (nvcc fatbin, NVRTC fallback), CudaOptions (kv_host, kv_cache_blocks, max_ctx), reference::deltanet Gated DeltaNet (+39 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.06
Nodes (23): VkBackendError, Host, Vk, coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo (+15 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.06
Nodes (19): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+11 more)

### Community 17 - "EngramParams"
Cohesion: 0.14
Nodes (6): Result, Other, VkBuf, VkDeltaState, VkEngramState, VulkanBackend

### Community 18 - "CPU Backend"
Cohesion: 0.08
Nodes (32): SyclBackendError, Cpu, Other, Sycl, Ctx, CTX, devices(), is_stub() (+24 more)

### Community 19 - "mmq.cu"
Cohesion: 0.10
Nodes (10): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>, Work, Decode (+2 more)

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.09
Nodes (21): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+13 more)

### Community 21 - "backend_ops.rs"
Cohesion: 0.09
Nodes (10): Candidate, error(), Health, Router, secs(), splitmix(), Target, Local (+2 more)

### Community 22 - "Sampler"
Cohesion: 0.11
Nodes (27): cases(), matvec_matches_the_reference_for_every_type(), read_f32(), tiled_products_match_the_reference_for_every_type(), upload_f32(), main(), main(), main() (+19 more)

### Community 23 - "GgufHeader"
Cohesion: 0.13
Nodes (22): ApiError, auth(), cache_json(), cache_stats(), chat_completions(), completions(), config(), detokenize() (+14 more)

### Community 24 - "blocks.cpp"
Cohesion: 0.06
Nodes (41): Expert VRAM cache with LFU decay policy, Expert placement: routed experts in RAM, hot in VRAM cache, O1 hybrid MoE offloading, Expert Cache (VRAM), Indexer Raw Keys (only incomplete block kept), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, Plan validated vs measured VRAM (weights 2470.2 vs 2470.1 MiB) (+33 more)

### Community 25 - "kernels/tests.rs"
Cohesion: 0.08
Nodes (15): Args, BATCH, run(), finish(), GpuArgs, load(), sample_layers(), Args (+7 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.10
Nodes (11): GraphError, Backend, Usage, View, LayerState, Recurrent, Sparse, Model<'m, B> (+3 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.08
Nodes (20): gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, shader_of() (+12 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.11
Nodes (37): bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs() (+29 more)

### Community 29 - "warp_sum"
Cohesion: 0.06
Nodes (37): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Contesto, Decisione proposta, Fasce hardware, Opzioni di stack (+29 more)

### Community 30 - "Progress Decisions M4"
Cohesion: 0.10
Nodes (28): apply_signs(), dot_scaled(), iq1_m_512(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512(), iq3_s_512(), iq3_xxs_512() (+20 more)

### Community 31 - "App Spec Overview"
Cohesion: 0.10
Nodes (21): Prefix, a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED, Entry (+13 more)

### Community 32 - "Inspect & KV Offload CLI"
Cohesion: 0.09
Nodes (41): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling) (+33 more)

### Community 33 - "Model"
Cohesion: 0.17
Nodes (37): a_request_with_images_starts_fresh_and_leaves_no_state_behind(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), finished_requests_feed_the_ngram_cache(), goes_back_to_the_prompt_checkpoint() (+29 more)

### Community 34 - "kernels/experts.rs"
Cohesion: 0.05
Nodes (37): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+29 more)

### Community 35 - "disk.rs"
Cohesion: 0.13
Nodes (30): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+22 more)

### Community 36 - "rustico-cuda/src/backend.rs"
Cohesion: 0.14
Nodes (31): available(), dot_fn(), available(), detected(), dot_fn(), dot_fn(), DotFn, implementation() (+23 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.15
Nodes (30): bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol(), delta_net_case() (+22 more)

### Community 38 - "chat.rs"
Cohesion: 0.06
Nodes (28): Value, Array, Bool, F32, F64, I16, I32, I64 (+20 more)

### Community 39 - "CachePolicy"
Cohesion: 0.08
Nodes (25): budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), OPEN, Part (+17 more)

### Community 40 - "GGUF Errors & Parsing"
Cohesion: 0.17
Nodes (33): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+25 more)

### Community 41 - "Golden Harness & Template"
Cohesion: 0.11
Nodes (15): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+7 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.10
Nodes (14): GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer, LogQuery (+6 more)

### Community 43 - "Device"
Cohesion: 0.09
Nodes (3): ModelRunner<'_, 'm, B>, Checkpoint, State

### Community 44 - "ModelConfig"
Cohesion: 0.18
Nodes (15): check(), Dims, LayerViews, load(), load_deltanet(), load_engram(), load_hc_mix(), load_moe() (+7 more)

### Community 45 - "GraphError"
Cohesion: 0.10
Nodes (15): imrope_equals_neox_for_text_positions(), Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm_groups_per_head(), rms_norm_unit_rms(), Rope (+7 more)

### Community 46 - "act_dump.cpp"
Cohesion: 0.12
Nodes (5): ConfigError, Done, Scheduler<F>, SchedulerConfig, SchedulerStats

### Community 47 - "GgufModel"
Cohesion: 0.09
Nodes (17): DeltaSnaps, DevMoe, EngramSnaps, GEMM_MIN_TOKENS, quant_type(), SNAP_POSITIONS, SyclAttention, SyclDeltaNet (+9 more)

### Community 48 - "QsaDims"
Cohesion: 0.32
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 49 - "rustico-model/src/tests.rs"
Cohesion: 0.08
Nodes (21): PCIe H2D 6.3 GB/s (~25% of Gen4 x16), IOMMU DMA-FQ, Decisions log D-001..D-044, Session log (most recent on top), mmvq quantized matvec port from ggml (11 types, grouped experts), Quantized KV cache f32/f16/q8_0, 2026-12-11 M10 Docker build and fixes, 2026-12-16 M13 first SYCL code verified on B60, 2026-12-16 M13 speculative decoding on SYCL with snapshot rollback (+13 more)

### Community 50 - "Architecture & ADRs"
Cohesion: 0.12
Nodes (21): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+13 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.12
Nodes (14): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, kerr(), u32a(), VIT_MAX_TOKENS, VitDType, BF16 (+6 more)

### Community 52 - "scalar.rs"
Cohesion: 0.08
Nodes (29): Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, Web dashboard and playground, Docker multi-stage CUDA image, Decode flow: GPU cached experts + CPU cold experts in parallel, Prefill expert streaming with double buffering, Router to upstream engines (llama.cpp, vLLM, Ollama), Cargo workspace crate layout, Tiled GEMM plus moe_sort per-expert GEMM (+21 more)

### Community 53 - "AppState"
Cohesion: 0.12
Nodes (18): EngramParams, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState, EngramWeights, forward_token(), gates(), gather() (+10 more)

### Community 54 - "steps"
Cohesion: 0.16
Nodes (12): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), Guard, list(), Live, MAX_TEXT (+4 more)

### Community 55 - "SyclBackend"
Cohesion: 0.10
Nodes (16): ChatTemplateError, Parse, Raised, Render, Error, float_repr_like_python(), generation_tags_become_noops(), NAME (+8 more)

### Community 56 - "rustico-cuda/src/lib.rs"
Cohesion: 0.10
Nodes (18): cache_type(), clip(), collapse(), collapse_and_ranges(), config(), fmt_dims(), GIB, md_cell() (+10 more)

### Community 57 - "Plan Results"
Cohesion: 0.13
Nodes (16): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+8 more)

### Community 58 - "2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought"
Cohesion: 0.17
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 59 - "Cmd"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 60 - "reasoning.rs"
Cohesion: 0.08
Nodes (27): VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet linear attention (30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks), llama.cpp / ggml (reference implementation), MTP multi-token prediction layer (+19 more)

### Community 61 - "Activation Dump Tool"
Cohesion: 0.08
Nodes (27): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant (+19 more)

### Community 62 - "tune.rs"
Cohesion: 0.15
Nodes (20): MtpDims, QsaDims, route(), HcMixWeights, Matrix, Layer, Mixer, Recurrent (+12 more)

### Community 63 - "common.cuh"
Cohesion: 0.12
Nodes (12): HostOptions, COPY_THREADS, CudaOptions, ExpertCache, ExpertPlacement, Hybrid, Vram, HostExperts (+4 more)

### Community 64 - "sys"
Cohesion: 0.14
Nodes (19): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), buffers(), dims(), GEMM_TILE (+11 more)

### Community 65 - "CudaError"
Cohesion: 0.10
Nodes (19): GenParams, Timings, Usage, collect(), Kind, Chat, Completion, Piece (+11 more)

### Community 66 - "State"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 67 - "instant"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 68 - "Forward"
Cohesion: 0.11
Nodes (14): DeltaNetViews, EngramViews, HcMixViews, MoeDims, MoeViews, MtpViews, QsaViews, Rope (+6 more)

### Community 69 - "Template Reference Tools"
Cohesion: 0.21
Nodes (25): rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate(), rsycl_eg_mul() (+17 more)

### Community 70 - "bench_experts.rs"
Cohesion: 0.09
Nodes (22): RUSTICO_NVRTC runtime kernel compilation fallback, Backend trait (no CUDA types outside rustico-cuda), rustico-backend crate, rustico-cpu crate, rustico-cuda crate, rustico-gguf crate (GGUF parser, mmap), rustico-model crate, ADR-001 Stack: Rust + cudarc + own kernels (+14 more)

### Community 71 - "Unicode Flags"
Cohesion: 0.11
Nodes (27): Engram n-gram embedding table (20B params), Tiered KV: VRAM / pinned RAM / disk, Long context objective 64k in VRAM, Paged and quantized KV cache (f16/q8_0/q4_0), Prefix/KV cache tiers L0 VRAM, L1 RAM, L2 disk, K/V rows in mapped pinned RAM (--kv-offload), Model split files: --split / RUSTICO_SPLIT / symlinks, Finding: Engram is llama.cpp ple, Q8_0 20.27 GiB in split 2 (+19 more)

### Community 72 - "GGML Rounding Reference"
Cohesion: 0.12
Nodes (11): argmax(), batched_backend_equals_reference(), model(), same_bits(), GgufFile, GgufModel, KEY_SPLIT_COUNT, KEY_SPLIT_NO (+3 more)

### Community 73 - "Expert Sim Deps"
Cohesion: 0.25
Nodes (25): Act, act_dir(), bf16_roundtrip(), compare(), deltanet_matches_llama_cpp(), engram_matches_llama_cpp(), f32_vec(), greedy_generation_matches_llama_cpp() (+17 more)

### Community 74 - ".from_model"
Cohesion: 0.15
Nodes (3): Fake, FakeError, FakeState

### Community 75 - "CUDA Backend Bench Doc"
Cohesion: 0.14
Nodes (18): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+10 more)

### Community 76 - "logs.rs"
Cohesion: 0.14
Nodes (14): hash_rows(), select_positions(), WEIGHT_SUM_MIN, rms_norm(), rms_norm_groups(), attend(), attention_is_weighted_average(), block_scores() (+6 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 78 - "Reference Run Bench"
Cohesion: 0.10
Nodes (19): Cli, Cmd, Bench, BenchExperts, Describe, Hw, Inspect, NgramBuild (+11 more)

### Community 79 - "rustico-vulkan/src/device.rs"
Cohesion: 0.18
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 80 - "Progress KV in RAM"
Cohesion: 0.13
Nodes (17): CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, get_rows(), grid_rows() (+9 more)

### Community 81 - "inflight.rs"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.08
Nodes (18): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn) (+10 more)

### Community 83 - "Golden Logits Bench Doc"
Cohesion: 0.11
Nodes (12): Args, et(), Layer, Raw, rng(), run(), tensor(), HostBytes (+4 more)

### Community 84 - "MemPool"
Cohesion: 0.15
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 85 - "Decode Budget with Real Measurements"
Cohesion: 0.11
Nodes (22): block_scan(), kvc_copy(), kvc_plan(), qsa_attend_combine(), qsa_scores(), qsa_select(), qsa_tile_blocks(), sel_key() (+14 more)

### Community 86 - "Fake"
Cohesion: 0.17
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 87 - "Prefill GPU Threshold"
Cohesion: 0.16
Nodes (6): Admission, CachePolicy, Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 88 - "rustico-quant/src/lib.rs"
Cohesion: 0.17
Nodes (3): Buffer, VkDevice, Pipeline

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.10
Nodes (20): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`) (+12 more)

### Community 90 - "pathbuf"
Cohesion: 0.15
Nodes (8): DecayLfu, expert_bytes(), Lru, main(), Policy, run(), Static, Trace

### Community 91 - "advice.rs"
Cohesion: 0.19
Nodes (17): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetState, DeltaNetWeights (+9 more)

### Community 92 - "rustico-vulkan/src/lib.rs"
Cohesion: 0.12
Nodes (6): rms_norm_f32(), softmax_f32(), block_max(), block_sum(), vit_attention(), vit_layernorm()

### Community 93 - "Expert Trace Tool"
Cohesion: 0.13
Nodes (7): DEFAULT_ALIGNMENT, GgufHeader, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, TensorInfo

### Community 94 - "Sampler Reference Tool"
Cohesion: 0.12
Nodes (18): AGENTS.md (agent instructions), APP.md (rustico specification), rustico serve server with dashboard, PROMPT.md (session start prompt), Development, Docker, Endpoints, Docker (+10 more)

### Community 95 - "Progress Goals & Quant"
Cohesion: 0.10
Nodes (18): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench, Test and validation: golden vs llama.cpp, greedy speculative identical, Working rules: one checklist item at a time, correct before fast, measure (+10 more)

### Community 96 - "random_weights"
Cohesion: 0.14
Nodes (9): HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range(), sum(), sum_avx2() (+1 more)

### Community 97 - "serve.rs"
Cohesion: 0.20
Nodes (9): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+1 more)

### Community 98 - "DeviceBuf"
Cohesion: 0.25
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 99 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.32
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 100 - "src/engram.rs"
Cohesion: 0.19
Nodes (18): parse_split_path(), split_path(), bad_alignment_rejected(), custom_alignment(), every_truncation_is_an_error_not_a_panic(), inconsistent_splits_rejected(), mmap_tensor_data(), open_by_first_split_and_explicit_files() (+10 more)

### Community 101 - "path"
Cohesion: 0.13
Nodes (14): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, Prompt, Text, Texts (+6 more)

### Community 102 - "Activation Dump Scripts"
Cohesion: 0.11
Nodes (17): gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S (+9 more)

### Community 104 - "Check Script"
Cohesion: 0.35
Nodes (7): ConfigError, Invalid, Missing, Tensor, UnsupportedArch, Meta, Result

### Community 105 - "Graph Workspace"
Cohesion: 0.14
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 106 - "Chat Template Ref Build"
Cohesion: 0.20
Nodes (11): GgufWriter, PendingTensor, put_str(), put_value(), cfg(), layer_kinds_fall_back_to_interval(), no_engram_is_fine(), parses_toy_config() (+3 more)

### Community 107 - "Dequant Ref Build"
Cohesion: 0.23
Nodes (11): advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb(), raw_snapshot() (+3 more)

### Community 108 - "Expert Trace Build"
Cohesion: 0.11
Nodes (10): split_qwen35(), split_covers_input(), Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE (+2 more)

### Community 109 - "Sampler Ref Build"
Cohesion: 0.22
Nodes (11): cache_dir(), mem_available(), apply_profile(), Args, disk_tag(), engram_stats_file(), ENGRAM_STATS_ROWS, engram_tag() (+3 more)

### Community 110 - "Tokenizer Ref Build"
Cohesion: 0.12
Nodes (14): EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer, Qwen35 (+6 more)

### Community 111 - "Correct Before Fast"
Cohesion: 0.15
Nodes (7): Layer, LOGIT_ROWS, Mixer, Recurrent, Sparse, Mtp, MTP_BATCH

### Community 112 - "Kernel Policy"
Cohesion: 0.14
Nodes (12): AliasCfg, ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings (+4 more)

### Community 113 - "No Decode Allocation"
Cohesion: 0.13
Nodes (15): Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), 256k context 31.2 tok/s with KV in RAM, 256k decode 31.2 tok/s in <= 5.8 GB VRAM, Device::alloc_mapped (CU_MEMHOSTALLOC_DEVICEMAP), Cache blocchi K/V in VRAM (--kv-cache-blocks, kvc_plan / kvc_copy), VRAM block cache for decode with KV in RAM (--kv-cache-blocks), --kv-offload auto|vram|ram (K/V in RAM mappata zero-copy), kvc_plan/kvc_copy kernels (CLOCK ring, no host sync) (+7 more)

### Community 114 - "VRAM Via Planner"
Cohesion: 0.13
Nodes (18): MILESTONES.md - Piano di sviluppo, Trait Backend (CpuBackend / CudaBackend), M0 Setup, ricognizione e baseline, M10 Docker, packaging e release, M11 Preparazione multi-backend, M1 GGUF loader, quantizzazioni, tokenizer, M3 Backend CUDA di base, M6 Cache in RAM e su disco (+10 more)

### Community 115 - "Web Dashboard"
Cohesion: 0.20
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 116 - "prefix.rs"
Cohesion: 0.26
Nodes (12): rsycl_ctx, gpus(), rsycl_alloc(), rsycl_ctx_free(), rsycl_ctx_new(), rsycl_device_count(), rsycl_device_name(), rsycl_download() (+4 more)

### Community 117 - "api.rs"
Cohesion: 0.12
Nodes (13): dn_conv(), dn_delta(), warp_sum(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione (+5 more)

### Community 118 - "ngram.rs"
Cohesion: 0.19
Nodes (10): EngramConfig, HyperConnConfig, IndexerConfig, LayerKind, Recurrent, SparseAttention, ModelConfig, MoeConfig (+2 more)

### Community 119 - "RouterConfig"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 120 - "quant.cu"
Cohesion: 0.36
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 121 - "rsycl.cpp"
Cohesion: 0.17
Nodes (5): open(), Args, files_of(), run(), tokenizer_tag()

### Community 122 - "profile.rs"
Cohesion: 0.25
Nodes (10): HcDims, combine(), gated_mean(), HcMixWeights<'a>, init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean() (+2 more)

### Community 123 - "rustico"
Cohesion: 0.22
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 124 - "rustico-sycl/src/kernels.rs"
Cohesion: 0.30
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 125 - "stop.rs"
Cohesion: 0.38
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 126 - "ValueType"
Cohesion: 0.26
Nodes (12): argmax(), check(), LAYERS, layers(), model(), run(), SERIAL, snapshot_restore_matches_a_rerun() (+4 more)

### Community 128 - "tests/hw.rs"
Cohesion: 0.18
Nodes (6): AppState, router(), serve(), ServerConfig, global(), ChatTemplate

### Community 129 - "GgufFile"
Cohesion: 0.16
Nodes (13): Hardware tiers: iGPU, discrete Arc, data center, cudarc 0.19, CUDA Memory Pool & Transfers Benchmark, rustico-cuda Memory Pool (stream-ordered cuMemAllocAsync), OutOfBudget error, Asymmetric DIMMs (Intel flex memory): some zones 29 GB/s, Asymmetric DIMM (Intel Flex Memory) single-channel RAM, PCIe 6.3 GB/s Bottleneck (~25% of Gen4 x16) (+5 more)

### Community 130 - "scripts/build.sh"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.21
Nodes (5): QTensor<'m>, ViewError, Missing, Shape, views_check_sizes_and_split_matrices()

### Community 133 - "Fake"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 134 - "ADR-004 — Secondo backend: Vulkan prima, ROCm dopo"
Cohesion: 0.22
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 135 - "Entry<P, C>"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 136 - "2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci"
Cohesion: 0.21
Nodes (8): parse_size(), PlanError, BudgetTooSmall, ExpertCacheTooLarge, Invalid, sizes_parse(), crossing_of_the_two_costs(), prefill_gpu_threshold()

### Community 137 - "Media"
Cohesion: 0.18
Nodes (12): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, AVX2 kernels bit-identical to scalar, AVX-512 VNNI + VBMI lever, rustico bench-experts command, calibrate_threads, CPU expert kernels are compute-bound (~50% RAM bandwidth), Hugepages and software prefetch: no measurable effect (+4 more)

### Community 138 - "2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale"
Cohesion: 0.23
Nodes (6): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.15
Nodes (9): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+1 more)

### Community 140 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.26
Nodes (11): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Open issue: prefill 3.1x slower than llama.cpp at 64k, Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style), Throttling termico GPU laptop (900 MHz) (+3 more)

### Community 141 - "2026-12-10 — KV q4_0 e KV paginata"
Cohesion: 0.33
Nodes (8): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible()

### Community 142 - "2026-12-11-cpu-experts-q4km.md"
Cohesion: 0.24
Nodes (6): argmax(), check(), forward_multi_matches_single(), forward_multi_matches_single_cpu(), max_diff(), multi_case()

### Community 144 - "gpu.rs"
Cohesion: 0.36
Nodes (8): bf16(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid(), q8_k()

### Community 145 - "QMatrix"
Cohesion: 0.31
Nodes (8): bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), strs(), toy(), unsupported_pre_tokenizer(), words()

### Community 146 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.38
Nodes (8): argmax(), check(), LAYERS, model(), run(), sparse_selection_on_vulkan_matches_cpu(), truncated(), truncated_model_on_vulkan_matches_cpu()

### Community 147 - "encoder.rs"
Cohesion: 0.18
Nodes (9): 1. Install oneAPI (Ubuntu / Pop!_OS 24.04), 2. Build and test, 3. Try the model (after the spike), 4. Notes from the first run on the B60 (2026-12-16), 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04), 2. Compilare e provare, 3. Provare il modello (dopo lo spike), Backend SYCL: installazione e prova (M13) (+1 more)

### Community 148 - "VkDevice"
Cohesion: 0.20
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 149 - "rustico-spec/src/lib.rs"
Cohesion: 0.20
Nodes (9): IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS (+1 more)

### Community 150 - "Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`"
Cohesion: 0.22
Nodes (10): CudaBackend truncated 4-layer model bench, Basic CUDA kernels (M3) bench, CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual), CUDA quantized matvec/matmul bench, Grouped expert kernels (mmvq_grouped, swiglu_q8_1), mmvq q8_1 + dp4a matvec bench, Multi-sequence batch, priorities, queue limit (+2 more)

### Community 151 - "vulkan-spike"
Cohesion: 0.22
Nodes (10): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+2 more)

### Community 152 - "basic_kernels.rs"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Verdetto, Scratch allocations in decode, Verdict

### Community 153 - ".qwen4exp"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, Correttezza, Lettura, Velocità, Reading, Speed

### Community 154 - "expert-sim/src/main.rs"
Cohesion: 0.22
Nodes (8): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Unreleased: chat template/reasoning, vision, profiles, tune

### Community 155 - "LocalKind"
Cohesion: 0.22
Nodes (9): Unreleased: Vulkan backend (M12), ADR-004 Second backend: Vulkan first, ROCm later, ROCm/HIP option, Vulkan spike (wgpu WGSL Q8_0 matvec), Vulkan B60 matvec per type, Qwen4-35B-A3B on Vulkan backend (B60), Whole model on SYCL (B60) first measurement, B60 first-run notes (Resizable BAR, PPA, GCC) (+1 more)

### Community 156 - "Tokenizer"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 158 - "TokenType"
Cohesion: 0.22
Nodes (8): TokenType, Byte, Control, Normal, Undefined, Unknown, Unused, UserDefined

### Community 159 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.44
Nodes (7): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer()

### Community 161 - "[0.1.0] — 2026-12-11"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 162 - "quant_kernels.rs"
Cohesion: 0.43
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 164 - "2026-12-11-tune-coding-quick.md"
Cohesion: 0.36
Nodes (3): Bigram, Bpe, Symbol

### Community 165 - "rustico-server/src/vision.rs"
Cohesion: 0.36
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 166 - "Checkpoint"
Cohesion: 0.25
Nodes (6): ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences, Decisions, ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste, Conseguenze, Decisioni

### Community 167 - "respond"
Cohesion: 0.29
Nodes (5): ModelRunner, Logits, All, Last, None

### Community 168 - "ngram_build.rs"
Cohesion: 0.38
Nodes (4): checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 169 - "Profile"
Cohesion: 0.29
Nodes (7): ADR-003 Chunked Gated DeltaNet for prefill, dn_delta_chunked_16_64 kernel, Backend trait audit, qsa_flash sparse attention prefill on tensor cores, q4_0 KV and paged KV, Long-context needle and 64k stress bench, MMQ integer-product prefill

### Community 170 - ".from_gguf"
Cohesion: 0.29
Nodes (7): 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB, Come funziona, Correttezza, Micro-benchmark (`backend_ops::bench_sparse_attention_decode`), Piano di memoria (budget 6 GiB, `rustico inspect --kv-offload ram`), Problemi aperti, Risultati

### Community 171 - "VkDevice"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 172 - "Expert Access Distribution & VRAM Cache Hit Rate"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 173 - "Pipeline"
Cohesion: 0.33
Nodes (6): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte)

### Community 174 - "4. Primo avvio"
Cohesion: 0.33
Nodes (6): Golden logits CPU reference vs llama.cpp, Perplexity wikitext-2 vs llama.cpp, Quant quality vs UD-Q8_K_XL, CPU reference graph run, 04-chat golden prompt, Golden logits harness

### Community 175 - "vision_resize_check.py"
Cohesion: 0.33
Nodes (5): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`)

### Community 176 - "Workspace"
Cohesion: 0.40
Nodes (4): Decode ctx 4096: 18.8 -> 34.2 tok/s, golden_full (modello intero GPU vs logit llama.cpp), Harness golden (top-1 / KL vs llama.cpp, D-017), M2 Implementazione di riferimento su CPU

### Community 177 - "resize.rs"
Cohesion: 0.33
Nodes (5): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11

### Community 178 - "2026-12-11-ctx-196k-q4km.md"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 179 - "iq_buffer.rs"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 180 - "HcDims"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati)

### Community 181 - ".from_header"
Cohesion: 0.70
Nodes (4): fail(), ok(), build.sh script, warn()

### Community 183 - "2b. Installare e provare su un'altra macchina"
Cohesion: 0.50
Nodes (4): LocalKind, Chat, Completion, None

### Community 184 - "Encoder visivo su GPU (M15 voce 3) — 2026-12-11"
Cohesion: 0.50
Nodes (3): 2026-12-10 — KV q4_0 e KV paginata, KV paginata (default; `--no-paged-kv` per il vecchio comportamento), KV q4_0 (`--cache-type-k/v q4_0`)

### Community 185 - "plan.rs"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Scheduler e server: decode con più sequenze, `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl)

### Community 186 - "Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11"
Cohesion: 0.50
Nodes (3): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Tempi

### Community 187 - "golden_dequant.rs"
Cohesion: 0.50
Nodes (3): Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11

### Community 188 - "info.rs"
Cohesion: 0.50
Nodes (3): Correttezza, Ottimizzazione: letture a 32 bit (stessa sessione), Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

## Knowledge Gaps
- **402 isolated node(s):** `Entry<P, C>`, `Slot<S, C>`, `Deepstack`, `Shape`, `Size` (+397 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1223 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **37 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Backend` connect `Milestones & Bench Docs` to `CudaBackend`, `DeviceBuf`, `preprocess.rs`, `respond`, `router_tests.rs`, `blocks.cu`, `rustico-server/src/tests.rs`, `Sampler Ref Build`, `Correct Before Fast`, `GgufModel`, `EngramParams`, `Speculative decoding con drafter n-gram (M7, prima parte)`, `kernels/tests.rs`, `rustico-sycl/src/lib.rs`, `ValueType`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Entry<P, C>`, `Slot<S, C>`, `Deepstack` to the rest of the system?**
  _402 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.0661729574773053 - nodes in this community are weakly interconnected._
- **Why does `CudaBackend` connect `CudaBackend` to `DeviceBuf`, `Milestones & Bench Docs`, `preprocess.rs`, `GGML Types`, `2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale`, `threads.rs`, `rustico-server/src/tests.rs`, `2026-12-11-cpu-experts-q4km.md`, `scheduler.rs`, `rustico-tokenizer/src/lib.rs`, `Fake`, `kernels/tests.rs`, `Plan Results`, `common.cuh`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.05030525030525031 - nodes in this community are weakly interconnected._
- **Why does `WeightError` connect `router_tests.rs` to `Forward`, `rustico-sycl/src/lib.rs`, `logs.rs`, `GraphError`, `GgufModel`, `Model Spec Doc`, `CPU Backend`, `AppState`, `profile.rs`, `advice.rs`, `Scheduler Core`, `tune.rs`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._