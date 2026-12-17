# Graph Report - rustico  (2026-12-17)

## Corpus Check
- 365 files · ~511,773 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 86 file(s) not represented in the graph (top: .comp 52, .bin 17, (none) 6)

## Summary
- 5536 nodes · 13116 edges · 249 communities (202 shown, 47 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 611 edges (avg confidence: 0.83)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `61f84e64`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- VulkanBackend
- mount
- scheduler/tests.rs
- Milestones & Bench Docs
- MMVQ & Quant Kernels
- disk.rs
- PROGRESS.md - stato di avanzamento rustico
- tune.rs
- quant.rs
- router_tests.rs
- blocks.cu
- threads.rs
- rustico-sycl/src/lib.rs
- GGUF Values
- Model Spec Doc
- scheduler.rs
- src/hw.rs
- CPU Backend
- mmq.cu
- CPU Golden Block Tests
- docs/GUIDA.md
- Sampler
- avx2.rs
- rustico-cuda/src/lib.rs
- GgmlType
- GGUF Tests & Splits
- rustico-sycl/src/lib.rs
- Scheduler Core
- warp_sum
- rustico-tokenizer/src/tests.rs
- scalar.rs
- Forward
- rustico-quant/src/lib.rs
- kernels/experts.rs
- disk.rs
- rustico-cuda/src/backend.rs
- preprocess.rs
- dp4a
- MILESTONES.md - piano di sviluppo rustico
- src/experts.rs
- rustico-sycl/src/backend.rs
- Scheduler Tests
- Device
- ModelConfig
- GraphError
- GgufModel
- backend_ops.rs
- reference/mod.rs
- rustico-model/src/tests.rs
- tests/qsa.rs
- rustico-tokenizer/src/lib.rs
- scalar.rs
- AppState
- CachePolicy
- SyclBackend
- rustico-cuda/src/lib.rs
- Plan Results
- 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought
- Cmd
- reasoning.rs
- docs/bench/hw.md
- tune.rs
- plan.rs
- sys
- Guida pratica a rustico
- State
- MemPool
- HcDims
- Template Reference Tools
- bench_experts.rs
- Unicode Flags
- RawCtx
- Expert Sim Deps
- Backend trait (no CUDA types outside rustico-cuda)
- quant_kernels.rs
- logs.rs
- Guida pratica a rustico
- rsycl.cpp
- reference/qsa.rs
- gemm.cpp
- inflight.rs
- CUDA Pool Bench Doc
- hardware.rs
- MemPool
- Decode Budget with Real Measurements
- super
- Prefill GPU Threshold
- rustico-quant/src/lib.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- pathbuf
- advice.rs
- Piano prestazioni decode SYCL B60
- arc
- Sampler Reference Tool
- threads.rs
- random_weights
- propose
- DeviceBuf
- MILESTONES.md - Piano di sviluppo
- src/engram.rs
- gpu.rs
- M6 Cache in RAM e su disco
- CUDA Basic Kernels Doc
- Check Script
- LocalKind
- rustico-gguf/src/tests.rs
- Fake
- Expert Trace Build
- Sampler Ref Build
- SYCL decode profile on B60 (2026-12-17)
- Correct Before Fast
- profile.rs
- basic_kernels.rs
- RouterConfig
- GgufHeader
- Stream
- api.rs
- ngram.rs
- ModelConfig
- quant.cu
- rsycl.cpp
- 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download
- Tokenizer
- rustico-sycl/src/kernels.rs
- stop.rs
- ValueType
- .qwen4exp
- golden_sycl.rs
- expert-sim/src/main.rs
- scripts/build.sh
- Checkpoint
- rustico-server/src/lib.rs
- Fake
- ValueType
- mmvq q8_1 + dp4a matvec bench
- docs/bench/expert-access.md
- docs/bench/2026-12-10-cpu-experts.md
- ADR-004 Second backend: Vulkan first, ROCm later
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- chatopts.rs
- Model
- iq_buffer.rs
- run.rs
- VkAttnState
- Hybrid MoE offloading (experts in RAM, hot experts in VRAM)
- state
- encoder.rs
- rsycl_ctx
- rustico-spec/src/lib.rs
- MTP multi-token prediction layer
- SYCL split-K matvec on B60 (2026-12-17)
- Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60
- .qwen4exp
- rustico-quant/src/tables.rs
- 2026-12-16 — Decode workspace: what the pool costs per token
- Tokenizer
- golden_dequant.rs
- docs/bench/expert-access.md
- stop.rs
- 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s
- quant_kernels.rs
- pathbuf
- .from_gguf
- 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`)
- Checkpoint
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- 2026-12-17-sycl-aot.md
- instant
- steps
- load
- golden_vk.rs
- 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s
- 4. Primo avvio
- rustico-tokenizer/src/lib.rs
- Speculative decoding con drafter n-gram (M7, prima parte)
- Profile
- Golden logits CPU reference vs llama.cpp
- iq_buffer.rs
- HcDims
- qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)
- Workspace
- GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)
- Encoder visivo su GPU (M15 voce 3) — 2026-12-11
- plan.rs
- Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11
- Split 1/2 tensor table (911 tensors)
- CHANGELOG
- rustico-quant/src/tables.rs
- 2026-12-10 — Scheduler e server: decode con più sequenze
- golden_backend.rs
- Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- SYCL backend: installation and testing (M13)
- HostBytes
- Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11
- QuantType
- rustico-sycl/src/backend.rs
- 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB
- .partition_special
- 2026-12-16 — Decode workspace: what the pool costs per token
- 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement
- TensorInfo
- super
- openai_client.py
- 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s
- rustico-cli/build.rs
- golden_sampler.rs
- VramPeak
- VRAM only via memory planner respecting --vram-budget
- rustico tune coding quick
- Vision encoder on GPU (M15)
- rustico tune coding quick
- Vision encoder on GPU (M15)
- Vulkan B60 Q8_0 matvec
- vulkan-spike
- TokenType
- render_ref.cpp
- Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1)
- measure
- docs/budget-decode.md
- vulkan-spike/src/main.rs
- CudaBackend Benchmark (truncated model full-GPU)
- Cfg
- 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni
- dequant_ref.c
- reference/engram.rs
- context
- rsycl_matvec_ids
- .partition_special
- path
- instant
- B60 in box Thunderbolt 3: PCIe 3.0 x4, sync 15-25 us
- Qwen4-35B-A3B model (qwen4exp)
- golden_perplexity.rs
- EngramMark
- .from_model
- 2026-12-17-llamacpp-b60.md

## God Nodes (most connected - your core abstractions)
1. `PROGRESS.md - stato di avanzamento rustico` - 154 edges
2. `CudaBackend` - 112 edges
3. `DeviceBuf` - 103 edges
4. `WeightError` - 94 edges
5. `DeviceBuf` - 75 edges
6. `SyclBackend` - 72 edges
7. `VulkanBackend` - 70 edges
8. `PROGRESS.md - rustico status and session log` - 69 edges
9. `GgmlType` - 68 edges
10. `Stream` - 67 edges

## Surprising Connections (you probably didn't know these)
- `Speculative decoding: stesso output, bit per bit` --references--> `lane_sum()`  [INFERRED]
  docs/bench/2026-12-17-sycl-splitk.it.md → crates/rustico-sycl/cpp/dequant.h
- `Speculative decoding: same output, bit for bit` --references--> `lane_sum()`  [INFERRED]
  docs/bench/2026-12-17-sycl-splitk.md → crates/rustico-sycl/cpp/dequant.h
- `Micro-benchmark` --references--> `lane_sum_n()`  [INFERRED]
  docs/bench/2026-12-17-sycl-q6k.it.md → crates/rustico-sycl/cpp/dequant.h
- `Micro-benchmark` --references--> `lane_sum_n()`  [INFERRED]
  docs/bench/2026-12-17-sycl-q6k.md → crates/rustico-sycl/cpp/dequant.h
- `Contesto` --references--> `dn_delta()`  [INFERRED]
  docs/adr/ADR-003-deltanet-chunked.md → crates/rustico-cuda/kernels/blocks.cu

## Import Cycles
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-cpu/src/backend.rs -> crates/rustico-cpu/src/lib.rs -> crates/rustico-cpu/src/backend.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/kernels.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/kernels.rs`
- 2-file cycle: `crates/rustico-cuda/src/device.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/device.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/stop.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/sampler.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/plan.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/threshold.rs -> crates/rustico-moe/src/lib.rs`

## Hyperedges (group relationships)
- **Dashboard v2 / M16 sessions (web UI, logs, slots, sensors, refresh, shutdown)** — milestones_m16, progress_s_2026_12_16_dashv2, progress_s_2026_12_16_slots, progress_s_2026_12_16_sensors, progress_s_2026_12_17_refresh, progress_s_2026_12_17_shutdown [EXTRACTED 0.95]
- **APP.md section 3 vs real GGUF discoveries** — docs_model_qwen4_35b_a3b_app_md_section3, docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_mtp_nextn_layer, docs_model_qwen4_35b_a3b_attention_layer_layout, docs_model_qwen4_35b_a3b_deltanet, docs_model_qwen4_35b_a3b_hyper_connections, docs_model_qwen4_35b_a3b_indexer, docs_model_qwen4_35b_a3b_rope_sections [EXTRACTED 1.00]
- **B60 SYCL decode performance series (profile, split-K, plan)** — docs_bench_2026_12_17_sycl_decode_profile_doc, docs_bench_2026_12_17_sycl_splitk_doc, docs_piano_prestazioni_b60_doc, progress_s_2026_12_17_profile, progress_s_2026_12_17_splitk [EXTRACTED 1.00]
- **Backend trait implementations (CPU reference, CUDA, block ops)** — app_backend_trait, docs_adr_adr_002_backend_trait_block_level_ops, app_rustico_cpu, app_rustico_cuda [EXTRACTED 1.00]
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
- **Speculative identity chain on SYCL (rollback snapshots, shared decoder, bit-exact multi-token)** — progress_d_044, progress_specsycl, docs_bench_2026_12_17_sycl_splitk_bitexact [INFERRED 0.85]
- **Tokenizer golden fixtures vs llama.cpp** — tests_golden_tokenizer_expected_expected_token_ids, tests_golden_tokenizer_attrs_token_attributes, tests_golden_tokenizer_expected_special_token_parsing [INFERRED 0.95]

## Communities (249 total, 47 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.04
Nodes (39): attend_names(), ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, AttentionState, CudaBackend (+31 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.07
Nodes (85): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+77 more)

### Community 2 - "mount"
Cohesion: 0.05
Nodes (55): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, main(), ConfigError (+47 more)

### Community 3 - "scheduler/tests.rs"
Cohesion: 0.17
Nodes (37): a_request_with_images_starts_fresh_and_leaves_no_state_behind(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), finished_requests_feed_the_ngram_cache(), goes_back_to_the_prompt_checkpoint() (+29 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (3): Backend, DeviceReport, Heatmap

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.04
Nodes (18): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), PINNED_NOW, PINNED_PEAK (+10 more)

### Community 6 - "disk.rs"
Cohesion: 0.08
Nodes (35): block(), BlockFile, Counters, damaged_or_foreign_files_are_misses(), decode(), DiskCache, DiskStats, encode() (+27 more)

### Community 7 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.04
Nodes (76): CpuBackend delegates to reference, bit-identical baseline, M0 Setup, ricognizione e baseline, M1 GGUF loader, quantizzazioni, tokenizer, M2 Riferimento CPU (lento ma corretto), M3 Backend CUDA di base, M4 MoE offloading ibrido (CPU RAM + VRAM), M4 uscita: decode >= 35 tok/s @64k in <= 6 GB VRAM, D-003 Iperparametri solo da metadata GGUF (+68 more)

### Community 8 - "tune.rs"
Cohesion: 0.15
Nodes (18): Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), code_text(), code_text_is_deterministic_and_about_the_right_size(), Done, done(), done_is_read_from_the_server_timings() (+10 more)

### Community 9 - "quant.rs"
Cohesion: 0.08
Nodes (41): AttentionWeights, DeltaNetWeights, Kernels, Blas, dequant(), dequant_view(), has_mmq(), has_mmvq() (+33 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.09
Nodes (11): QsaDims, Rope, bytes_f32(), f32_bytes(), other(), Result, SyclAttnState, SyclBackend (+3 more)

### Community 11 - "blocks.cu"
Cohesion: 0.09
Nodes (9): batched_ops_equal_reference(), CpuBackend, fits(), shape(), view(), WeightError, Quant, Shape (+1 more)

### Community 12 - "threads.rs"
Cohesion: 0.06
Nodes (48): Active, CacheMetrics, Client, collect(), Event, Error, Logprobs, Started (+40 more)

### Community 13 - "rustico-sycl/src/lib.rs"
Cohesion: 0.05
Nodes (54): Call, Ctx, CTX, device_backend(), device_memory(), devices(), FLUSH_EVENTS, FREES (+46 more)

### Community 14 - "GGUF Values"
Cohesion: 0.08
Nodes (25): budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), OPEN, Part (+17 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.05
Nodes (60): PCIe H2D 6.3 GB/s (~25% of Gen4 x16), IOMMU DMA-FQ, rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), CpuExperts AVX2 expert FFN kernels (Q8_K activations), CudaBackend, rustico-cuda build.rs (nvcc fatbin, NVRTC fallback), CudaOptions (kv_host, kv_cache_blocks, max_ctx) (+52 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.05
Nodes (52): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Contesto, Decisione proposta, Fasce hardware, Opzioni di stack (+44 more)

### Community 17 - "src/hw.rs"
Cohesion: 0.20
Nodes (16): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+8 more)

### Community 18 - "CPU Backend"
Cohesion: 0.06
Nodes (23): VkBackendError, Host, Vk, coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo (+15 more)

### Community 19 - "mmq.cu"
Cohesion: 0.18
Nodes (5): Result, Other, VkBuf, VkDeltaState, VulkanBackend

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.11
Nodes (23): ApiError, auth(), cache_json(), cache_stats(), chat_completions(), completions(), config(), detokenize() (+15 more)

### Community 21 - "docs/GUIDA.md"
Cohesion: 0.06
Nodes (37): AGENTS.md (agent instructions), APP.md (rustico specification), ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike (+29 more)

### Community 22 - "Sampler"
Cohesion: 0.08
Nodes (19): MAGIC, Value, Array, Bool, F32, F64, I16, I32 (+11 more)

### Community 23 - "avx2.rs"
Cohesion: 0.19
Nodes (33): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+25 more)

### Community 24 - "rustico-cuda/src/lib.rs"
Cohesion: 0.08
Nodes (23): MoeWeights, SharedExpertWeights, CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size (+15 more)

### Community 25 - "GgmlType"
Cohesion: 0.05
Nodes (37): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+29 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.09
Nodes (21): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+13 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.07
Nodes (15): AliasCfg, Candidate, error(), Health, Router, secs(), splitmix(), Target (+7 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.06
Nodes (38): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style), Throttling termico GPU laptop (900 MHz), 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB (+30 more)

### Community 29 - "warp_sum"
Cohesion: 0.07
Nodes (20): gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, shader_of() (+12 more)

### Community 30 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.23
Nodes (10): split_qwen35(), bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), split_covers_input(), strs(), toy() (+2 more)

### Community 31 - "scalar.rs"
Cohesion: 0.10
Nodes (28): apply_signs(), dot_scaled(), iq1_m_512(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512(), iq3_s_512(), iq3_xxs_512() (+20 more)

### Community 32 - "Forward"
Cohesion: 0.10
Nodes (9): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>, Work, Decode (+1 more)

### Community 33 - "rustico-quant/src/lib.rs"
Cohesion: 0.11
Nodes (37): bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs() (+29 more)

### Community 36 - "rustico-cuda/src/backend.rs"
Cohesion: 0.15
Nodes (5): GraphError, Backend, Usage, View, Model<'m, B>

### Community 37 - "preprocess.rs"
Cohesion: 0.13
Nodes (30): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+22 more)

### Community 38 - "dp4a"
Cohesion: 0.34
Nodes (20): byte_of(), dp4a(), g64hi(), g64lo(), h2f(), int_b2(), k_scales(), q8d() (+12 more)

### Community 39 - "MILESTONES.md - piano di sviluppo rustico"
Cohesion: 0.08
Nodes (35): Vision usage: describe and image_url data URLs, Trait Backend (CpuBackend / CudaBackend), M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti, MILESTONES.md - piano di sviluppo rustico, M10 Docker, packaging e release, M11 Preparazione multi-backend, M14 Tuning automatico per profilo (rustico tune), M14b Kernel CPU per gli esperti di UD-Q4_K_M (+27 more)

### Community 40 - "src/experts.rs"
Cohesion: 0.10
Nodes (15): HostOptions, Routed, Host, Vram, COPY_THREADS, CudaOptions, ExpertCache, ExpertPlacement (+7 more)

### Community 41 - "rustico-sycl/src/backend.rs"
Cohesion: 0.11
Nodes (21): DeltaSnaps, DevMoe, EngramSnaps, GEMM_MIN_TOKENS, KeptQ8, SNAP_POSITIONS, SyclAttention, SyclBackendError (+13 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.11
Nodes (19): a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED, evicts_least_recently_used_leaf_within_the_budget() (+11 more)

### Community 43 - "Device"
Cohesion: 0.13
Nodes (15): global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer (+7 more)

### Community 44 - "ModelConfig"
Cohesion: 0.14
Nodes (31): available(), dot_fn(), available(), detected(), dot_fn(), dot_fn(), DotFn, implementation() (+23 more)

### Community 45 - "GraphError"
Cohesion: 0.06
Nodes (32): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+24 more)

### Community 46 - "GgufModel"
Cohesion: 0.11
Nodes (31): DeltaNetViews, EngramViews, HcMixViews, MoeDims, MoeViews, MtpViews, QsaViews, SharedExpertViews (+23 more)

### Community 47 - "backend_ops.rs"
Cohesion: 0.14
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 48 - "reference/mod.rs"
Cohesion: 0.10
Nodes (15): imrope_equals_neox_for_text_positions(), Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm_groups_per_head(), rms_norm_unit_rms(), Rope (+7 more)

### Community 49 - "rustico-model/src/tests.rs"
Cohesion: 0.30
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 50 - "tests/qsa.rs"
Cohesion: 0.06
Nodes (60): is_stub(), a_kept_input_gives_the_same_bits(), cases(), f16_bits(), integer_dot(), matvec_bandwidth(), matvec_ids_matches_the_reference_for_every_type(), matvec_matches_the_reference_for_every_type() (+52 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.10
Nodes (27): att_stage(), block_scan(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at() (+19 more)

### Community 52 - "scalar.rs"
Cohesion: 0.10
Nodes (5): ConfigError, Done, Token, Scheduler<F>, top_logprobs()

### Community 53 - "AppState"
Cohesion: 0.16
Nodes (30): items(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+22 more)

### Community 54 - "CachePolicy"
Cohesion: 0.14
Nodes (6): Admission, CachePolicy, Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 55 - "SyclBackend"
Cohesion: 0.07
Nodes (34): Web dashboard and playground, Expert VRAM cache with LFU decay policy, Expert placement: routed experts in RAM, hot in VRAM cache, Decode flow: GPU cached experts + CPU cold experts in parallel, O1 hybrid MoE offloading, Prefill expert streaming with double buffering, Router to upstream engines (llama.cpp, vLLM, Ollama), Indexer Raw Keys (only incomplete block kept) (+26 more)

### Community 56 - "rustico-cuda/src/lib.rs"
Cohesion: 0.11
Nodes (17): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, float_repr_like_python(), generation_tags_become_noops() (+9 more)

### Community 57 - "Plan Results"
Cohesion: 0.13
Nodes (16): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+8 more)

### Community 58 - "2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought"
Cohesion: 0.12
Nodes (12): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats, argmax(), check() (+4 more)

### Community 59 - "Cmd"
Cohesion: 0.16
Nodes (12): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), Guard, list(), Live, MAX_TEXT (+4 more)

### Community 60 - "reasoning.rs"
Cohesion: 0.09
Nodes (16): collect(), Kind, Chat, Completion, Piece, Done, Error, Probs (+8 more)

### Community 61 - "docs/bench/hw.md"
Cohesion: 0.05
Nodes (42): GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant, Hardware tiers: iGPU, discrete Arc, data center (+34 more)

### Community 62 - "tune.rs"
Cohesion: 0.11
Nodes (9): ModelRunner<'a, 'm, B>, Layer, LOGIT_ROWS, Mixer, Recurrent, Sparse, Model, Mtp (+1 more)

### Community 63 - "plan.rs"
Cohesion: 0.10
Nodes (30): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), budgets_parse_auto_as_no_limit(), buffers(), dims() (+22 more)

### Community 64 - "sys"
Cohesion: 0.17
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 65 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 66 - "State"
Cohesion: 0.12
Nodes (17): cache_type(), clip(), collapse(), collapse_and_ranges(), fmt_dims(), GIB, md_cell(), MIB (+9 more)

### Community 67 - "MemPool"
Cohesion: 0.11
Nodes (15): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+7 more)

### Community 68 - "HcDims"
Cohesion: 0.13
Nodes (17): HcDims, combine(), gated_mean(), HcMixWeights<'a>, init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean() (+9 more)

### Community 69 - "Template Reference Tools"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 70 - "bench_experts.rs"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 71 - "Unicode Flags"
Cohesion: 0.19
Nodes (16): MtpDims, HcMixWeights, Matrix, Layer, Mixer, Recurrent, Sparse, Model (+8 more)

### Community 72 - "RawCtx"
Cohesion: 0.20
Nodes (26): ATTEND_SPLIT_TOKENS, rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+18 more)

### Community 73 - "Expert Sim Deps"
Cohesion: 0.06
Nodes (46): Open issue: prefill 3.1x slower than llama.cpp at 64k, Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Prestazioni rimandate da M4 (AVX-512, MMQ, CUDA graphs, workspace), Gated DeltaNet chunked per prefill (D-022), M5 Paged KV cache con CUDA VMM (D-034), M5 Engine, API e contesti lunghi, M7 Speculative decoding (n-gram + MTP), M7 exit: speedup >= 15% and O9 with MTP (not reached) (+38 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.04
Nodes (45): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench, RUSTICO_NVRTC runtime kernel compilation fallback (+37 more)

### Community 75 - "quant_kernels.rs"
Cohesion: 0.32
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 76 - "logs.rs"
Cohesion: 0.25
Nodes (25): Act, act_dir(), bf16_roundtrip(), compare(), deltanet_matches_llama_cpp(), engram_matches_llama_cpp(), f32_vec(), greedy_generation_matches_llama_cpp() (+17 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.11
Nodes (16): advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb(), raw_snapshot() (+8 more)

### Community 78 - "rsycl.cpp"
Cohesion: 0.11
Nodes (35): bytes_ne0(), rsycl_ctx, gpus(), iq4_values(), mgraph, mmvq_any(), Mv, quantize_into() (+27 more)

### Community 79 - "reference/qsa.rs"
Cohesion: 0.13
Nodes (16): hash_rows(), route(), select_positions(), WEIGHT_SUM_MIN, rms_norm(), rms_norm_groups(), route_keeps_top_and_normalizes(), attend() (+8 more)

### Community 80 - "gemm.cpp"
Cohesion: 0.26
Nodes (8): rsycl_rec(), gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort(), rsycl_ctx, rsycl_graph_cut()

### Community 81 - "inflight.rs"
Cohesion: 0.19
Nodes (12): Args, BATCH, chunk_nll(), run(), chunks_and_scored_range_match_llama_cpp(), log_prob(), log_prob_is_shift_invariant_and_normalized(), merge_equals_sequential() (+4 more)

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.09
Nodes (18): Cli, Cmd, Bench, BenchExperts, Describe, Hw, Inspect, NgramBuild (+10 more)

### Community 83 - "hardware.rs"
Cohesion: 0.11
Nodes (29): an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, Hardware, Auto (+21 more)

### Community 84 - "MemPool"
Cohesion: 0.10
Nodes (24): qsa_attend_combine(), qsa_scores(), qsa_select(), sel_key(), 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`, Con raffreddamento: CPU in modalità performance, ventole al massimo, Confronto con llama.cpp nelle stesse condizioni, Correttezza (+16 more)

### Community 85 - "Decode Budget with Real Measurements"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 87 - "Prefill GPU Threshold"
Cohesion: 0.27
Nodes (23): bitf(), block_bytes(), block_vals(), byteof(), f16(), grid4(), grid8(), half_to_float() (+15 more)

### Community 88 - "rustico-quant/src/lib.rs"
Cohesion: 0.08
Nodes (25): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer(), Qwen4 Jinja Chat Template (golden fixture) (+17 more)

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.11
Nodes (12): Args, et(), Layer, Raw, rng(), run(), tensor(), HostBytes (+4 more)

### Community 90 - "pathbuf"
Cohesion: 0.19
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 91 - "advice.rs"
Cohesion: 0.17
Nodes (3): Buffer, VkDevice, Pipeline

### Community 92 - "Piano prestazioni decode SYCL B60"
Cohesion: 0.14
Nodes (24): Da non fare ora: grafo SYCL del decode, XMX joint_matrix, Piano prestazioni decode SYCL B60, P1 Attenzione sparsa a contesto lungo, P2 Pausa host a contesto lungo, P3 output (lm_head) Q6_K, P4 Righe corte Q8_0 8192x256 (hc up), P5 Matvec esperti IQ con tabelle in memoria locale, P6 Matvec medi K-quant e IQ4_XS (+16 more)

### Community 93 - "arc"
Cohesion: 0.17
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 94 - "Sampler Reference Tool"
Cohesion: 0.15
Nodes (18): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetState, DeltaNetWeights (+10 more)

### Community 95 - "threads.rs"
Cohesion: 0.16
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 96 - "random_weights"
Cohesion: 0.12
Nodes (6): rms_norm_f32(), softmax_f32(), block_max(), block_sum(), vit_attention(), vit_layernorm()

### Community 97 - "propose"
Cohesion: 0.27
Nodes (10): a_candidate_must_beat_the_noise_to_be_adopted(), Args, chrono_stamp(), cmdline(), decide(), report(), run(), Verdict (+2 more)

### Community 98 - "DeviceBuf"
Cohesion: 0.21
Nodes (19): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+11 more)

### Community 99 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.09
Nodes (19): quant_type(), gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S (+11 more)

### Community 100 - "src/engram.rs"
Cohesion: 0.13
Nodes (4): AppState, router(), serve(), ServerConfig

### Community 101 - "gpu.rs"
Cohesion: 0.18
Nodes (10): a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit(), DeviceNeed, G, need() (+2 more)

### Community 102 - "M6 Cache in RAM e su disco"
Cohesion: 0.12
Nodes (17): Engram n-gram embedding table (20B params), Tiered KV: VRAM / pinned RAM / disk, Long context objective 64k in VRAM, Paged and quantized KV cache (f16/q8_0/q4_0), Prefix/KV cache tiers L0 VRAM, L1 RAM, L2 disk, K/V rows in mapped pinned RAM (--kv-offload), Model split files: --split / RUSTICO_SPLIT / symlinks, Finding: Engram is llama.cpp ple, Q8_0 20.27 GiB in split 2 (+9 more)

### Community 103 - "CUDA Basic Kernels Doc"
Cohesion: 0.21
Nodes (9): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+1 more)

### Community 104 - "Check Script"
Cohesion: 0.25
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 105 - "LocalKind"
Cohesion: 0.50
Nodes (4): LocalKind, Chat, Completion, None

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.19
Nodes (18): parse_split_path(), split_path(), bad_alignment_rejected(), custom_alignment(), every_truncation_is_an_error_not_a_panic(), inconsistent_splits_rejected(), mmap_tensor_data(), open_by_first_split_and_explicit_files() (+10 more)

### Community 107 - "Fake"
Cohesion: 0.15
Nodes (3): Fake, FakeError, FakeState

### Community 108 - "Expert Trace Build"
Cohesion: 0.22
Nodes (7): main(), post(), VramPeak, complete(), main(), complete(), main()

### Community 109 - "Sampler Ref Build"
Cohesion: 0.17
Nodes (6): Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE

### Community 110 - "SYCL decode profile on B60 (2026-12-17)"
Cohesion: 0.21
Nodes (16): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+8 more)

### Community 111 - "Correct Before Fast"
Cohesion: 0.13
Nodes (19): M16 Dashboard v2: log, playground interattivo, ispezione richieste, M16a Base: UI in web/ con moduli ES, incorporata con include_str! (ADR-006), M16b Log: buffer ad anello di stderr, SSE /api/logs/stream, M16c Playground interattivo: Invio invia, Stop, markdown, storico IndexedDB, M16d Richieste: tabella in corso con Annulla, cattura opzionale --capture-requests, M16e Config, slot, hardware: throttling e sensori Intel xe, refresh regolabile, M16f Rifinitura e prove, ADR-006 Dashboard v2: tabella include_str!, cattura stderr, niente chiave negli URL (+11 more)

### Community 112 - "profile.rs"
Cohesion: 0.21
Nodes (14): ALL, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB, plan() (+6 more)

### Community 113 - "basic_kernels.rs"
Cohesion: 0.38
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 114 - "RouterConfig"
Cohesion: 0.21
Nodes (7): ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings

### Community 115 - "GgufHeader"
Cohesion: 0.07
Nodes (13): DEFAULT_ALIGNMENT, GgufFile, GgufHeader, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, TensorInfo, KEY_SPLIT_COUNT (+5 more)

### Community 116 - "Stream"
Cohesion: 0.07
Nodes (24): Stream, Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc (+16 more)

### Community 117 - "api.rs"
Cohesion: 0.12
Nodes (13): dn_conv(), dn_delta(), warp_sum(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione (+5 more)

### Community 118 - "ngram.rs"
Cohesion: 0.27
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 119 - "ModelConfig"
Cohesion: 0.12
Nodes (21): ConfigError, Invalid, Tensor, UnsupportedArch, EngramConfig, HyperConnConfig, IndexerConfig, LayerKind (+13 more)

### Community 120 - "quant.cu"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 121 - "rsycl.cpp"
Cohesion: 0.12
Nodes (17): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+9 more)

### Community 122 - "2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download"
Cohesion: 0.14
Nodes (12): 1. Graph of the decode step: measured, not adopted, 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download, 2. One q8_1 copy of a block's input, 3. Logits download, Checks, 1. Grafo del passo di decode: misurato, non adottato, 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente, 2. Una sola copia q8_1 dell'input di un blocco (+4 more)

### Community 124 - "rustico-sycl/src/kernels.rs"
Cohesion: 0.36
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 125 - "stop.rs"
Cohesion: 0.28
Nodes (13): apply_hardware(), apply_profile(), Args, device_memory(), disk_tag(), engram_stats_file(), ENGRAM_STATS_ROWS, engram_tag() (+5 more)

### Community 126 - "ValueType"
Cohesion: 0.22
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 127 - ".qwen4exp"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 128 - "golden_sycl.rs"
Cohesion: 0.28
Nodes (13): argmax(), check(), integer_matvec_keeps_the_perplexity(), LAYERS, layers(), model(), run(), SERIAL (+5 more)

### Community 129 - "expert-sim/src/main.rs"
Cohesion: 0.14
Nodes (8): DecayLfu, expert_bytes(), Lru, main(), Policy, run(), Static, Trace

### Community 130 - "scripts/build.sh"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 131 - "Checkpoint"
Cohesion: 0.21
Nodes (5): Checkpoint, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 133 - "Fake"
Cohesion: 0.29
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 134 - "ValueType"
Cohesion: 0.11
Nodes (14): ValueType, Array, Bool, F32, F64, I16, I32, I64 (+6 more)

### Community 135 - "mmvq q8_1 + dp4a matvec bench"
Cohesion: 0.17
Nodes (13): CudaBackend truncated 4-layer model bench, Basic CUDA kernels (M3) bench, CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual), CUDA quantized matvec/matmul bench, Grouped expert kernels (mmvq_grouped, swiglu_q8_1), mmvq q8_1 + dp4a matvec bench, Multi-sequence batch, priorities, queue limit (+5 more)

### Community 136 - "docs/bench/expert-access.md"
Cohesion: 0.20
Nodes (12): Expert Cache (VRAM), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, AVX-512 VNNI CPU kernels, AVX2 Q8_K Expert Kernels, Decode synchronization analysis, Hybrid MoE First Full-Model Run, Persisted Expert Statistics Warm-up (--expert-stats) (+4 more)

### Community 137 - "docs/bench/2026-12-10-cpu-experts.md"
Cohesion: 0.18
Nodes (12): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, AVX2 kernels bit-identical to scalar, AVX-512 VNNI + VBMI lever, rustico bench-experts command, calibrate_threads, CPU expert kernels are compute-bound (~50% RAM bandwidth), Hugepages and software prefetch: no measurable effect (+4 more)

### Community 138 - "ADR-004 Second backend: Vulkan first, ROCm later"
Cohesion: 0.15
Nodes (13): Unreleased: Vulkan backend (M12), ADR-003 Chunked Gated DeltaNet for prefill, dn_delta_chunked_16_64 kernel, ADR-004 Second backend: Vulkan first, ROCm later, Backend trait audit, ROCm/HIP option, Vulkan spike (wgpu WGSL Q8_0 matvec), qsa_flash sparse attention prefill on tensor cores (+5 more)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.35
Nodes (8): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible()

### Community 141 - "Model"
Cohesion: 0.17
Nodes (7): device_memory(), Args, generate(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, run(), Utf8Stream

### Community 142 - "iq_buffer.rs"
Cohesion: 0.15
Nodes (9): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+1 more)

### Community 143 - "run.rs"
Cohesion: 0.24
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 145 - "Hybrid MoE offloading (experts in RAM, hot experts in VRAM)"
Cohesion: 0.25
Nodes (8): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), llama.cpp / ggml (reference implementation), Prefill expert streaming to GPU with double buffering, rustico LLM inference engine, rustico-moe crate

### Community 146 - "state"
Cohesion: 0.15
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 147 - "encoder.rs"
Cohesion: 0.32
Nodes (9): bf16(), enabled(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid() (+1 more)

### Community 148 - "rsycl_ctx"
Cohesion: 0.06
Nodes (30): rsycl_ctx, ev, exec, graph, keep_cols, keep_ready, keep_rows, keep_x (+22 more)

### Community 150 - "MTP multi-token prediction layer"
Cohesion: 0.18
Nodes (12): Gated DeltaNet linear attention (30 layers), MTP multi-token prediction layer, N-gram speculative decoding (context/dynamic/static), N-gram speculative (lookup) decoding, Speculative verify and rollback (KV truncation, recurrent states), Speculative verification and rollback of recurrent states, Online cost model (SpecCosts) keeps speculation off when it does not pay, MTP drafter acceptance 71-74% at k=1 (+4 more)

### Community 151 - "SYCL split-K matvec on B60 (2026-12-17)"
Cohesion: 0.24
Nodes (13): 2026-12-17 — SYCL split-K matvec on the B60: decode 39.6 → 47.2 tok/s, Speculative decoding bit-for-bit: one-token and multi-token matvec share decoder lane_sum_nt<1>, Correctness, Device busy time 24.3 -> 20.2 ms/token (wall 25.2 -> 21.2), SYCL split-K matvec on B60 (2026-12-17), Regressione Q8_0 8192x256 non diviso: 16.4 -> 19.8 us, Result, Speculative decoding: same output, bit for bit (+5 more)

### Community 152 - "Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60"
Cohesion: 0.07
Nodes (30): mmvq_dispatch(), Mv<rd::Q6_K>, parts, qk, ts, vdr, rsycl_matvec(), splitk_ways() (+22 more)

### Community 153 - ".qwen4exp"
Cohesion: 0.15
Nodes (11): 1. Install oneAPI (Ubuntu / Pop!_OS 24.04), 2. Build and test, 3. Try the model (after the spike), 4. Notes from the first run on the B60 (2026-12-16), 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04), 2. Compilare e provare, 3. Provare il modello (dopo lo spike), 5. Quale dispositivo, e il primo avvio (+3 more)

### Community 154 - "rustico-quant/src/tables.rs"
Cohesion: 0.20
Nodes (9): IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS (+1 more)

### Community 155 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Verdetto, Scratch allocations in decode, Verdict

### Community 156 - "Tokenizer"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, Correttezza, Lettura, Velocità, Reading, Speed

### Community 157 - "golden_dequant.rs"
Cohesion: 0.43
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 159 - "docs/bench/expert-access.md"
Cohesion: 0.28
Nodes (8): Byte Hit Rate metric, Byte hit rate metric (CPU time proportional to bytes), tools/expert-sim, tools/expert-trace, LRU Policy, LFU-decay vs LRU vs static policies, Bottleneck shifts to GPU fixed weights (~6 ms) and 40 syncs/token, Hit rate measured 78-84% raises ceiling to 68-83 tok/s

### Community 160 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 161 - "2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s"
Cohesion: 0.29
Nodes (6): 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s, Correttezza, Cosa è cambiato, Dove va il tempo ora (20.2 ms per token), Risultato, Speculative decoding: stesso output, bit per bit

### Community 162 - "quant_kernels.rs"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 163 - "pathbuf"
Cohesion: 0.13
Nodes (14): archs(), compile(), find_nvcc(), inline_includes(), main(), find_icpx(), gcc_install_dir(), main() (+6 more)

### Community 164 - ".from_gguf"
Cohesion: 0.18
Nodes (8): Result, TokenizerError, Invalid, Missing, Unsupported, byte_to_char_table(), CATEGORY_RANGES, WHITESPACE

### Community 165 - "2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`)"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, Prestazioni

### Community 167 - "ADR-006 — Dashboard v2: embedded files, log capture, request registry"
Cohesion: 0.25
Nodes (6): ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences, Decisions, ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste, Conseguenze, Decisioni

### Community 169 - "instant"
Cohesion: 0.14
Nodes (10): hw(), HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range(), sum() (+2 more)

### Community 170 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 171 - "load"
Cohesion: 0.16
Nodes (10): Args, BATCH, run(), device_need(), finish(), free_vram(), GpuArgs, load() (+2 more)

### Community 172 - "golden_vk.rs"
Cohesion: 0.38
Nodes (8): argmax(), check(), LAYERS, model(), run(), sparse_selection_on_vulkan_matches_cpu(), truncated(), truncated_model_on_vulkan_matches_cpu()

### Community 173 - "2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s"
Cohesion: 0.10
Nodes (19): mmvq_shape(), Mv<rd::Q8_0>, parts, qk, ts, vdr, vec_dot_q8_0(), 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s (+11 more)

### Community 174 - "4. Primo avvio"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 175 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.16
Nodes (11): Bigram, Bpe, EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES (+3 more)

### Community 176 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.33
Nodes (6): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte)

### Community 177 - "Profile"
Cohesion: 0.22
Nodes (8): Profile, Agent, Batch, Chat, Coding, score(), scores_weigh_what_the_profile_cares_about(), weights()

### Community 178 - "Golden logits CPU reference vs llama.cpp"
Cohesion: 0.33
Nodes (6): Golden logits CPU reference vs llama.cpp, Perplexity wikitext-2 vs llama.cpp, Quant quality vs UD-Q8_K_XL, CPU reference graph run, 04-chat golden prompt, Golden logits harness

### Community 179 - "iq_buffer.rs"
Cohesion: 0.33
Nodes (5): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`)

### Community 180 - "HcDims"
Cohesion: 0.33
Nodes (5): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11

### Community 181 - "qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)"
Cohesion: 0.24
Nodes (12): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Hyper-connections (4 branches, low-rank 256, residual stream 4x2048), Attention indexer (MQA 4/1, dim 128, top-k 2048), MTP layer included as blk.40 (nextn_predict_layers=1), qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048), Multi-section RoPE [11,11,10,0], 64 dims, theta 1e7 (+4 more)

### Community 182 - "Workspace"
Cohesion: 0.18
Nodes (7): ModelRunner, LayerState, Recurrent, Sparse, MtpState, MtpWs, Workspace

### Community 183 - "GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)"
Cohesion: 0.31
Nodes (10): Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), Expert quant types per layer (IQ1_M..IQ3_S, Q4_K at MTP), GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits), GSQ-RCO-IQ3_XXS quant (experts IQ1_M..IQ3_S, imatrix), imatrix calibration (632 entries, 1000 chunks), Tokenizer gpt2 BPE pre qwen4, 248320 tokens (+2 more)

### Community 184 - "Encoder visivo su GPU (M15 voce 3) — 2026-12-11"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 185 - "plan.rs"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati)

### Community 186 - "Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11"
Cohesion: 0.70
Nodes (4): fail(), ok(), build.sh script, warn()

### Community 187 - "Split 1/2 tensor table (911 tensors)"
Cohesion: 0.24
Nodes (10): Shared expert FFN (512) with gate, Full attention tensors (attn_q/k/v/output, q/k norm) at layers 3,7,...,39,40, Indexer tensors (indexer.q_proj, k_proj, q_norm, k_norm), Output head tensors (output.weight Q6_K, output_hc_down/norm/up), Routed expert tensors (ffn_gate/up/down_exps, 256 experts, mixed IQ1_M..IQ3_S, Q4_K in blk.40), Router tensor ffn_gate_inp (2048x256 F32), Shared expert tensors (ffn_gate/up/down_shexp, ffn_gate_inp_shexp), Split 1/2 tensor table (911 tensors) (+2 more)

### Community 188 - "CHANGELOG"
Cohesion: 0.22
Nodes (8): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Unreleased: chat template/reasoning, vision, profiles, tune

### Community 189 - "rustico-quant/src/tables.rs"
Cohesion: 0.50
Nodes (3): 2026-12-10 — KV q4_0 e KV paginata, KV paginata (default; `--no-paged-kv` per il vecchio comportamento), KV q4_0 (`--cache-type-k/v q4_0`)

### Community 190 - "2026-12-10 — Scheduler e server: decode con più sequenze"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Scheduler e server: decode con più sequenze, `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl)

### Community 191 - "golden_backend.rs"
Cohesion: 0.50
Nodes (3): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Tempi

### Community 192 - "Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11"
Cohesion: 0.50
Nodes (3): Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11

### Community 193 - "ADR-006 — Dashboard v2: embedded files, log capture, request registry"
Cohesion: 0.50
Nodes (3): Correttezza, Ottimizzazione: letture a 32 bit (stessa sessione), Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

### Community 209 - "2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s"
Cohesion: 0.17
Nodes (10): 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s, A fix: the q8_1 quantization on the device, Checks, Device time per call, 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s, Modello, Tempo del dispositivo per chiamata, Una correzione: la quantizzazione q8_1 sul dispositivo (+2 more)

### Community 224 - "TokenType"
Cohesion: 0.22
Nodes (8): TokenType, Byte, Control, Normal, Undefined, Unknown, Unused, UserDefined

### Community 226 - "Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1)"
Cohesion: 0.28
Nodes (9): Decision D-004 (Engram on NVMe), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), GGUF split files (split.no/split.count/split.tensors.count), rustico-gguf parser, rustico inspect command, per_layer_token_embd.weight (128x160003584 Q8_0, 21.76 GB), Engram/PLE projection tensors at blk.1 (ple_key, ple_value, ple_conv1d, ple_norm_*), Split 2/2 tensor table (Engram) (+1 more)

### Community 228 - "measure"
Cohesion: 0.23
Nodes (9): http(), measure(), Phase, Req, req(), send(), Server, workload() (+1 more)

### Community 229 - "docs/budget-decode.md"
Cohesion: 0.29
Nodes (6): Re-evaluating D-013 with real UD-Q4_K_M header, Decode Speed Levers (expert cache, sparse attention, CPU kernels, hugepages), O9 Target (>= 40 tok/s decode @ 64k), Weights read per token: 378 MB experts + 1914 MB VRAM, Experts read per decode token ~378 MB, Memory budget by tensor role (routed experts 11.70 GiB)

### Community 230 - "vulkan-spike/src/main.rs"
Cohesion: 0.36
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 231 - "CudaBackend Benchmark (truncated model full-GPU)"
Cohesion: 0.22
Nodes (10): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+2 more)

### Community 232 - "Cfg"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 233 - "2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni"
Cohesion: 0.33
Nodes (5): 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni, Costi di lancio e trasferimento (micro-benchmark, B60 via Thunderbolt 3), Profilo del decode con i timestamp del dispositivo, Prossimi passi (stime, da misurare), Risultato

### Community 235 - "reference/engram.rs"
Cohesion: 0.17
Nodes (12): EngramParams, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState, EngramWeights, EngramWeights<'a>, forward_token(), gates() (+4 more)

### Community 236 - "context"
Cohesion: 0.23
Nodes (5): open(), Args, files_of(), run(), tokenizer_tag()

### Community 237 - "rsycl_matvec_ids"
Cohesion: 0.70
Nodes (5): rsycl_matvec_ids(), mmvq(), rsycl_mmvq_ids(), Cosa è cambiato, What changed

### Community 238 - ".partition_special"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 239 - "path"
Cohesion: 0.27
Nodes (8): argmax(), batched_backend_equals_reference(), model(), same_bits(), Logits, All, Last, None

### Community 240 - "instant"
Cohesion: 0.36
Nodes (5): best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport

### Community 243 - "Qwen4-35B-A3B model (qwen4exp)"
Cohesion: 0.29
Nodes (6): Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks), Qwen4-35B-A3B model (qwen4exp), Qwen Sparse Attention with indexer (10 layers, 2048 token budget), Flash-decoding split attention kernels (qsa_attend_part/combine), Model blocks: HC, DeltaNet, sparse attention, MoE, Engram, MTP

### Community 244 - "golden_perplexity.rs"
Cohesion: 0.29
Nodes (5): CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA, perplexity_matches_llama_cpp()

### Community 245 - "EngramMark"
Cohesion: 0.50
Nodes (3): EngramMark, Spec, VkEngramState

## Knowledge Gaps
- **481 isolated node(s):** `Entry<P, C>`, `Slot<S, C>`, `Device`, `Chat`, `Completion` (+476 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1408 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **47 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60` connect `Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60` to `MemPool`, `Piano prestazioni decode SYCL B60`, `AppState`, `Prefill GPU Threshold`?**
  _High betweenness centrality (0.160) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Entry<P, C>`, `Slot<S, C>`, `Device` to the rest of the system?**
  _481 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.042337164750957855 - nodes in this community are weakly interconnected._
- **Why does `Piano prestazioni decode SYCL B60` connect `Piano prestazioni decode SYCL B60` to `SYCL decode profile on B60 (2026-12-17)`, `scheduler.rs`, `B60 in box Thunderbolt 3: PCIe 3.0 x4, sync 15-25 us`, `SYCL split-K matvec on B60 (2026-12-17)`, `Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60`?**
  _High betweenness centrality (0.158) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `read_f32()` and `upload_f32()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.06529209621993128 - nodes in this community are weakly interconnected._