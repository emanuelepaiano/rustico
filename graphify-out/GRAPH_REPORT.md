# Graph Report - rustico  (2026-12-17)

## Corpus Check
- 347 files · ~485,881 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 86 file(s) not represented in the graph (top: .comp 52, .bin 17, (none) 6)

## Summary
- 5322 nodes · 12694 edges · 228 communities (189 shown, 39 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 579 edges (avg confidence: 0.82)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `8ba94a0d`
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
- GGML Types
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
- MILESTONES.md - Piano di sviluppo
- Sampler
- GgufHeader
- rustico-cuda/src/lib.rs
- GgmlType
- GGUF Tests & Splits
- rustico-sycl/src/lib.rs
- Scheduler Core
- warp_sum
- rustico-sycl/src/backend.rs
- App Spec Overview
- Forward
- rustico-quant/src/lib.rs
- kernels/experts.rs
- disk.rs
- rustico-cuda/src/backend.rs
- preprocess.rs
- docs/bench/baseline-llamacpp.md
- avx512.rs
- GGUF Errors & Parsing
- Golden Harness & Template
- Scheduler Tests
- Device
- ModelConfig
- GraphError
- GgufModel
- backend_ops.rs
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
- docs/GUIDA.md
- tune.rs
- plan.rs
- sys
- Guida pratica a rustico
- State
- instant
- hc.rs
- Template Reference Tools
- bench_experts.rs
- Unicode Flags
- RawCtx
- Expert Sim Deps
- Backend trait (no CUDA types outside rustico-cuda)
- .from_model
- logs.rs
- Guida pratica a rustico
- Reference Run Bench
- pathbuf
- reference/engram.rs
- inflight.rs
- CUDA Pool Bench Doc
- hardware.rs
- MemPool
- Decode Budget with Real Measurements
- Fake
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
- serve.rs
- DeviceBuf
- MILESTONES.md - Piano di sviluppo
- src/engram.rs
- gpu.rs
- Activation Dump Scripts
- CUDA Basic Kernels Doc
- Check Script
- quant_kernels.rs
- rustico-gguf/src/tests.rs
- Fake
- Expert Trace Build
- Sampler Ref Build
- Tokenizer Ref Build
- Correct Before Fast
- profile.rs
- basic_kernels.rs
- RouterConfig
- Web Dashboard
- prefix.rs
- api.rs
- ngram.rs
- RouterConfig
- quant.cu
- rsycl.cpp
- gemm.cpp
- rustico
- rustico-sycl/src/kernels.rs
- stop.rs
- ValueType
- .qwen4exp
- golden_sycl.rs
- expert-sim/src/main.rs
- scripts/build.sh
- ValueType
- rustico-server/src/lib.rs
- Fake
- ADR-004 — Secondo backend: Vulkan prima, ROCm dopo
- TokenType
- 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci
- docs/bench/2026-12-10-cpu-experts.md
- ADR-004 Second backend: Vulkan first, ROCm later
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- context
- 2026-12-10 — KV q4_0 e KV paginata
- iq_buffer.rs
- run.rs
- Basic CUDA kernels (M3) bench
- O9 decode >= 40 tok/s @ 64k
- Split 1/2 tensor table (911 tensors)
- encoder.rs
- VkDevice
- rustico-spec/src/lib.rs
- MTP multi-token prediction layer
- golden_vk.rs
- basic_kernels.rs
- .qwen4exp
- rustico-quant/src/tables.rs
- 2026-12-16 — Decode workspace: what the pool costs per token
- Tokenizer
- docs/bench/expert-access.md
- ADR-005 — Stack Intel (piano futuro)
- stop.rs
- [0.1.0] — 2026-12-11
- quant_kernels.rs
- paged.rs
- render_ref.cpp
- rustico-server/src/vision.rs
- Checkpoint
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- ngram_build.rs
- HostBuffer
- steps
- Hybrid MoE offloading (experts in RAM, hot experts in VRAM)
- Expert placement: routed experts in RAM, hot in VRAM cache
- Pipeline
- 4. Primo avvio
- vision_resize_check.py
- Speculative decoding con drafter n-gram (M7, prima parte)
- path
- Golden logits CPU reference vs llama.cpp
- iq_buffer.rs
- HcDims
- qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)
- rustico-cuda/src/hwbench.rs
- super
- Encoder visivo su GPU (M15 voce 3) — 2026-12-11
- plan.rs
- Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11
- decode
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
- instant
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
- .new
- rustico-cli/src/main.rs
- rustico-cpu/src/hwbench.rs

## God Nodes (most connected - your core abstractions)
1. `PROGRESS.md - stato di avanzamento rustico` - 154 edges
2. `CudaBackend` - 112 edges
3. `DeviceBuf` - 103 edges
4. `WeightError` - 94 edges
5. `SyclBackend` - 70 edges
6. `VulkanBackend` - 70 edges
7. `DeviceBuf` - 69 edges
8. `PROGRESS.md - rustico status and session log` - 69 edges
9. `GgmlType` - 68 edges
10. `Stream` - 67 edges

## Surprising Connections (you probably didn't know these)
- `Speculative decoding: stesso output, bit per bit` --references--> `lane_sum()`  [INFERRED]
  docs/bench/2026-12-17-sycl-splitk.it.md → crates/rustico-sycl/cpp/dequant.h
- `Speculative decoding: same output, bit for bit` --references--> `lane_sum()`  [INFERRED]
  docs/bench/2026-12-17-sycl-splitk.md → crates/rustico-sycl/cpp/dequant.h
- `P2 — Pausa dell'host a contesto lungo (~11 ms per token a 16k)` --references--> `rsycl_free()`  [INFERRED]
  docs/piano-prestazioni-b60.md → crates/rustico-sycl/cpp/rsycl.cpp
- `P4 — Righe corte: Q8_0 8192×256 (hc up), 1.6 ms per token` --references--> `splitk_ways()`  [INFERRED]
  docs/piano-prestazioni-b60.md → crates/rustico-sycl/cpp/rsycl.cpp
- `P3 — `output` (lm_head) Q6_K: 2.4 ms per token a 175 GB/s` --references--> `rsycl_matvec()`  [INFERRED]
  docs/piano-prestazioni-b60.md → crates/rustico-sycl/cpp/rsycl.cpp

## Import Cycles
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-cpu/src/backend.rs -> crates/rustico-cpu/src/lib.rs -> crates/rustico-cpu/src/backend.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/plan.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/threshold.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-sycl/src/kernels.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/kernels.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`
- 2-file cycle: `crates/rustico-cuda/src/kernels.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/kernels.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/stop.rs -> crates/rustico-engine/src/lib.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/sampler.rs -> crates/rustico-engine/src/lib.rs`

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

## Communities (228 total, 39 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.04
Nodes (37): attend_names(), ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, AttentionState, CudaBackend (+29 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.07
Nodes (85): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+77 more)

### Community 2 - "mount"
Cohesion: 0.05
Nodes (55): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, main(), ConfigError (+47 more)

### Community 3 - "scheduler/tests.rs"
Cohesion: 0.18
Nodes (36): a_request_with_images_starts_fresh_and_leaves_no_state_behind(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), finished_requests_feed_the_ngram_cache(), goes_back_to_the_prompt_checkpoint() (+28 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (3): Backend, DeviceReport, Heatmap

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.04
Nodes (18): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), PINNED_NOW, PINNED_PEAK (+10 more)

### Community 6 - "disk.rs"
Cohesion: 0.11
Nodes (23): block(), BlockFile, Counters, damaged_or_foreign_files_are_misses(), DiskCache, DiskStats, encode(), EXT (+15 more)

### Community 7 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.04
Nodes (74): M0 Setup, ricognizione e baseline, M1 GGUF loader, quantizzazioni, tokenizer, M2 Riferimento CPU (lento ma corretto), M3 Backend CUDA di base, M4 MoE offloading ibrido (CPU RAM + VRAM), M4 uscita: decode >= 35 tok/s @64k in <= 6 GB VRAM, D-003 Iperparametri solo da metadata GGUF, D-004 Quant di riferimento UD-Q4_K_M (poi superata da D-013) (+66 more)

### Community 8 - "GGML Types"
Cohesion: 0.09
Nodes (40): a_candidate_must_beat_the_noise_to_be_adopted(), Args, Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), chrono_stamp(), cmdline(), code_text() (+32 more)

### Community 9 - "quant.rs"
Cohesion: 0.08
Nodes (38): Blas, dequant(), dequant_view(), has_mmq(), has_mmvq(), is_supported(), matmul(), matmul_view() (+30 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.09
Nodes (12): QsaDims, Rope, bytes_f32(), f32_bytes(), other(), Result, SyclAttnState, SyclBackend (+4 more)

### Community 11 - "blocks.cu"
Cohesion: 0.08
Nodes (12): AttentionMark, EngramMark, batched_ops_equal_reference(), CpuBackend, fits(), shape(), view(), WeightError (+4 more)

### Community 12 - "threads.rs"
Cohesion: 0.06
Nodes (49): Active, CacheMetrics, Client, collect(), Event, Error, Logprobs, Started (+41 more)

### Community 13 - "rustico-sycl/src/lib.rs"
Cohesion: 0.06
Nodes (45): Call, Ctx, CTX, device_memory(), devices(), FLUSH_EVENTS, is_stub(), LONG_GAP_NS (+37 more)

### Community 14 - "GGUF Values"
Cohesion: 0.08
Nodes (25): budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), OPEN, Part (+17 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.05
Nodes (60): PCIe H2D 6.3 GB/s (~25% of Gen4 x16), IOMMU DMA-FQ, rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), CpuExperts AVX2 expert FFN kernels (Q8_K activations), CudaBackend, rustico-cuda build.rs (nvcc fatbin, NVRTC fallback), CudaOptions (kv_host, kv_cache_blocks, max_ctx) (+52 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.05
Nodes (50): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Contesto, Decisione proposta, Fasce hardware, Opzioni di stack (+42 more)

### Community 17 - "src/hw.rs"
Cohesion: 0.20
Nodes (16): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+8 more)

### Community 18 - "CPU Backend"
Cohesion: 0.06
Nodes (23): VkBackendError, Host, Vk, coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo (+15 more)

### Community 19 - "mmq.cu"
Cohesion: 0.14
Nodes (6): Result, Other, VkBuf, VkDeltaState, VkEngramState, VulkanBackend

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.10
Nodes (27): ApiError, auth(), cache_json(), cache_stats(), chat_completions(), completions(), config(), detokenize() (+19 more)

### Community 21 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.11
Nodes (21): AGENTS.md (agent instructions), APP.md (rustico specification), rustico serve server with dashboard, MILESTONES.md - Piano di sviluppo, M7 Speculative decoding (n-gram + MTP), Obiettivo O9: 40 tok/s decode @ 64k con MTP, PROMPT.md (session start prompt), Development (+13 more)

### Community 22 - "Sampler"
Cohesion: 0.08
Nodes (22): Value, Array, Bool, F32, F64, I16, I32, I64 (+14 more)

### Community 23 - "GgufHeader"
Cohesion: 0.08
Nodes (9): DEFAULT_ALIGNMENT, GgufFile, GgufHeader, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, TensorInfo (+1 more)

### Community 24 - "rustico-cuda/src/lib.rs"
Cohesion: 0.08
Nodes (23): AttentionWeights, SharedExpertWeights, CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size (+15 more)

### Community 25 - "GgmlType"
Cohesion: 0.05
Nodes (37): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+29 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.09
Nodes (21): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+13 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.09
Nodes (11): Candidate, error(), Health, Router, secs(), splitmix(), Target, Local (+3 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.05
Nodes (44): Decode @64k 39.97 tok/s (1.37x llama.cpp), GPU thermal throttling 1700 -> 900 MHz after ~45 s, Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style), Throttling termico GPU laptop (900 MHz) (+36 more)

### Community 29 - "warp_sum"
Cohesion: 0.08
Nodes (20): gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, shader_of() (+12 more)

### Community 30 - "rustico-sycl/src/backend.rs"
Cohesion: 0.14
Nodes (19): DeltaSnaps, DevMoe, EngramSnaps, GEMM_MIN_TOKENS, SNAP_POSITIONS, SyclAttention, SyclBackendError, Cpu (+11 more)

### Community 31 - "App Spec Overview"
Cohesion: 0.10
Nodes (46): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+38 more)

### Community 32 - "Forward"
Cohesion: 0.10
Nodes (9): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>, Work, Decode (+1 more)

### Community 33 - "rustico-quant/src/lib.rs"
Cohesion: 0.11
Nodes (37): bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs() (+29 more)

### Community 34 - "kernels/experts.rs"
Cohesion: 0.10
Nodes (3): ModelRunner<'_, 'm, B>, Checkpoint, State

### Community 35 - "disk.rs"
Cohesion: 0.08
Nodes (10): main(), state, buf, dir, seen, want, write_tensor(), cb_eval() (+2 more)

### Community 36 - "rustico-cuda/src/backend.rs"
Cohesion: 0.11
Nodes (7): GraphError, Backend, Usage, View, Model<'m, B>, MtpWs, Workspace

### Community 37 - "preprocess.rs"
Cohesion: 0.12
Nodes (30): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+22 more)

### Community 38 - "docs/bench/baseline-llamacpp.md"
Cohesion: 0.17
Nodes (11): Expert VRAM cache with LFU decay policy, rustico run on CPU Reference Graph, CPU Reference Graph (rustico_cpu::reference::model, f64 accumulation), set_threads (row-split matvec threading), Decode at 64k 39.97 tok/s with cooling (1.37x llama.cpp 29.11), llama.cpp --n-cpu-moe static layer cache (+23% at short ctx, +12% @64k), M4 exit criterion: >= 30 tok/s @ 64k on IQ3_XXS, Thermal protocol: Performance profile, 180 s cooldown, A/B alternation (+3 more)

### Community 39 - "avx512.rs"
Cohesion: 0.23
Nodes (17): apply_signs(), available(), detected(), dot_scaled(), iq1_m_512(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512() (+9 more)

### Community 40 - "GGUF Errors & Parsing"
Cohesion: 0.10
Nodes (15): HostOptions, Routed, Host, Vram, COPY_THREADS, CudaOptions, ExpertCache, ExpertPlacement (+7 more)

### Community 41 - "Golden Harness & Template"
Cohesion: 0.10
Nodes (18): KvBlockCache, Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), get_rows(), grid_rows() (+10 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.11
Nodes (19): a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED, Entry (+11 more)

### Community 43 - "Device"
Cohesion: 0.11
Nodes (15): global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer (+7 more)

### Community 44 - "ModelConfig"
Cohesion: 0.17
Nodes (29): available(), dot_fn(), dot_fn(), dot_fn(), DotFn, implementation(), matvec_rows(), supported() (+21 more)

### Community 45 - "GraphError"
Cohesion: 0.06
Nodes (32): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+24 more)

### Community 46 - "GgufModel"
Cohesion: 0.13
Nodes (30): DeltaNetViews, EngramViews, HcMixViews, MoeDims, MoeViews, MtpViews, QsaViews, SharedExpertViews (+22 more)

### Community 47 - "backend_ops.rs"
Cohesion: 0.13
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 48 - "QsaDims"
Cohesion: 0.07
Nodes (25): imrope_equals_neox_for_text_positions(), Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm(), rms_norm_groups(), rms_norm_groups_per_head() (+17 more)

### Community 49 - "rustico-model/src/tests.rs"
Cohesion: 0.32
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 50 - "Architecture & ADRs"
Cohesion: 0.16
Nodes (22): main(), main(), main(), main(), pick(), random_q8_0(), random_weights(), Rng (+14 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.12
Nodes (21): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+13 more)

### Community 52 - "scalar.rs"
Cohesion: 0.11
Nodes (4): ConfigError, Done, Scheduler<F>, top_logprobs()

### Community 53 - "AppState"
Cohesion: 0.16
Nodes (30): items(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+22 more)

### Community 54 - "steps"
Cohesion: 0.08
Nodes (35): Vision usage: describe and image_url data URLs, Trait Backend (CpuBackend / CudaBackend), M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti, MILESTONES.md - piano di sviluppo rustico, M10 Docker, packaging e release, M11 Preparazione multi-backend, M14 Tuning automatico per profilo (rustico tune), M14b Kernel CPU per gli esperti di UD-Q4_K_M (+27 more)

### Community 55 - "SyclBackend"
Cohesion: 0.07
Nodes (31): Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, Web dashboard and playground, Docker multi-stage CUDA image, Decode flow: GPU cached experts + CPU cold experts in parallel, N-gram speculative decoding (context/dynamic/static), Prefill expert streaming with double buffering, Router to upstream engines (llama.cpp, vLLM, Ollama), Cargo workspace crate layout (+23 more)

### Community 56 - "rustico-cuda/src/lib.rs"
Cohesion: 0.11
Nodes (17): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, float_repr_like_python(), generation_tags_become_noops() (+9 more)

### Community 57 - "Plan Results"
Cohesion: 0.12
Nodes (17): calibrate(), prefill_threshold(), sample_layers(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported (+9 more)

### Community 58 - "2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought"
Cohesion: 0.09
Nodes (17): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats, argmax(), check() (+9 more)

### Community 59 - "Cmd"
Cohesion: 0.16
Nodes (12): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), Guard, list(), Live, MAX_TEXT (+4 more)

### Community 60 - "reasoning.rs"
Cohesion: 0.09
Nodes (16): collect(), Kind, Chat, Completion, Piece, Done, Error, Probs (+8 more)

### Community 61 - "docs/GUIDA.md"
Cohesion: 0.07
Nodes (30): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike, Hardware tiers: iGPU, discrete Arc, data center, cudarc 0.19 (+22 more)

### Community 62 - "tune.rs"
Cohesion: 0.10
Nodes (13): ModelRunner<'a, 'm, B>, Layer, LayerState, Recurrent, Sparse, LOGIT_ROWS, Mixer, Recurrent (+5 more)

### Community 63 - "plan.rs"
Cohesion: 0.11
Nodes (30): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), budgets_parse_auto_as_no_limit(), buffers(), dims() (+22 more)

### Community 64 - "sys"
Cohesion: 0.18
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 65 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 66 - "State"
Cohesion: 0.10
Nodes (19): clip(), collapse(), collapse_and_ranges(), config(), fmt_dims(), GIB, md_cell(), MIB (+11 more)

### Community 67 - "instant"
Cohesion: 0.12
Nodes (15): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+7 more)

### Community 68 - "hc.rs"
Cohesion: 0.13
Nodes (14): HcDims, combine(), gated_mean(), HcMixWeights<'a>, init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean() (+6 more)

### Community 69 - "Template Reference Tools"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 70 - "bench_experts.rs"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 71 - "Unicode Flags"
Cohesion: 0.15
Nodes (19): MtpDims, HcMixWeights, Matrix, Layer, Mixer, Recurrent, Sparse, Model (+11 more)

### Community 72 - "RawCtx"
Cohesion: 0.21
Nodes (25): rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate(), rsycl_eg_mul() (+17 more)

### Community 73 - "Expert Sim Deps"
Cohesion: 0.06
Nodes (47): Open issue: prefill 3.1x slower than llama.cpp at 64k, Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Known limits, Prestazioni rimandate da M4 (AVX-512, MMQ, CUDA graphs, workspace), Gated DeltaNet chunked per prefill (D-022), M5 Paged KV cache con CUDA VMM (D-034), M5 Engine, API e contesti lunghi, M7 Speculative decoding (n-gram + MTP) (+39 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.05
Nodes (36): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench, RUSTICO_NVRTC runtime kernel compilation fallback, Test and validation: golden vs llama.cpp, greedy speculative identical (+28 more)

### Community 76 - "logs.rs"
Cohesion: 0.13
Nodes (36): hash_rows(), route(), select_positions(), WEIGHT_SUM_MIN, silu(), swiglu_ffn(), forward(), argmax() (+28 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.16
Nodes (16): advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb(), raw_snapshot() (+8 more)

### Community 78 - "Reference Run Bench"
Cohesion: 0.18
Nodes (21): rsycl_rec(), rsycl_ctx, gpus(), rsycl_alloc(), rsycl_ctx_free(), rsycl_ctx_new(), rsycl_device_count(), rsycl_device_mem() (+13 more)

### Community 79 - "pathbuf"
Cohesion: 0.13
Nodes (14): archs(), compile(), find_nvcc(), inline_includes(), main(), find_icpx(), gcc_install_dir(), main() (+6 more)

### Community 80 - "reference/engram.rs"
Cohesion: 0.17
Nodes (11): EngramParams, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState, EngramWeights, EngramWeights<'a>, forward_token(), gates() (+3 more)

### Community 81 - "inflight.rs"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.13
Nodes (14): Cmd, Bench, BenchExperts, Describe, Hw, Inspect, NgramBuild, Perplexity (+6 more)

### Community 83 - "hardware.rs"
Cohesion: 0.14
Nodes (24): device_memory(), an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, max_removes_the_budgets_and_grows_everything() (+16 more)

### Community 84 - "MemPool"
Cohesion: 0.11
Nodes (23): block_scan(), kvc_copy(), kvc_plan(), qsa_attend_combine(), qsa_scores(), qsa_select(), qsa_tile_blocks(), sel_key() (+15 more)

### Community 85 - "Decode Budget with Real Measurements"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 86 - "Fake"
Cohesion: 0.14
Nodes (6): Admission, CachePolicy, Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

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
Cohesion: 0.05
Nodes (61): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+53 more)

### Community 93 - "arc"
Cohesion: 0.14
Nodes (7): pinned_bytes(), check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 94 - "Sampler Reference Tool"
Cohesion: 0.15
Nodes (19): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetState, DeltaNetWeights (+11 more)

### Community 95 - "threads.rs"
Cohesion: 0.17
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 96 - "random_weights"
Cohesion: 0.12
Nodes (6): rms_norm_f32(), softmax_f32(), block_max(), block_sum(), vit_attention(), vit_layernorm()

### Community 97 - "serve.rs"
Cohesion: 0.20
Nodes (11): GgufWriter, PendingTensor, put_str(), put_value(), cfg(), layer_kinds_fall_back_to_interval(), no_engram_is_fine(), parses_toy_config() (+3 more)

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
Cohesion: 0.11
Nodes (20): Args, BATCH, run(), a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit() (+12 more)

### Community 102 - "Activation Dump Scripts"
Cohesion: 0.10
Nodes (15): Bigram, EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer (+7 more)

### Community 103 - "CUDA Basic Kernels Doc"
Cohesion: 0.21
Nodes (9): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+1 more)

### Community 104 - "Check Script"
Cohesion: 0.25
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 105 - "quant_kernels.rs"
Cohesion: 0.32
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.12
Nodes (23): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, parse_split_path(), split_err(), split_path(), split_u64(), bad_alignment_rejected() (+15 more)

### Community 107 - "Fake"
Cohesion: 0.14
Nodes (4): Fake, FakeError, FakeState, next_cyclic()

### Community 108 - "Expert Trace Build"
Cohesion: 0.22
Nodes (7): main(), post(), VramPeak, complete(), main(), complete(), main()

### Community 109 - "Sampler Ref Build"
Cohesion: 0.11
Nodes (10): split_qwen35(), split_covers_input(), Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE (+2 more)

### Community 110 - "Tokenizer Ref Build"
Cohesion: 0.31
Nodes (10): Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), Expert quant types per layer (IQ1_M..IQ3_S, Q4_K at MTP), GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits), GSQ-RCO-IQ3_XXS quant (experts IQ1_M..IQ3_S, imatrix), imatrix calibration (632 entries, 1000 chunks), Tokenizer gpt2 BPE pre qwen4, 248320 tokens (+2 more)

### Community 111 - "Correct Before Fast"
Cohesion: 0.09
Nodes (27): B60 in box Thunderbolt 3 (PCIe 3.0 x4), M16 Dashboard v2: log, playground interattivo, ispezione richieste, M16a Base: UI in web/ con moduli ES, incorporata con include_str! (ADR-006), M16b Log: buffer ad anello di stderr, SSE /api/logs/stream, M16c Playground interattivo: Invio invia, Stop, markdown, storico IndexedDB, M16d Richieste: tabella in corso con Annulla, cattura opzionale --capture-requests, M16e Config, slot, hardware: throttling e sensori Intel xe, refresh regolabile, M16f Rifinitura e prove (+19 more)

### Community 112 - "profile.rs"
Cohesion: 0.14
Nodes (19): ALL, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB, plan() (+11 more)

### Community 113 - "basic_kernels.rs"
Cohesion: 0.34
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 114 - "RouterConfig"
Cohesion: 0.15
Nodes (11): AliasCfg, ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings (+3 more)

### Community 115 - "Web Dashboard"
Cohesion: 0.12
Nodes (17): Engram n-gram embedding table (20B params), Tiered KV: VRAM / pinned RAM / disk, Long context objective 64k in VRAM, Paged and quantized KV cache (f16/q8_0/q4_0), Prefix/KV cache tiers L0 VRAM, L1 RAM, L2 disk, K/V rows in mapped pinned RAM (--kv-offload), Model split files: --split / RUSTICO_SPLIT / symlinks, Finding: Engram is llama.cpp ple, Q8_0 20.27 GiB in split 2 (+9 more)

### Community 116 - "prefix.rs"
Cohesion: 0.16
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 117 - "api.rs"
Cohesion: 0.12
Nodes (13): dn_conv(), dn_delta(), warp_sum(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione (+5 more)

### Community 118 - "ngram.rs"
Cohesion: 0.27
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 119 - "RouterConfig"
Cohesion: 0.14
Nodes (14): ConfigError, Invalid, Tensor, UnsupportedArch, EngramConfig, HyperConnConfig, IndexerConfig, LayerKind (+6 more)

### Community 120 - "quant.cu"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 121 - "rsycl.cpp"
Cohesion: 0.12
Nodes (17): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+9 more)

### Community 122 - "gemm.cpp"
Cohesion: 0.18
Nodes (8): gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort(), rsycl_ctx, main(), next_byte()

### Community 123 - "rustico"
Cohesion: 0.25
Nodes (4): Bpe, Symbol, TokenId, Tokenizer

### Community 124 - "rustico-sycl/src/kernels.rs"
Cohesion: 0.36
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 125 - "stop.rs"
Cohesion: 0.18
Nodes (19): Hardware, Auto, Desktop, Laptop, Max, Workstation, apply_hardware(), apply_profile() (+11 more)

### Community 126 - "ValueType"
Cohesion: 0.22
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 127 - ".qwen4exp"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 128 - "golden_sycl.rs"
Cohesion: 0.26
Nodes (12): argmax(), check(), LAYERS, layers(), model(), run(), SERIAL, snapshot_restore_matches_a_rerun() (+4 more)

### Community 129 - "expert-sim/src/main.rs"
Cohesion: 0.14
Nodes (8): DecayLfu, expert_bytes(), Lru, main(), Policy, run(), Static, Trace

### Community 130 - "scripts/build.sh"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 131 - "ValueType"
Cohesion: 0.11
Nodes (14): ValueType, Array, Bool, F32, F64, I16, I32, I64 (+6 more)

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 133 - "Fake"
Cohesion: 0.24
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 134 - "ADR-004 — Secondo backend: Vulkan prima, ROCm dopo"
Cohesion: 0.24
Nodes (6): cases(), matvec_matches_the_reference_for_every_type(), read_f32(), split_k_several_tokens_match_one_token_bit_for_bit(), tiled_products_match_the_reference_for_every_type(), upload_f32()

### Community 135 - "TokenType"
Cohesion: 0.16
Nodes (11): Fragment, Text, Token, TokenType, Byte, Control, Normal, Undefined (+3 more)

### Community 136 - "2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci"
Cohesion: 0.16
Nodes (14): CudaBackend, Expert Cache (VRAM), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, AVX-512 VNNI CPU kernels, AVX2 Q8_K Expert Kernels, Decode synchronization analysis, Hybrid MoE First Full-Model Run (+6 more)

### Community 137 - "docs/bench/2026-12-10-cpu-experts.md"
Cohesion: 0.18
Nodes (12): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, AVX2 kernels bit-identical to scalar, AVX-512 VNNI + VBMI lever, rustico bench-experts command, calibrate_threads, CPU expert kernels are compute-bound (~50% RAM bandwidth), Hugepages and software prefetch: no measurable effect (+4 more)

### Community 138 - "ADR-004 Second backend: Vulkan first, ROCm later"
Cohesion: 0.10
Nodes (21): Unreleased: Vulkan backend (M12), ADR-003 Chunked Gated DeltaNet for prefill, dn_delta_chunked_16_64 kernel, ADR-004 Second backend: Vulkan first, ROCm later, Backend trait audit, ROCm/HIP option, Vulkan spike (wgpu WGSL Q8_0 matvec), qsa_flash sparse attention prefill on tensor cores (+13 more)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.35
Nodes (8): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible()

### Community 140 - "context"
Cohesion: 0.11
Nodes (7): ChatArgs, CHATML, open(), Args, files_of(), run(), tokenizer_tag()

### Community 141 - "2026-12-10 — KV q4_0 e KV paginata"
Cohesion: 0.17
Nodes (6): Args, generate(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, run(), Utf8Stream

### Community 142 - "iq_buffer.rs"
Cohesion: 0.15
Nodes (9): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+1 more)

### Community 143 - "run.rs"
Cohesion: 0.24
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 144 - "Basic CUDA kernels (M3) bench"
Cohesion: 0.50
Nodes (5): CudaBackend truncated 4-layer model bench, Basic CUDA kernels (M3) bench, CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual), CUDA quantized matvec/matmul bench

### Community 145 - "O9 decode >= 40 tok/s @ 64k"
Cohesion: 0.16
Nodes (14): GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant, llama.cpp baseline 30.1 tok/s @64k (-ncmoe 34) (+6 more)

### Community 146 - "Split 1/2 tensor table (911 tensors)"
Cohesion: 0.24
Nodes (10): Shared expert FFN (512) with gate, Full attention tensors (attn_q/k/v/output, q/k norm) at layers 3,7,...,39,40, Indexer tensors (indexer.q_proj, k_proj, q_norm, k_norm), Output head tensors (output.weight Q6_K, output_hc_down/norm/up), Routed expert tensors (ffn_gate/up/down_exps, 256 experts, mixed IQ1_M..IQ3_S, Q4_K in blk.40), Router tensor ffn_gate_inp (2048x256 F32), Shared expert tensors (ffn_gate/up/down_shexp, ffn_gate_inp_shexp), Split 1/2 tensor table (911 tensors) (+2 more)

### Community 147 - "encoder.rs"
Cohesion: 0.32
Nodes (9): bf16(), enabled(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid() (+1 more)

### Community 148 - "VkDevice"
Cohesion: 0.17
Nodes (9): rsycl_ctx, ev, prof, q, stage, stage_head, stage_len, stage_wraps (+1 more)

### Community 150 - "MTP multi-token prediction layer"
Cohesion: 0.13
Nodes (16): Gated DeltaNet linear attention (30 layers), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks), MTP multi-token prediction layer, N-gram speculative (lookup) decoding, Qwen4-35B-A3B model (qwen4exp), Qwen Sparse Attention with indexer (10 layers, 2048 token budget), Speculative verify and rollback (KV truncation, recurrent states) (+8 more)

### Community 151 - "golden_vk.rs"
Cohesion: 0.38
Nodes (8): argmax(), check(), LAYERS, model(), run(), sparse_selection_on_vulkan_matches_cpu(), truncated(), truncated_model_on_vulkan_matches_cpu()

### Community 152 - "basic_kernels.rs"
Cohesion: 0.18
Nodes (11): Contesto da sapere prima di iniziare, Da non fare ora, Dopo la serie, P2 — Pausa dell'host a contesto lungo (~11 ms per token a 16k), P3 — `output` (lm_head) Q6_K: 2.4 ms per token a 175 GB/s, P4 — Righe corte: Q8_0 8192×256 (hc up), 1.6 ms per token, P6 — Matvec medi K-quant e IQ4_XS (12288×2048, 2048×4096), P7 — Usabilità e avvio (piccole, indipendenti) (+3 more)

### Community 153 - ".qwen4exp"
Cohesion: 0.18
Nodes (9): 1. Install oneAPI (Ubuntu / Pop!_OS 24.04), 2. Build and test, 3. Try the model (after the spike), 4. Notes from the first run on the B60 (2026-12-16), 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04), 2. Compilare e provare, 3. Provare il modello (dopo lo spike), Backend SYCL: installazione e prova (M13) (+1 more)

### Community 154 - "rustico-quant/src/tables.rs"
Cohesion: 0.20
Nodes (9): IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS (+1 more)

### Community 155 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Verdetto, Scratch allocations in decode, Verdict

### Community 156 - "Tokenizer"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, Correttezza, Lettura, Velocità, Reading, Speed

### Community 157 - "docs/bench/expert-access.md"
Cohesion: 0.28
Nodes (8): Byte Hit Rate metric, Byte hit rate metric (CPU time proportional to bytes), tools/expert-sim, tools/expert-trace, LRU Policy, LFU-decay vs LRU vs static policies, Bottleneck shifts to GPU fixed weights (~6 ms) and 40 syncs/token, Hit rate measured 78-84% raises ceiling to 68-83 tok/s

### Community 159 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.22
Nodes (8): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Unreleased: chat template/reasoning, vision, profiles, tune

### Community 160 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 162 - "quant_kernels.rs"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 163 - "paged.rs"
Cohesion: 0.28
Nodes (9): Decision D-004 (Engram on NVMe), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), GGUF split files (split.no/split.count/split.tensors.count), rustico-gguf parser, rustico inspect command, per_layer_token_embd.weight (128x160003584 Q8_0, 21.76 GB), Engram/PLE projection tensors at blk.1 (ple_key, ple_value, ple_conv1d, ple_norm_*), Split 2/2 tensor table (Engram) (+1 more)

### Community 165 - "rustico-server/src/vision.rs"
Cohesion: 0.43
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 167 - "ADR-006 — Dashboard v2: embedded files, log capture, request registry"
Cohesion: 0.25
Nodes (6): ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences, Decisions, ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste, Conseguenze, Decisioni

### Community 168 - "ngram_build.rs"
Cohesion: 0.29
Nodes (8): Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a), quant::matmul (dequant tiles + cuBLAS SGEMM)

### Community 169 - "HostBuffer"
Cohesion: 0.17
Nodes (6): scan(), HostBuffer, Pages, Huge, Small, read_bandwidth_range()

### Community 170 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 171 - "Hybrid MoE offloading (experts in RAM, hot experts in VRAM)"
Cohesion: 0.25
Nodes (8): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), llama.cpp / ggml (reference implementation), Prefill expert streaming to GPU with double buffering, rustico LLM inference engine, rustico-moe crate

### Community 172 - "Expert placement: routed experts in RAM, hot in VRAM cache"
Cohesion: 0.20
Nodes (11): Expert placement: routed experts in RAM, hot in VRAM cache, O1 hybrid MoE offloading, Indexer Raw Keys (only incomplete block kept), Plan validated vs measured VRAM (weights 2470.2 vs 2470.1 MiB), Plan on whole model IQ3_XXS: 1861.9 MiB expert cache (16.1%), Weight Arena for Resident Tensors, Pool rounding of resident weights wastes ~0.5 GiB, Single arena for resident weights raises expert cache 1.86 -> ~2.3 GiB (+3 more)

### Community 173 - "Pipeline"
Cohesion: 0.29
Nodes (6): Re-evaluating D-013 with real UD-Q4_K_M header, Decode Speed Levers (expert cache, sparse attention, CPU kernels, hugepages), O9 Target (>= 40 tok/s decode @ 64k), Weights read per token: 378 MB experts + 1914 MB VRAM, Experts read per decode token ~378 MB, Memory budget by tensor role (routed experts 11.70 GiB)

### Community 174 - "4. Primo avvio"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 175 - "vision_resize_check.py"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 176 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.33
Nodes (6): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte)

### Community 177 - "path"
Cohesion: 0.23
Nodes (8): fnv64(), tag_depends_on_every_part(), tag_of(), load(), MAGIC, round_trip_halves_counts_and_checks_the_tag(), save(), VERSION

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

### Community 182 - "rustico-cuda/src/hwbench.rs"
Cohesion: 0.33
Nodes (7): hw(), read_bandwidth(), best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport

### Community 184 - "Encoder visivo su GPU (M15 voce 3) — 2026-12-11"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 185 - "plan.rs"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati)

### Community 186 - "Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11"
Cohesion: 0.70
Nodes (4): fail(), ok(), build.sh script, warn()

### Community 188 - "decode"
Cohesion: 0.61
Nodes (4): decode(), read_slot(), Reader, Reader<'a>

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

### Community 209 - "instant"
Cohesion: 0.31
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 224 - ".new"
Cohesion: 0.38
Nodes (4): checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 226 - "rustico-cpu/src/hwbench.rs"
Cohesion: 0.60
Nodes (3): sum(), sum_avx2(), sum_scalar()

## Knowledge Gaps
- **452 isolated node(s):** `Auto`, `Laptop`, `Desktop`, `Workstation`, `Max` (+447 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1319 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **39 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60` connect `basic_kernels.rs` to `MemPool`, `Piano prestazioni decode SYCL B60`, `AppState`, `Prefill GPU Threshold`?**
  _High betweenness centrality (0.177) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Auto`, `Laptop`, `Desktop` to the rest of the system?**
  _452 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.043950959981494335 - nodes in this community are weakly interconnected._
- **Why does `Piano prestazioni decode SYCL B60` connect `Piano prestazioni decode SYCL B60` to `basic_kernels.rs`, `Correct Before Fast`?**
  _High betweenness centrality (0.175) - this node is a cross-community bridge._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.06529209621993128 - nodes in this community are weakly interconnected._
- **Why does `PROGRESS.md - stato di avanzamento rustico` connect `PROGRESS.md - stato di avanzamento rustico` to `Expert Sim Deps`, `Backend trait (no CUDA types outside rustico-cuda)`, `Model Spec Doc`, `Correct Before Fast`, `scheduler.rs`, `Piano prestazioni decode SYCL B60`, `Web Dashboard`, `O9 decode >= 40 tok/s @ 64k`, `steps`, `Scheduler Core`, `docs/GUIDA.md`?**
  _High betweenness centrality (0.169) - this node is a cross-community bridge._