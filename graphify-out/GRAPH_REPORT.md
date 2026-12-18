# Graph Report - piano-cuda  (2026-12-18)

## Corpus Check
- 377 files · ~534,355 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 87 file(s) not represented in the graph (top: .comp 52, .bin 17, (none) 7)

## Summary
- 5858 nodes · 13806 edges · 242 communities (200 shown, 42 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 670 edges (avg confidence: 0.82)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `657ee332`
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
- scalar.rs
- rustico-cuda/src/lib.rs
- GgmlType
- GGUF Tests & Splits
- rustico-sycl/src/lib.rs
- Scheduler Core
- warp_sum
- inspect.rs
- kernels/tests.rs
- Forward
- rustico-quant/src/lib.rs
- 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192
- act_dump.cpp
- GraphError
- preprocess.rs
- GridPart
- docs/bench/hw.md
- Guida pratica a rustico
- Client
- Scheduler Tests
- Device
- rustico-vulkan/src/lib.rs
- GraphError
- GgufModel
- backend_ops.rs
- convert_dflash.rs
- rustico-model/src/tests.rs
- Rng
- rustico-tokenizer/src/lib.rs
- scalar.rs
- blocks.cpp
- CachePolicy
- SyclBackend
- rustico-cuda/src/lib.rs
- Plan Results
- golden_full.rs
- Cmd
- reasoning.rs
- quant_kernels.rs
- api.rs
- plan.rs
- sys
- Guida pratica a rustico
- GgufWriter
- Device
- EngramParams
- Template Reference Tools
- bench_experts.rs
- Voci in ordine di priorità
- RawCtx
- Expert Sim Deps
- Backend trait (no CUDA types outside rustico-cuda)
- rustico-cuda/src/kernels.rs
- logs.rs
- Guida pratica a rustico
- rsycl.cpp
- reference/mod.rs
- gemm.cpp
- inflight.rs
- CUDA Pool Bench Doc
- hardware.rs
- MemPool
- Decode Budget with Real Measurements
- Expert placement: routed experts in RAM, hot in VRAM cache
- docs/budget-decode.md
- rustico-quant/src/lib.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- pathbuf
- advice.rs
- Piano prestazioni decode SYCL B60
- arc
- Sampler Reference Tool
- threads.rs
- random_weights
- 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- CHANGELOG
- MILESTONES.md - Piano di sviluppo
- rustico-tokenizer/src/tests.rs
- gpu.rs
- Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60
- First whole-model run with hybrid MoE
- Check Script
- State
- rustico-gguf/src/tests.rs
- rustico-gguf/src/lib.rs
- advice.rs
- Sampler Ref Build
- SYCL decode profile on B60 (2026-12-17)
- Correct Before Fast
- profile.rs
- Matrix
- RouterConfig
- GgufHeader
- ADR-004 Second backend: Vulkan first, ROCm later
- api.rs
- ngram.rs
- ModelConfig
- quant.cu
- Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09)
- 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download
- rustico-cuda/build.rs
- rustico-sycl/src/kernels.rs
- stop.rs
- ValueType
- .qwen4exp
- golden_sycl.rs
- .run_batch
- scripts/build.sh
- engram_stats.rs
- rustico-server/src/lib.rs
- Fake
- Tokenizer
- mmvq q8_1 + dp4a matvec bench
- docs/bench/2026-12-10-cpu-experts.md
- Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60
- 3. Da dove viene la velocità di B-Line
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- chatopts.rs
- 2026-12-17 — F1, step 1: multi-token matvec decodes each weight part once
- TensorInfo
- run.rs
- decode
- docs/bench/expert-access.md
- state
- encoder.rs
- rsycl_ctx
- ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`
- Qwen4-35B-A3B model (qwen4exp)
- SYCL split-K matvec on B60 (2026-12-17)
- Q6Part
- .qwen4exp
- CudaBackend Benchmark (truncated model full-GPU)
- 2026-12-16 — Decode workspace: what the pool costs per token
- Tokenizer
- golden_dequant.rs
- 2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K)
- 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB
- stop.rs
- rustico-cuda/tests/multi_seq.rs
- quant_kernels.rs
- .layer_step
- Analisi di B-Line (Xenithium) e confronto con `rustico`
- 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU
- Checkpoint
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- 2026-12-17-sycl-aot.md
- HostBuffer
- steps
- 2026-12-10 — mmvq (attivazioni q8_1 + `dp4a`) ed esperti raggruppati
- golden_vk.rs
- Q8Part
- 4. Primo avvio
- golden_sampler.rs
- 2026-12-10 — Primo run del modello intero con il MoE ibrido
- Checkpoint
- Golden logits CPU reference vs llama.cpp
- 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci
- Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11
- GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)
- 2026-12-09 — matvec quantizzato e matmul (dequant + SGEMM) su CUDA
- 2026-12-09-cuda-basic-kernels.it.md
- 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- ADR-005 — Stack Intel (piano futuro)
- 2026-12-09-cuda-pool.it.md
- Logits
- 2026-12-10 — KV q4_0 e KV paginata
- 2026-12-10 — Scheduler e server: decode con più sequenze
- Encoder visivo su GPU (M15 voce 3) — 2026-12-11
- Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11
- Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11
- SYCL backend: installation and testing (M13)
- 2026-12-10-prefix-cache.md
- Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09)
- QuantType
- rustico-sycl/src/backend.rs
- 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB
- .partition_special
- 2026-12-16 — Decode workspace: what the pool costs per token
- 2026-12-11-cpu-experts-q4km.md
- TensorInfo
- 2026-12-11-ctx-196k-q4km.md
- 2026-12-11-tune-coding-quick.md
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
- avx512.rs
- 2026-12-09-golden-logits.it.md
- 2026-12-09-perplexity.it.md
- block_scan
- 2026-12-09-quant-quality.it.md
- pathbuf
- instant
- h2f
- Cfg
- 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni
- 2026-12-09-reference-run.it.md
- logits/README.it.md
- Iq1mPart
- .mtp_block
- QTensor
- rustico-cuda/src/hwbench.rs
- LocalKind
- 2026-12-17-llamacpp-b60.md

## God Nodes (most connected - your core abstractions)
1. `PROGRESS.md - stato di avanzamento rustico` - 154 edges
2. `GgmlType` - 131 edges
3. `CudaBackend` - 112 edges
4. `DeviceBuf` - 103 edges
5. `WeightError` - 94 edges
6. `DeviceBuf` - 77 edges
7. `SyclBackend` - 76 edges
8. `QsaDims` - 72 edges
9. `VulkanBackend` - 70 edges
10. `PROGRESS.md - rustico status and session log` - 68 edges

## Surprising Connections (you probably didn't know these)
- `Stato misurato (commit `1bf5107`, OpenCL `--sycl 0`)` --references--> `qsa_select()`  [INFERRED]
  docs/piano-prestazioni-b60.md → crates/rustico-cuda/kernels/blocks.cu
- `Micro-benchmark (`quant_kernels::bench_quant_products`, 1 token, quantizzazione inclusa)` --references--> `swiglu_q8_1()`  [INFERRED]
  docs/bench/2026-12-10-mmvq.it.md → crates/rustico-cuda/kernels/mmvq.cu
- `Micro-benchmark` --references--> `lane_sum_n()`  [INFERRED]
  docs/bench/2026-12-17-sycl-q6k.it.md → crates/rustico-sycl/cpp/dequant.h
- `Micro-benchmark` --references--> `lane_sum_n()`  [INFERRED]
  docs/bench/2026-12-17-sycl-q6k.md → crates/rustico-sycl/cpp/dequant.h
- `Speculative decoding: same output, bit for bit` --references--> `lane_sum()`  [INFERRED]
  docs/bench/2026-12-17-sycl-splitk.md → crates/rustico-sycl/cpp/dequant.h

## Import Cycles
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-backend/src/lib.rs -> crates/rustico-backend/src/tensor.rs -> crates/rustico-backend/src/lib.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`
- 2-file cycle: `crates/rustico-cpu/src/backend.rs -> crates/rustico-cpu/src/lib.rs -> crates/rustico-cpu/src/backend.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/types.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-tokenizer/src/chat.rs -> crates/rustico-tokenizer/src/lib.rs -> crates/rustico-tokenizer/src/chat.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/media.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/media.rs`
- 2-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`
- 2-file cycle: `crates/rustico-vision/src/config.rs -> crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/config.rs`
- 2-file cycle: `crates/rustico-vision/src/encoder.rs -> crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/encoder.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`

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

## Communities (242 total, 42 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.05
Nodes (39): attend_names(), ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, AttentionState, AttentionWeights (+31 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.07
Nodes (85): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+77 more)

### Community 2 - "mount"
Cohesion: 0.05
Nodes (55): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, main(), ConfigError (+47 more)

### Community 3 - "scheduler/tests.rs"
Cohesion: 0.09
Nodes (40): a_request_with_images_starts_fresh_and_leaves_no_state_behind(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), Fake, FakeError (+32 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (5): Backend, EngramMark, HcDims, QsaDims, HcMixWeights<'a>

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.03
Nodes (32): HostBytes, Copied, HostBytes<'m>, Mapped, HostOptions, lock_range(), Routed, Host (+24 more)

### Community 6 - "disk.rs"
Cohesion: 0.10
Nodes (24): block(), BlockFile, Counters, damaged_or_foreign_files_are_misses(), DiskCache, encode(), EXT, FORMAT_VERSION (+16 more)

### Community 7 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.03
Nodes (117): MILESTONES.md - Piano di sviluppo, Trait Backend (CpuBackend / CudaBackend), M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti, MILESTONES.md - piano di sviluppo rustico, M0 Setup, ricognizione e baseline, M10 Docker, packaging e release, M11 Preparazione multi-backend, M14 Tuning automatico per profilo (rustico tune) (+109 more)

### Community 8 - "tune.rs"
Cohesion: 0.09
Nodes (40): a_candidate_must_beat_the_noise_to_be_adopted(), Args, Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), chrono_stamp(), cmdline(), code_text() (+32 more)

### Community 9 - "quant.rs"
Cohesion: 0.06
Nodes (63): Rope, Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), get_rows(), grid_rows() (+55 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.07
Nodes (27): bytes_f32(), DeltaSnaps, DevMoe, EngramSnaps, f32_bytes(), GEMM_MIN_TOKENS, other(), quant_type() (+19 more)

### Community 11 - "blocks.cu"
Cohesion: 0.09
Nodes (12): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, Matrix<'a>, WeightError, Missing (+4 more)

### Community 12 - "threads.rs"
Cohesion: 0.06
Nodes (40): PROMPT_BATCH, PROMPT_BATCH_VULKAN, ModelRunner, Active, CacheMetrics, collect(), Event, Error (+32 more)

### Community 13 - "rustico-sycl/src/lib.rs"
Cohesion: 0.04
Nodes (64): KeptQ8, SyclBackendError, Cpu, Other, Sycl, Call, Ctx, CTX (+56 more)

### Community 14 - "GGUF Values"
Cohesion: 0.08
Nodes (26): collect(), budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), OPEN (+18 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.05
Nodes (60): rustico-model crate, Block-level Backend ops (hc_mix, delta_net, sparse_attention, moe_ffn, engram, prepare_*), rustico_model::qwen4exp::Model<'m, B> production graph, PCIe H2D 6.3 GB/s (~25% of Gen4 x16), IOMMU DMA-FQ, rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), rustico_cpu::CpuBackend (+52 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.05
Nodes (51): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Contesto, Decisione proposta, Fasce hardware, Opzioni di stack (+43 more)

### Community 17 - "src/hw.rs"
Cohesion: 0.08
Nodes (27): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+19 more)

### Community 18 - "CPU Backend"
Cohesion: 0.10
Nodes (9): coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo, enumerate(), Inner, instance() (+1 more)

### Community 19 - "mmq.cu"
Cohesion: 0.13
Nodes (6): Result, VkAttnState, Other, VkBuf, VkDeltaState, VulkanBackend

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.13
Nodes (25): DetokenizeRequest, TokenizeRequest, ApiError, auth(), cache_json(), cache_stats(), chat_completions(), completions() (+17 more)

### Community 21 - "docs/GUIDA.md"
Cohesion: 0.05
Nodes (43): AGENTS.md (agent instructions), Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, APP.md (rustico specification), Docker multi-stage CUDA image, tools/expert-trace and tools/expert-sim, Online advice rules (7 rules, evidence thresholds), Install: make check/build, build.sh chooses CUDA/NVRTC/CPU, Common problems table (+35 more)

### Community 22 - "Sampler"
Cohesion: 0.05
Nodes (28): Value, Array, Bool, F32, F64, I16, I32, I64 (+20 more)

### Community 23 - "scalar.rs"
Cohesion: 0.10
Nodes (47): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+39 more)

### Community 24 - "rustico-cuda/src/lib.rs"
Cohesion: 0.08
Nodes (23): MoeWeights, SharedExpertWeights, CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size (+15 more)

### Community 25 - "GgmlType"
Cohesion: 0.04
Nodes (39): TYPES, GgmlType, BF16, F16, F32, F64, F8_E4M3, I16 (+31 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.10
Nodes (20): ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES, NgramCache (+12 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.07
Nodes (15): AliasCfg, Candidate, error(), Health, Router, secs(), splitmix(), Target (+7 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.06
Nodes (37): Decode @64k 39.97 tok/s (1.37x llama.cpp), GPU thermal throttling 1700 -> 900 MHz after ~45 s, Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Open issue: prefill 3.1x slower than llama.cpp at 64k, Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style) (+29 more)

### Community 29 - "warp_sum"
Cohesion: 0.10
Nodes (20): gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, shader_of() (+12 more)

### Community 30 - "inspect.rs"
Cohesion: 0.13
Nodes (20): clip(), collapse(), collapse_and_ranges(), config(), fmt_dims(), GIB, md_cell(), MIB (+12 more)

### Community 31 - "kernels/tests.rs"
Cohesion: 0.17
Nodes (30): available(), dot_fn(), available(), detected(), dot_fn(), dot_fn(), DotFn, implementation() (+22 more)

### Community 32 - "Forward"
Cohesion: 0.12
Nodes (6): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>

### Community 33 - "rustico-quant/src/lib.rs"
Cohesion: 0.06
Nodes (55): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+47 more)

### Community 34 - "2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192"
Cohesion: 0.17
Nodes (10): 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192, Changes, Checks, 2026-12-17 — F1 chiusa: esperti letti una volta per esperto, soglia del GEMM a 192, Modifiche, Obiettivo, Risultati, Verifiche (+2 more)

### Community 35 - "act_dump.cpp"
Cohesion: 0.08
Nodes (4): json, cb_eval(), ids(), main()

### Community 36 - "GraphError"
Cohesion: 0.14
Nodes (5): GraphError, Backend, Usage, View, Model<'m, B>

### Community 37 - "preprocess.rs"
Cohesion: 0.13
Nodes (30): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+22 more)

### Community 38 - "GridPart"
Cohesion: 0.13
Nodes (28): byte_of(), bytes_ne0(), g64hi(), g64lo(), GridPart, d, g, qb (+20 more)

### Community 39 - "docs/bench/hw.md"
Cohesion: 0.06
Nodes (39): Expert VRAM cache with LFU decay policy, GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant (+31 more)

### Community 40 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 41 - "Client"
Cohesion: 0.11
Nodes (14): Client, Job, Msg, Shutdown, Slot, Submit, SlotInfo, SlotOp (+6 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.11
Nodes (19): a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED, Entry (+11 more)

### Community 43 - "Device"
Cohesion: 0.16
Nodes (15): global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer (+7 more)

### Community 44 - "rustico-vulkan/src/lib.rs"
Cohesion: 0.13
Nodes (14): VkBackendError, Host, Vk, Result, spirv(), vk(), VkError, NoDevice (+6 more)

### Community 45 - "GraphError"
Cohesion: 0.12
Nodes (13): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+5 more)

### Community 46 - "GgufModel"
Cohesion: 0.07
Nodes (35): AttentionMark, DeviceReport, Heatmap, QTensor<'m>, ViewError, Missing, Shape, views_check_sizes_and_split_matrices() (+27 more)

### Community 47 - "backend_ops.rs"
Cohesion: 0.14
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 48 - "convert_dflash.rs"
Cohesion: 0.08
Nodes (31): a_folder_converts_to_a_gguf_with_the_same_values(), Args, config(), convert(), DflashConfig, Dir, folder(), int() (+23 more)

### Community 49 - "rustico-model/src/tests.rs"
Cohesion: 0.30
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 50 - "Rng"
Cohesion: 0.06
Nodes (62): is_stub(), a_kept_input_gives_the_same_bits(), cases(), f16_bits(), integer_dot(), matvec_bandwidth(), matvec_ids_matches_the_reference_for_every_type(), matvec_matches_the_reference_for_every_type() (+54 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.10
Nodes (23): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+15 more)

### Community 52 - "scalar.rs"
Cohesion: 0.14
Nodes (3): ConfigError, Done, Scheduler<F>

### Community 53 - "blocks.cpp"
Cohesion: 0.05
Nodes (77): items(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+69 more)

### Community 54 - "CachePolicy"
Cohesion: 0.15
Nodes (6): Admission, CachePolicy, Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 55 - "SyclBackend"
Cohesion: 0.08
Nodes (31): Web dashboard and playground, Engram n-gram embedding table (20B params), Decode flow: GPU cached experts + CPU cold experts in parallel, Tiered KV: VRAM / pinned RAM / disk, Long context objective 64k in VRAM, Paged and quantized KV cache (f16/q8_0/q4_0), Prefill expert streaming with double buffering, Prefix/KV cache tiers L0 VRAM, L1 RAM, L2 disk (+23 more)

### Community 56 - "rustico-cuda/src/lib.rs"
Cohesion: 0.11
Nodes (17): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, float_repr_like_python(), generation_tags_become_noops() (+9 more)

### Community 57 - "Plan Results"
Cohesion: 0.13
Nodes (16): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+8 more)

### Community 58 - "golden_full.rs"
Cohesion: 0.26
Nodes (6): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats

### Community 59 - "Cmd"
Cohesion: 0.13
Nodes (12): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), Guard, list(), Live, MAX_TEXT (+4 more)

### Community 60 - "reasoning.rs"
Cohesion: 0.10
Nodes (18): Timings, Usage, Kind, Chat, Completion, Piece, Done, Error (+10 more)

### Community 61 - "quant_kernels.rs"
Cohesion: 0.33
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 62 - "api.rs"
Cohesion: 0.16
Nodes (13): ChatRequest, CompletionRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text, Texts (+5 more)

### Community 63 - "plan.rs"
Cohesion: 0.11
Nodes (30): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), budgets_parse_auto_as_no_limit(), buffers(), dims() (+22 more)

### Community 64 - "sys"
Cohesion: 0.18
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 65 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 66 - "GgufWriter"
Cohesion: 0.23
Nodes (12): GgufWriter, ConfigError, Invalid, Tensor, UnsupportedArch, cfg(), layer_kinds_fall_back_to_interval(), no_engram_is_fine() (+4 more)

### Community 67 - "Device"
Cohesion: 0.04
Nodes (21): Device, DeviceInfo, LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes() (+13 more)

### Community 68 - "EngramParams"
Cohesion: 0.12
Nodes (15): EngramParams, hash_rows(), route(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState, EngramWeights (+7 more)

### Community 69 - "Template Reference Tools"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 70 - "bench_experts.rs"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 71 - "Voci in ordine di priorità"
Cohesion: 0.11
Nodes (17): C0 — Misura di partenza e costo della verifica (prerequisito, nessun codice), C1 — Prefill: pezzi più grandi e anello di upload dimensionato in byte, C2 — Prefill: quota della CPU per gli esperti con pochi token, C3 — Decode: una parte degli esperti mancanti sul PCIe invece che sulla CPU, C4 — Verifica a più token economica (prerequisito di C5 e C6), C5 — MTP su CUDA rivalutato, con soglia di confidenza, C6 — DFlash2 sul dispositivo CUDA, C7 — Cache degli esperti: profilo iniziale e scambi che non fanno aspettare (+9 more)

### Community 72 - "RawCtx"
Cohesion: 0.20
Nodes (27): ATTEND_SPLIT_TOKENS, rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+19 more)

### Community 73 - "Expert Sim Deps"
Cohesion: 0.06
Nodes (48): Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Prestazioni rimandate da M4 (AVX-512, MMQ, CUDA graphs, workspace), Gated DeltaNet chunked per prefill (D-022), M5 Paged KV cache con CUDA VMM (D-034), M5 Engine, API e contesti lunghi, M7 Speculative decoding (n-gram + MTP), M7 exit: speedup >= 15% and O9 with MTP (not reached), M5 Scheduler: slot, continuous batching, chunked prefill, priorita (+40 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.05
Nodes (37): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, End-of-session PROGRESS.md update (mandatory), RUSTICO_NVRTC runtime kernel compilation fallback, Test and validation: golden vs llama.cpp, greedy speculative identical, Working rules: one checklist item at a time, correct before fast, measure (+29 more)

### Community 75 - "rustico-cuda/src/kernels.rs"
Cohesion: 0.14
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 76 - "logs.rs"
Cohesion: 0.17
Nodes (36): combine(), gated_mean(), init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean(), norm_streams(), sigmoid() (+28 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.10
Nodes (18): AppState, router(), serve(), advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics() (+10 more)

### Community 78 - "rsycl.cpp"
Cohesion: 0.10
Nodes (42): rsycl_rec(), rsycl_ctx, gpus(), mgraph, mmvq(), mmvq_any(), mmvq_dispatch(), Mv (+34 more)

### Community 79 - "reference/mod.rs"
Cohesion: 0.11
Nodes (24): select_positions(), enabled(), imrope_equals_neox_for_text_positions(), matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm(), rms_norm_groups() (+16 more)

### Community 80 - "gemm.cpp"
Cohesion: 0.62
Nodes (5): gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort()

### Community 81 - "inflight.rs"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.10
Nodes (16): Cli, Cmd, Bench, BenchExperts, ConvertDflash, Describe, Hw, Inspect (+8 more)

### Community 83 - "hardware.rs"
Cohesion: 0.10
Nodes (30): device_memory(), an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, Hardware (+22 more)

### Community 84 - "MemPool"
Cohesion: 0.08
Nodes (33): qsa_attend_combine(), qsa_scores(), qsa_select(), sel_key(), 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`, Con raffreddamento: CPU in modalità performance, ventole al massimo, Confronto con llama.cpp nelle stesse condizioni, Correttezza (+25 more)

### Community 85 - "Decode Budget with Real Measurements"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 86 - "Expert placement: routed experts in RAM, hot in VRAM cache"
Cohesion: 0.13
Nodes (15): Expert placement: routed experts in RAM, hot in VRAM cache, O1 hybrid MoE offloading, Indexer Raw Keys (only incomplete block kept), 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`), Osservazioni, Piano sul modello intero (IQ3_XXS, 5.8 GiB, 64k, KV q8_0 come proiezione), Validazione contro la VRAM misurata, Plan validated vs measured VRAM (weights 2470.2 vs 2470.1 MiB) (+7 more)

### Community 87 - "docs/budget-decode.md"
Cohesion: 0.12
Nodes (15): Re-evaluating D-013 with real UD-Q4_K_M header, 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39), 2. Calibrazione su llama.cpp, 3. Proiezione per rustico @ 64k, 4. Conclusioni, 5. Aggiornamento: hit rate misurato (stesso giorno), 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M, Budget del decode con le misure reali (2026-12-09) (+7 more)

### Community 88 - "rustico-quant/src/lib.rs"
Cohesion: 0.08
Nodes (18): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn) (+10 more)

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.23
Nodes (7): Args, et(), Layer, Raw, rng(), run(), tensor()

### Community 90 - "pathbuf"
Cohesion: 0.19
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 91 - "advice.rs"
Cohesion: 0.15
Nodes (4): VkVector, Buffer, VkDevice, Pipeline

### Community 92 - "Piano prestazioni decode SYCL B60"
Cohesion: 0.15
Nodes (23): Da non fare ora: grafo SYCL del decode, XMX joint_matrix, Piano prestazioni decode SYCL B60, P1 Attenzione sparsa a contesto lungo, P2 Pausa host a contesto lungo, P3 output (lm_head) Q6_K, P4 Righe corte Q8_0 8192x256 (hc up), P5 Matvec esperti IQ con tabelle in memoria locale, P6 Matvec medi K-quant e IQ4_XS (+15 more)

### Community 93 - "arc"
Cohesion: 0.12
Nodes (10): CudaOptions, ExpertPlacement, Hybrid, Vram, check(), page_size(), PagedRows, PagedStats (+2 more)

### Community 94 - "Sampler Reference Tool"
Cohesion: 0.15
Nodes (17): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights, DeltaNetWeights<'a> (+9 more)

### Community 95 - "threads.rs"
Cohesion: 0.16
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 96 - "random_weights"
Cohesion: 0.11
Nodes (10): rms_norm_f32(), softmax_f32(), qsa_attend_impl(), qsa_attend_part_impl(), block_max(), block_sum(), warp_max(), warp_sum() (+2 more)

### Community 97 - "2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.12
Nodes (14): 1. Decode roofline (OpenCL, depth 0, 64 tokens), 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan), 2. Cost of verifying k tokens, 3. Client-side speed, Checks, 1. Roofline del decode (OpenCL, profondità 0, 64 token), 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line), 2. Costo della verifica di k token (+6 more)

### Community 98 - "CHANGELOG"
Cohesion: 0.12
Nodes (14): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog (+6 more)

### Community 99 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.11
Nodes (17): gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S (+9 more)

### Community 100 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.23
Nodes (10): split_qwen35(), bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), split_covers_input(), strs(), toy() (+2 more)

### Community 101 - "gpu.rs"
Cohesion: 0.11
Nodes (21): a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit(), device_need(), DeviceNeed, free_vram() (+13 more)

### Community 102 - "Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60"
Cohesion: 0.15
Nodes (13): Decisioni (prese il 2026-12-17), F0 — Misura comune e tetti (prerequisito, piccolo) — fatto 2026-12-17, F1 — Verifica multi-riga economica (sblocca lo speculative), F2 — Drafter a blocchi DFlash2 (la leva più grande, ×1,8–2,6 attesi), F3 — Kernel di decode per Xe2 (ESIMD + DPAS, fusioni), F4 — Campionamento e lm_head sul dispositivo, F5 — Grafo del passo su Level Zero (rivedere D-045), F6 — Prefill con XMX (obiettivo ≥ 3.000 tok/s) (+5 more)

### Community 103 - "First whole-model run with hybrid MoE"
Cohesion: 0.16
Nodes (14): CudaBackend, Expert Cache (VRAM), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, AVX-512 VNNI CPU kernels, AVX2 Q8_K Expert Kernels, Decode synchronization analysis, Hybrid MoE First Full-Model Run (+6 more)

### Community 104 - "Check Script"
Cohesion: 0.28
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.13
Nodes (23): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, parse_split_path(), split_err(), split_path(), split_u64(), bad_alignment_rejected() (+15 more)

### Community 107 - "rustico-gguf/src/lib.rs"
Cohesion: 0.19
Nodes (8): DEFAULT_ALIGNMENT, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, PendingTensor, put_str(), put_value()

### Community 108 - "advice.rs"
Cohesion: 0.06
Nodes (31): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+23 more)

### Community 109 - "Sampler Ref Build"
Cohesion: 0.13
Nodes (8): Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE, CATEGORY_RANGES, WHITESPACE

### Community 110 - "SYCL decode profile on B60 (2026-12-17)"
Cohesion: 0.18
Nodes (18): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+10 more)

### Community 111 - "Correct Before Fast"
Cohesion: 0.13
Nodes (20): M16 Dashboard v2: log, playground interattivo, ispezione richieste, M16a Base: UI in web/ con moduli ES, incorporata con include_str! (ADR-006), M16b Log: buffer ad anello di stderr, SSE /api/logs/stream, M16c Playground interattivo: Invio invia, Stop, markdown, storico IndexedDB, M16d Richieste: tabella in corso con Annulla, cattura opzionale --capture-requests, M16e Config, slot, hardware: throttling e sensori Intel xe, refresh regolabile, M16f Rifinitura e prove, ADR-006 Dashboard v2: tabella include_str!, cattura stderr, niente chiave negli URL (+12 more)

### Community 112 - "profile.rs"
Cohesion: 0.16
Nodes (20): ALL, Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB (+12 more)

### Community 113 - "Matrix"
Cohesion: 0.16
Nodes (17): MtpDims, HcMixWeights, Matrix, Layer, Mixer, Recurrent, Sparse, Model (+9 more)

### Community 114 - "RouterConfig"
Cohesion: 0.21
Nodes (7): ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings

### Community 116 - "ADR-004 Second backend: Vulkan first, ROCm later"
Cohesion: 0.12
Nodes (16): Unreleased: Vulkan backend (M12), ADR-003 Chunked Gated DeltaNet for prefill, dn_delta_chunked_16_64 kernel, ADR-004 Second backend: Vulkan first, ROCm later, Backend trait audit, ROCm/HIP option, Vulkan spike (wgpu WGSL Q8_0 matvec), qsa_flash sparse attention prefill on tensor cores (+8 more)

### Community 117 - "api.rs"
Cohesion: 0.08
Nodes (22): dn_conv(), dn_delta(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA) (+14 more)

### Community 118 - "ngram.rs"
Cohesion: 0.27
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 119 - "ModelConfig"
Cohesion: 0.19
Nodes (10): EngramConfig, HyperConnConfig, IndexerConfig, LayerKind, Recurrent, SparseAttention, ModelConfig, MoeConfig (+2 more)

### Community 120 - "quant.cu"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 121 - "Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09)"
Cohesion: 0.15
Nodes (12): Concentrazione degli accessi (per layer, media sui 40 layer), Conclusioni, Corpus (116 774 token), Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09), Hit rate in byte, Limiti, Metodo, Politiche (+4 more)

### Community 122 - "2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download"
Cohesion: 0.14
Nodes (12): 1. Graph of the decode step: measured, not adopted, 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download, 2. One q8_1 copy of a block's input, 3. Logits download, Checks, 1. Grafo del passo di decode: misurato, non adottato, 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente, 2. Una sola copia q8_1 dell'input di un blocco (+4 more)

### Community 123 - "rustico-cuda/build.rs"
Cohesion: 0.16
Nodes (14): archs(), compile(), find_nvcc(), inline_includes(), main(), find_icpx(), gcc_install_dir(), main() (+6 more)

### Community 124 - "rustico-sycl/src/kernels.rs"
Cohesion: 0.37
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 125 - "stop.rs"
Cohesion: 0.24
Nodes (14): cache_dir(), apply_hardware(), apply_profile(), Args, device_memory(), disk_tag(), engram_stats_file(), ENGRAM_STATS_ROWS (+6 more)

### Community 126 - "ValueType"
Cohesion: 0.20
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 127 - ".qwen4exp"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 128 - "golden_sycl.rs"
Cohesion: 0.28
Nodes (13): argmax(), check(), integer_matvec_keeps_the_perplexity(), LAYERS, layers(), model(), run(), SERIAL (+5 more)

### Community 129 - ".run_batch"
Cohesion: 0.22
Nodes (4): SpecCosts, Work, Decode, Prefill

### Community 130 - "scripts/build.sh"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 131 - "engram_stats.rs"
Cohesion: 0.29
Nodes (6): fnv64(), load(), MAGIC, round_trip_halves_counts_and_checks_the_tag(), save(), VERSION

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 133 - "Fake"
Cohesion: 0.26
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 134 - "Tokenizer"
Cohesion: 0.06
Nodes (30): Bigram, Bpe, EOG_TEXTS, Fragment, Text, Token, K_MERGES, K_MODEL (+22 more)

### Community 135 - "mmvq q8_1 + dp4a matvec bench"
Cohesion: 0.22
Nodes (10): CudaBackend truncated 4-layer model bench, Basic CUDA kernels (M3) bench, CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual), CUDA quantized matvec/matmul bench, Grouped expert kernels (mmvq_grouped, swiglu_q8_1), mmvq q8_1 + dp4a matvec bench, Multi-sequence batch, priorities, queue limit (+2 more)

### Community 136 - "docs/bench/2026-12-10-cpu-experts.md"
Cohesion: 0.18
Nodes (12): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, AVX2 kernels bit-identical to scalar, AVX-512 VNNI + VBMI lever, rustico bench-experts command, calibrate_threads, CPU expert kernels are compute-bound (~50% RAM bandwidth), Hugepages and software prefetch: no measurable effect (+4 more)

### Community 137 - "Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60"
Cohesion: 0.17
Nodes (12): Contesto da sapere prima di iniziare, Da non fare ora, Dopo la serie, P2 — Pausa dell'host a contesto lungo (~11 ms per token a 16k), P3 — `output` (lm_head) Q6_K: 2.4 ms per token a 175 GB/s, P4 — Righe corte: Q8_0 8192×256 (hc up), 1.6 ms per token, P6 — Matvec medi K-quant e IQ4_XS (12288×2048, 2048×4096), P7 — Usabilità e avvio (piccole, indipendenti) (+4 more)

### Community 138 - "3. Da dove viene la velocità di B-Line"
Cohesion: 0.18
Nodes (11): 3.10 Serving, 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6), 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe, 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto, 3.4 Hyper-connections fuse, 3.5 lm_head a due stadi e scelta sul dispositivo, 3.6 Grafi del passo (Level Zero), 3.7 Attenzione, KV e DeltaNet (+3 more)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.29
Nodes (9): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible() (+1 more)

### Community 141 - "2026-12-17 — F1, step 1: multi-token matvec decodes each weight part once"
Cohesion: 0.20
Nodes (8): 2026-12-17 — F1, step 1: multi-token matvec decodes each weight part once, Change, Checks, 2026-12-17 — F1, passo 1: il matvec multi-token decodifica ogni parte dei pesi una volta, Modifica, Risultati, Verifiche, Results

### Community 143 - "run.rs"
Cohesion: 0.22
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 144 - "decode"
Cohesion: 0.61
Nodes (4): decode(), read_slot(), Reader, Reader<'a>

### Community 145 - "docs/bench/expert-access.md"
Cohesion: 0.28
Nodes (8): Byte Hit Rate metric, Byte hit rate metric (CPU time proportional to bytes), tools/expert-sim, tools/expert-trace, LRU Policy, LFU-decay vs LRU vs static policies, Bottleneck shifts to GPU fixed weights (~6 ms) and 40 syncs/token, Hit rate measured 78-84% raises ceiling to 68-83 tok/s

### Community 146 - "state"
Cohesion: 0.20
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 147 - "encoder.rs"
Cohesion: 0.36
Nodes (8): bf16(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid(), q8_k()

### Community 148 - "rsycl_ctx"
Cohesion: 0.06
Nodes (30): rsycl_ctx, ev, exec, graph, keep_cols, keep_ready, keep_rows, keep_x (+22 more)

### Community 149 - "ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`"
Cohesion: 0.29
Nodes (7): hc_combine(), ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`, Alternative scartate, Conseguenze, Contesto, Decisione, Note di implementazione (2026-12-09)

### Community 150 - "Qwen4-35B-A3B model (qwen4exp)"
Cohesion: 0.05
Nodes (38): Project documents: APP, MILESTONES, PROGRESS, ADR, bench, Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet linear attention (30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks) (+30 more)

### Community 151 - "SYCL split-K matvec on B60 (2026-12-17)"
Cohesion: 0.20
Nodes (16): 2026-12-17 — SYCL split-K matvec on the B60: decode 39.6 → 47.2 tok/s, Speculative decoding bit-for-bit: one-token and multi-token matvec share decoder lane_sum_nt<1>, Correctness, Device busy time 24.3 -> 20.2 ms/token (wall 25.2 -> 21.2), SYCL split-K matvec on B60 (2026-12-17), Regressione Q8_0 8192x256 non diviso: 16.4 -> 19.8 us, Result, Speculative decoding: same output, bit for bit (+8 more)

### Community 152 - "Q6Part"
Cohesion: 0.11
Nodes (18): q6_k_dotp(), Q6Part, bq8, d, sc, uo, v, vec_dot_q6_k() (+10 more)

### Community 153 - ".qwen4exp"
Cohesion: 0.15
Nodes (11): 1. Install oneAPI (Ubuntu / Pop!_OS 24.04), 2. Build and test, 3. Try the model (after the spike), 4. Notes from the first run on the B60 (2026-12-16), 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04), 2. Compilare e provare, 3. Provare il modello (dopo lo spike), 5. Quale dispositivo, e il primo avvio (+3 more)

### Community 154 - "CudaBackend Benchmark (truncated model full-GPU)"
Cohesion: 0.29
Nodes (8): Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a), quant::matmul (dequant tiles + cuBLAS SGEMM)

### Community 155 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Verdetto, Scratch allocations in decode, Verdict

### Community 156 - "Tokenizer"
Cohesion: 0.20
Nodes (8): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, Correttezza, Lettura, Velocità, Reading, Speed

### Community 157 - "golden_dequant.rs"
Cohesion: 0.24
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 158 - "2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K)"
Cohesion: 0.25
Nodes (7): 2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K), Conclusioni, Decode con tutti gli esperti mancati (`rustico bench-experts`), Esperti in cache (stessi 8 esperti, layer 20 IQ3_S; misura il calcolo, non la RAM), Kernel su un thread, righe in cache (`cargo test -p rustico-cpu --release --lib kernel_throughput -- --ignored --nocapture`), Pagine: mmap del GGUF, copia con THP, copia con pagine da 4 KiB (run alternati), Thread (pinnati, un core fisico ciascuno, mmap)

### Community 159 - "2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB"
Cohesion: 0.25
Nodes (7): 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB, Come funziona, Correttezza, Micro-benchmark (`backend_ops::bench_sparse_attention_decode`), Piano di memoria (budget 6 GiB, `rustico inspect --kv-offload ram`), Problemi aperti, Risultati

### Community 160 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 161 - "rustico-cuda/tests/multi_seq.rs"
Cohesion: 0.52
Nodes (6): argmax(), check(), forward_multi_matches_single(), forward_multi_matches_single_cpu(), max_diff(), multi_case()

### Community 162 - "quant_kernels.rs"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 163 - ".layer_step"
Cohesion: 0.26
Nodes (6): LayerState, Recurrent, Sparse, Model<'a>, no_inject(), State

### Community 164 - "Analisi di B-Line (Xenithium) e confronto con `rustico`"
Cohesion: 0.29
Nodes (5): 1. Che cos'è, 2. Numeri pubblicati sulla B60 (1 scheda) e confronto, 4. Cosa ha già rustico e cosa manca, 5. Lezioni principali, Analisi di B-Line (Xenithium) e confronto con `rustico`

### Community 165 - "2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU"
Cohesion: 0.33
Nodes (5): 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU, Correttezza (stesso comando), Osservazioni, Tempo per op sui pesi reali, Velocità del modello troncato (4 layer + testa)

### Community 167 - "ADR-006 — Dashboard v2: embedded files, log capture, request registry"
Cohesion: 0.25
Nodes (6): ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences, Decisions, ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste, Conseguenze, Decisioni

### Community 169 - "HostBuffer"
Cohesion: 0.13
Nodes (11): hw(), scan(), HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range() (+3 more)

### Community 170 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 171 - "2026-12-10 — mmvq (attivazioni q8_1 + `dp4a`) ed esperti raggruppati"
Cohesion: 0.40
Nodes (4): 2026-12-10 — mmvq (attivazioni q8_1 + `dp4a`) ed esperti raggruppati, Correttezza, Micro-benchmark (`quant_kernels::bench_quant_products`, 1 token, quantizzazione inclusa), Modello intero (`rustico run`, 200 token, warm-up dalle statistiche, ctx 4096)

### Community 172 - "golden_vk.rs"
Cohesion: 0.44
Nodes (8): argmax(), check(), LAYERS, model(), run(), sparse_selection_on_vulkan_matches_cpu(), truncated(), truncated_model_on_vulkan_matches_cpu()

### Community 173 - "Q8Part"
Cohesion: 0.10
Nodes (19): mmvq_shape(), q8_0_pre(), Q8Part, d, iqs, w, vec_dot_q8_0(), 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s (+11 more)

### Community 174 - "4. Primo avvio"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 175 - "golden_sampler.rs"
Cohesion: 1.00
Nodes (3): logits(), p1(), sampler_matches_llama_cpp()

### Community 176 - "2026-12-10 — Primo run del modello intero con il MoE ibrido"
Cohesion: 0.50
Nodes (3): 2026-12-10 — Primo run del modello intero con il MoE ibrido, Conclusioni, Dove va il tempo (run 3, contatori di `CudaBackend::moe_profile`, ~53 ms per token)

### Community 177 - "Checkpoint"
Cohesion: 0.19
Nodes (5): Checkpoint, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 178 - "Golden logits CPU reference vs llama.cpp"
Cohesion: 0.33
Nodes (6): Golden logits CPU reference vs llama.cpp, Perplexity wikitext-2 vs llama.cpp, Quant quality vs UD-Q8_K_XL, CPU reference graph run, 04-chat golden prompt, Golden logits harness

### Community 179 - "2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci"
Cohesion: 0.17
Nodes (10): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`), Non fatto: CUDA graphs (+2 more)

### Community 180 - "Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11"
Cohesion: 0.17
Nodes (10): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11 (+2 more)

### Community 181 - "GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)"
Cohesion: 0.06
Nodes (56): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling) (+48 more)

### Community 184 - "2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale"
Cohesion: 0.20
Nodes (8): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori), Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 185 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.20
Nodes (8): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati), Prestazioni (`rustico run -n 128 --parallel N`, totale dei token generati)

### Community 186 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.05
Nodes (36): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze (+28 more)

### Community 188 - "Logits"
Cohesion: 0.29
Nodes (12): Logits, All, Last, None, Workspace, argmax(), diffs(), forward_multi_matches_single() (+4 more)

### Community 189 - "2026-12-10 — KV q4_0 e KV paginata"
Cohesion: 0.25
Nodes (6): 2026-12-10 — KV q4_0 e KV paginata, 2026-12-10 — KV q4_0 e KV paginata, KV paginata (default; `--no-paged-kv` per il vecchio comportamento), KV q4_0 (`--cache-type-k/v q4_0`), KV paginata (default; `--no-paged-kv` per il vecchio comportamento), KV q4_0 (`--cache-type-k/v q4_0`)

### Community 190 - "2026-12-10 — Scheduler e server: decode con più sequenze"
Cohesion: 0.25
Nodes (6): 2026-12-10 — Scheduler e server: decode con più sequenze, 2026-12-10 — Scheduler e server: decode con più sequenze, `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl), `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl)

### Community 191 - "Encoder visivo su GPU (M15 voce 3) — 2026-12-11"
Cohesion: 0.25
Nodes (6): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Tempi, Tempi

### Community 192 - "Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11"
Cohesion: 0.25
Nodes (6): Banda dei pesi (subgroup fissato a 32), Correttezza, Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11

### Community 193 - "Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11"
Cohesion: 0.25
Nodes (6): Correttezza, Correttezza, Ottimizzazione: letture a 32 bit (stessa sessione), Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11, Ottimizzazione: letture a 32 bit (stessa sessione), Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

### Community 195 - "2026-12-10-prefix-cache.md"
Cohesion: 0.33
Nodes (4): Disco (L2) e slot, stessa macchina, Disco (L2) e slot, stessa macchina, Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`, Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`

### Community 196 - "Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09)"
Cohesion: 0.14
Nodes (13): Baseline di riferimento per rustico (quant IQ3_XXS, senza MTP), Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09), Comandi (prima passata), Configurazione, Esperti in VRAM (`-t 8`, contesto vuoto, tg128, `-r 3`), Osservazioni, Prima passata (scartata: throttling termico), Profondità di contesto (esperti su CPU, `-t 8`, `-r 2`, run consecutivi: CPU calda) (+5 more)

### Community 209 - "2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s"
Cohesion: 0.17
Nodes (10): 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s, A fix: the q8_1 quantization on the device, Checks, Device time per call, 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s, Modello, Tempo del dispositivo per chiamata, Una correzione: la quantizzazione q8_1 sul dispositivo (+2 more)

### Community 224 - "avx512.rs"
Cohesion: 0.32
Nodes (14): apply_signs(), dot_scaled(), iq1_m_512(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512(), iq3_s_512(), iq3_xxs_512() (+6 more)

### Community 227 - "block_scan"
Cohesion: 0.14
Nodes (14): block_scan(), kvc_copy(), kvc_plan(), qsa_tile_blocks(), 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza (+6 more)

### Community 229 - "pathbuf"
Cohesion: 0.11
Nodes (15): Args, BATCH, run(), open(), Args, files_of(), run(), tokenizer_tag() (+7 more)

### Community 230 - "instant"
Cohesion: 0.31
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 231 - "h2f"
Cohesion: 0.09
Nodes (34): dp4a(), h2f(), iq1_m_dotp(), iq3_s_dotp(), iq3_xxs_dotp(), iq4_values(), iq4_xs_dotp(), iq4_xs_pre() (+26 more)

### Community 232 - "Cfg"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 233 - "2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni"
Cohesion: 0.33
Nodes (5): 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni, Costi di lancio e trasferimento (micro-benchmark, B60 via Thunderbolt 3), Profilo del decode con i timestamp del dispositivo, Prossimi passi (stime, da misurare), Risultato

### Community 236 - "Iq1mPart"
Cohesion: 0.29
Nodes (7): Iq1mPart, delta, dh, g, qb, sc0, sc1

### Community 237 - ".mtp_block"
Cohesion: 0.22
Nodes (4): LayerState, Recurrent, Sparse, MtpWs

### Community 239 - "QTensor"
Cohesion: 0.11
Nodes (17): DeltaNetViews, EngramViews, HcMixViews, MoeDims, MoeViews, MtpViews, QsaViews, SharedExpertViews (+9 more)

### Community 240 - "rustico-cuda/src/hwbench.rs"
Cohesion: 0.43
Nodes (5): best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport

### Community 241 - "LocalKind"
Cohesion: 0.50
Nodes (4): LocalKind, Chat, Completion, None

## Knowledge Gaps
- **505 isolated node(s):** `Shape`, `Auto`, `Laptop`, `Desktop`, `Workstation` (+500 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1614 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **42 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `plan_matches_measured_vram()` connect `Check Script` to `Expert placement: routed experts in RAM, hot in VRAM cache`?**
  _High betweenness centrality (0.195) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Shape`, `Auto`, `Laptop` to the rest of the system?**
  _505 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.04851258581235698 - nodes in this community are weakly interconnected._
- **Why does `Validazione contro la VRAM misurata` connect `Expert placement: routed experts in RAM, hot in VRAM cache` to `Check Script`?**
  _High betweenness centrality (0.195) - this node is a cross-community bridge._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.06529209621993128 - nodes in this community are weakly interconnected._
- **Should `mount` be split into smaller, more focused modules?**
  _Cohesion score 0.050940438871473356 - nodes in this community are weakly interconnected._