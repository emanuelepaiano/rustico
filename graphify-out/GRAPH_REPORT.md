# Graph Report - f2-dflash2-68f803  (2026-12-18)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 6387 nodes · 15204 edges · 282 communities (247 shown, 35 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 860 edges (avg confidence: 0.84)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `987d7818`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- VulkanBackend
- VulkanBackend
- SyclBackend
- Milestones & Bench Docs
- MMVQ & Quant Kernels
- PROGRESS.md - rustico status and session log
- PROGRESS.md - stato di avanzamento rustico
- disk.rs
- quant.rs
- router_tests.rs
- blocks.cu
- threads.rs
- rustico-sycl/src/lib.rs
- GGUF Values
- Model Spec Doc
- scheduler.rs
- PROGRESS.md — Stato di avanzamento di rustico
- CPU Backend
- mmq.cu
- CPU Golden Block Tests
- tune.rs
- Sampler
- ngram.rs
- rustico-cuda/src/lib.rs
- GgmlType
- GGUF Tests & Splits
- rustico-sycl/src/lib.rs
- Scheduler Core
- warp_sum
- docs/bench/2026-12-10-kv-64k.md
- EngramParams
- Forward
- instant
- backend_ops.rs
- disk.rs
- scheduler/tests.rs
- preprocess.rs
- prefix.rs
- reasoning.rs
- M4 MoE offloading ibrido (CPU RAM + VRAM)
- rustico-server/src/tests.rs
- Scheduler Tests
- Device
- json
- GraphError
- Sampler
- backend_ops.rs
- DeviceBuf
- rustico-model/src/tests.rs
- avx2.rs
- rustico-tokenizer/src/lib.rs
- scalar.rs
- AppState
- CHANGELOG
- SyclBackend
- rustico-cuda/src/lib.rs
- Plan Results
- qsa_select
- Cmd
- reasoning.rs
- 2026-12-10-mmvq.it.md
- tune.rs
- plan.rs
- sys
- Guida pratica a rustico
- Guida pratica a rustico
- reference/dflash.rs
- monitor.rs
- Template Reference Tools
- bench_experts.rs
- router_tests.rs
- RawCtx
- Expert Sim Deps
- Backend trait (no CUDA types outside rustico-cuda)
- rustico
- logs.rs
- Guida pratica a rustico
- mmq.cu
- convert_dflash.rs
- golden_full.rs
- inflight.rs
- CUDA Pool Bench Doc
- docs/bench/baseline-llamacpp.md
- MemPool
- Decode Budget with Real Measurements
- docs/bench/expert-access.md
- Prefill GPU Threshold
- rustico-quant/src/lib.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- pathbuf
- advice.rs
- respond
- arc
- Sampler Reference Tool
- threads.rs
- random_weights
- rustico-gguf/src/lib.rs
- rustico-quant/src/lib.rs
- MILESTONES.md - Piano di sviluppo
- docs/bench/hw.md
- inspect.rs
- Result
- CachePolicy
- Check Script
- expert-sim/src/main.rs
- rustico-gguf/src/tests.rs
- mmvq.cu
- paged.rs
- Sampler Ref Build
- Piano prestazioni B60
- Correct Before Fast
- Cmd
- ChatTemplate
- RouterConfig
- advice.rs
- api.rs
- api.rs
- ngram.rs
- M5 Engine, API e contesti lunghi
- quant.cu
- rsycl.cpp
- src/engram.rs
- threads.rs
- rustico-sycl/src/kernels.rs
- stop.rs
- ValueType
- .qwen4exp
- golden_sycl.rs
- quant_kernels.rs
- scripts/build.sh
- Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model
- rustico-server/src/lib.rs
- Fake
- Distribuzione accessi agli esperti e hit rate cache VRAM
- rustico-tokenizer/src/lib.rs
- ConfigError
- Baseline llama.cpp Qwen4-35B-A3B (2026-12-09)
- rustico-cuda/src/kernels.rs
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- ModelConfig
- Plan
- iq_buffer.rs
- run.rs
- tests/hw.rs
- 2026-12-16-sycl-vulkan-opt.it.md
- SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)
- encoder.rs
- rustico-cli
- 2026-12-10-flash-attention.it.md
- GgufFile
- .qwen4exp
- Workspace
- .qwen4exp
- 2026-12-10-decode-sync.it.md
- 2026-12-16 — Decode workspace: what the pool costs per token
- Tokenizer
- FakeTarget
- dequantize
- path
- stop.rs
- encoder.rs
- quant_kernels.rs
- THIRD_PARTY.md - Codice e dati di terze parti
- 2026-12-10-mmq.it.md
- Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL
- Checkpoint
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni
- Modello target: Qwen4-35B-A3B — dump GGUF
- bench.rs
- Media
- rustico-moe/src/lib.rs
- rustico-server/src/vision.rs
- 4. Primo avvio
- 2026-12-17-f2-dflash2-cpu.md
- 2026-12-17-f2-dflash2-cpu.it.md
- steps
- Golden logits CPU reference vs llama.cpp
- bench_experts.rs
- RouterConfig
- Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60
- VisionConfig
- RTX 3060 Laptop 6 GB (sm_86)
- 2026-12-11-speculative-ngram.it.md
- 2026-12-11-cpu-experts-q4km.it.md
- Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11
- 2026-12-16-sycl-model-b60.it.md
- Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60
- THIRD_PARTY.md
- golden_dequant.rs
- ggml_round.rs
- CHANGELOG.it.md
- .pass
- SYCL backend: installation and testing (M13)
- Tokenizer
- Misure hardware macchina di riferimento
- QuantType
- rustico-gguf/src/lib.rs
- rustico-sycl/src/backend.rs
- 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB
- rustico
- rustico
- .partition_special
- 2026-12-16 — Decode workspace: what the pool costs per token
- 2026-12-10-prefix-cache.it.md
- TensorInfo
- Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- rustico-quant/src/tables.rs
- VkDevice
- rustico-cli/build.rs
- golden_sampler.rs
- VramPeak
- VRAM only via memory planner respecting --vram-budget
- rustico tune coding quick
- Vulkan B60 Q8_0 matvec
- vulkan-spike
- No allocation in decode hot path
- VRAM only via memory planner respecting --vram-budget
- rustico tune coding quick
- Vision encoder on GPU (M15)
- Vulkan B60 Q8_0 matvec
- vulkan-spike
- ConfigError
- ADR-005 — Stack Intel (piano futuro)
- SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms
- gpus
- .from_bytes
- ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`
- Iq1mPart
- 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)
- Trace
- Cfg
- Iq4Part
- Q6Part
- Golden logits CPU reference vs llama.cpp
- 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione
- 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download
- 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente
- 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s
- Backend SYCL: installazione e prova (M13)
- dequant_ref.c
- Codice e dati di terze parti
- .partition_special
- 2026-12-11-tune-coding-quick.it.md
- 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192
- 2026-12-17 — SYCL Q6_K matvec with integer dot products on the B60: `output` 2.40 → 1.14 ms
- 2026-12-17 — Matvec Q6_K SYCL a prodotti interi sulla B60: `output` 2,40 → 1,14 ms
- 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s
- 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s
- SYCL backend: installation and testing (M13)
- .max_batch
- SyclBackendError
- Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11
- 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s
- 2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s
- build.sh script
- check.sh
- Entry<P, C>
- Workspace<B>
- CUDA memory pool bench
- Chunked Gated DeltaNet bench
- CPU expert kernels UD-Q4_K_M (M14b)
- Golden prompt 04-chat
- chat-template-ref/build.sh
- dequant-ref/build.sh
- expert-trace/build.sh
- sampler-ref/build.sh
- tokenizer-ref/build.sh
- rustico tune coding quick
- Vision encoder on GPU (M15)
- Vulkan B60 Q8_0 matvec
- vulkan-spike

## God Nodes (most connected - your core abstractions)
1. `PROGRESS.md - stato di avanzamento rustico` - 154 edges
2. `GgmlType` - 131 edges
3. `CudaBackend` - 112 edges
4. `DeviceBuf` - 103 edges
5. `WeightError` - 97 edges
6. `DeviceBuf` - 77 edges
7. `SyclBackend` - 76 edges
8. `QsaDims` - 72 edges
9. `GgufModel` - 71 edges
10. `VulkanBackend` - 70 edges

## Surprising Connections (you probably didn't know these)
- `Speculative decoding: stesso output, bit per bit` --references--> `lane_sum()`  [INFERRED]
  docs/bench/2026-12-17-sycl-splitk.it.md → crates/rustico-sycl/cpp/dequant.h
- `Speculative decoding: same output, bit for bit` --references--> `lane_sum()`  [INFERRED]
  docs/bench/2026-12-17-sycl-splitk.md → crates/rustico-sycl/cpp/dequant.h
- `Micro-benchmark` --references--> `lane_sum_n()`  [INFERRED]
  docs/bench/2026-12-17-sycl-q6k.it.md → crates/rustico-sycl/cpp/dequant.h
- `Micro-benchmark` --references--> `lane_sum_n()`  [INFERRED]
  docs/bench/2026-12-17-sycl-q6k.md → crates/rustico-sycl/cpp/dequant.h
- `Micro-benchmark (`quant_kernels::bench_quant_products`, 1 token, quantizzazione inclusa)` --references--> `swiglu_q8_1()`  [INFERRED]
  docs/bench/2026-12-10-mmvq.it.md → crates/rustico-cuda/kernels/mmvq.cu

## Import Cycles
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-cpu/src/backend.rs -> crates/rustico-cpu/src/lib.rs -> crates/rustico-cpu/src/backend.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-backend/src/lib.rs -> crates/rustico-backend/src/tensor.rs -> crates/rustico-backend/src/lib.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/types.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/plan.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/threshold.rs -> crates/rustico-moe/src/lib.rs`
- 2-file cycle: `crates/rustico-moe/src/cache.rs -> crates/rustico-moe/src/lib.rs -> crates/rustico-moe/src/cache.rs`
- 2-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`

## Hyperedges (group relationships)
- **Dashboard v2 / M16 sessions (web UI, logs, slots, sensors, refresh, shutdown)** — milestones_m16, progress_s_2026_12_16_dashv2, progress_s_2026_12_16_slots, progress_s_2026_12_16_sensors, progress_s_2026_12_17_refresh, progress_s_2026_12_17_shutdown [EXTRACTED 0.95]
- **APP.md section 3 vs real GGUF discoveries** — docs_model_qwen4_35b_a3b_app_md_section3, docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_mtp_nextn_layer, docs_model_qwen4_35b_a3b_attention_layer_layout, docs_model_qwen4_35b_a3b_deltanet, docs_model_qwen4_35b_a3b_hyper_connections, docs_model_qwen4_35b_a3b_indexer, docs_model_qwen4_35b_a3b_rope_sections [EXTRACTED 1.00]
- **B60 performance plan steps P1-P7 (qsa, Q6_K, Q8_0 rows, IQ experts, K-quants, AOT, graph)** — docs_bench_2026_12_17_sycl_qsa_doc, docs_bench_2026_12_17_sycl_q6k_doc, docs_bench_2026_12_17_sycl_q8_rows_doc, docs_bench_2026_12_17_sycl_iq_experts_doc, docs_bench_2026_12_17_sycl_kquants_doc, docs_bench_2026_12_17_sycl_aot_doc, docs_bench_2026_12_17_sycl_graph_probe_doc [EXTRACTED 1.00]
- **B60 SYCL decode performance series (profile, split-K, plan)** — docs_bench_2026_12_17_sycl_decode_profile_doc, docs_bench_2026_12_17_sycl_splitk_doc, docs_piano_prestazioni_b60_doc, progress_s_2026_12_17_profile, progress_s_2026_12_17_splitk [EXTRACTED 1.00]
- **B-Line parity plan phases F0-F7** — docs_piano_b_line_f0, docs_piano_b_line_f1, milestones_f2_dflash2_drafter, docs_piano_b_line_f3, docs_piano_b_line_f4, docs_piano_b_line_f5, docs_piano_b_line_f6, docs_piano_b_line_f7 [EXTRACTED 1.00]
- **Backend trait implementations (CPU reference, CUDA, block ops)** — app_backend_trait, docs_adr_adr_002_backend_trait_block_level_ops, app_rustico_cpu, app_rustico_cuda [EXTRACTED 1.00]
- **Expert VRAM cache policies compared** — docs_bench_expert_access_it_lfu_decay_policy, docs_bench_expert_access_it_lru_policy, docs_bench_expert_access_it_static_expert_cache, docs_bench_baseline_llamacpp_it_n_cpu_moe [EXTRACTED 1.00]
- **Golden logits prompt corpus (it, en, code, chat, numbers, multilingual, eos boundaries)** — tests_golden_logits_prompts_01_it_prosa_prompt, tests_golden_logits_prompts_02_en_prose_prompt, tests_golden_logits_prompts_03_rust_code_prompt, tests_golden_logits_prompts_05_numbers_prompt, tests_golden_logits_prompts_06_multilingual_prompt, tests_golden_logits_prompts_07_eos_boundaries_prompt, tests_golden_logits_readme_golden_logits_harness [EXTRACTED 1.00]
- **Intel stack: Vulkan and SYCL on Arc B60 evolution** — docs_adr_adr_005_intel_stack_vulkan_then_sycl_decision, docs_bench_2026_12_16_sycl_vulkan_opt_sycl_pp512_468_tg_39_7, docs_bench_2026_12_16_sycl_vulkan_opt_vulkan_pp512_267_tg_29_5, progress_d_043 [EXTRACTED 1.00]
- **KV a livelli per contesti oltre 64k** — docs_bench_2026_12_10_kv_ram_kv_offload, docs_bench_2026_12_10_kv_ram_alloc_mapped, docs_bench_2026_12_10_kv_ram_prefill_window, docs_bench_2026_12_10_kv_ram_kv_block_cache, docs_bench_2026_12_10_kv_ram_pool_reserve [EXTRACTED 1.00]
- **Implementazioni del trait Backend** — progress_backend_trait, progress_cpu_backend, progress_cuda_backend, progress_sycl_backend, progress_vulkan_backend [EXTRACTED 1.00]
- **Hybrid MoE offload (VRAM cache + CPU experts)** — progress_hybrid_moe, progress_cache_policy, progress_cpu_experts, progress_thread_pool, progress_memory_planner, progress_d_002 [EXTRACTED 1.00]
- **Long-context KV in RAM pipeline** — progress_kv_offload, progress_mapped_host, progress_kv_block_cache, progress_memory_planner, progress_d_030 [EXTRACTED 1.00]
- **Blocchi dell'architettura qwen4exp** — progress_qsa, progress_deltanet, progress_engram, progress_hyper_connections, progress_hybrid_moe [EXTRACTED 1.00]
- **M2 CPU reference blocks composing the qwen4exp graph** — progress_reference_model, progress_deltanet_reference, progress_qsa_reference, progress_hc_reference, progress_engram_reference, progress_moe_reference, progress_mtp_reference [EXTRACTED 1.00]
- **Qwen4exp architecture blocks** — app_qwen4_35b_a3b, app_gated_deltanet, app_qwen_sparse_attention, app_indexer, app_engram, app_hyper_connections, app_mtp [EXTRACTED 1.00]
- **Speculative decoding negative result chain** — docs_bench_2026_12_11_speculative_ngram_verification_cost_149ms_vs_26ms, docs_bench_2026_12_11_speculative_ngram_mtp_break_even_98, progress_d_040, docs_bench_2026_12_11_speculative_ngram_cost_model_speccosts [EXTRACTED 1.00]
- **Correctness validation vs llama.cpp (logits, perplexity, quant KL)** — docs_bench_2026_12_09_golden_logits_golden_logits_harness, docs_bench_2026_12_09_perplexity_perplexity_eval, docs_bench_2026_12_09_golden_logits_kl_divergence, docs_bench_2026_12_09_quant_quality_doc [INFERRED 0.75]
- **GPU decode optimization backlog (mmvq, kernel fusion, CUDA graphs/sync)** — docs_bench_2026_12_09_cuda_quant_matvec_mmvq, docs_bench_2026_12_09_cuda_basic_kernels_kernel_fusion, docs_bench_2026_12_09_cuda_backend_decode_bottlenecks, docs_budget_decode_levers [INFERRED 0.75]
- **Intel B60 backends: Vulkan vs SYCL** — docs_bench_2026_12_11_vulkan_model_b60_vulkan_model, docs_bench_2026_12_16_sycl_model_b60_sycl_model, docs_sycl_setup_sycl_setup_guide, docs_adr_adr_004_second_backend_adr_004 [INFERRED 0.85]
- **MoE expert-slot grouping on B60 (moe_sort, tiled GEMM, MV_SORTED)** — docs_bench_2026_12_16_sycl_vulkan_opt_it_moe_sort, docs_bench_2026_12_16_sycl_vulkan_opt_it_sycl_tiled_gemm, docs_bench_2026_12_11_vulkan_model_b60_it_vulkan_tiled_gemm, docs_bench_2026_12_17_f1_verify_mv_sorted [INFERRED 0.85]
- **Correctness validation against llama.cpp** — docs_bench_2026_12_09_golden_logits_golden_logits, docs_bench_2026_12_09_perplexity_perplexity, docs_bench_2026_12_09_quant_quality_quant_quality [INFERRED 0.85]
- **CUDA decode speedup chain (mmvq, grouped experts, no event tracking)** — docs_bench_2026_12_10_hybrid_moe_hybrid_moe, docs_bench_2026_12_10_mmvq_mmvq, docs_bench_2026_12_10_mmvq_grouped_experts, docs_bench_2026_12_10_decode_sync_decode_sync [INFERRED 0.85]
- **Dashboard v2 components** — docs_adr_adr_006_dashboard_assets_and_logs_embedded_assets, docs_adr_adr_006_dashboard_assets_and_logs_stderr_tee, docs_adr_adr_006_dashboard_assets_and_logs_request_registry, web_index_html_dashboard_shell [INFERRED 0.85]
- **DFlash2 drafter integration in rustico** — third_party_convert_dflash, third_party_dflash2_cpu_reference, third_party_feature_tap_enable_taps, third_party_radixark_dflash2_weights, third_party_b_line_xenithium, milestones_f2_dflash2_drafter [INFERRED 0.85]
- **Engram/PLE pipeline: split-2 hash table + layer-1 projections** — docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_tensors_ple_projection_tensors, docs_model_qwen4_35b_a3b_tensors_per_layer_token_embd, docs_model_qwen4_35b_a3b_gguf_split_files, docs_model_qwen4_35b_a3b_decision_d004 [INFERRED 0.85]
- **Hybrid expert placement: VRAM LFU cache + CPU AVX2 experts under budget** — docs_bench_2026_12_10_hybrid_moe_hybrid_moe, docs_bench_2026_12_09_memory_plan_expert_cache, docs_bench_expert_access_lfu_decay, docs_bench_2026_12_10_cpu_experts_avx2_expert_kernels, docs_bench_2026_12_09_memory_plan_memory_plan [INFERRED 0.85]
- **Golden truncated-model checks vs CpuBackend** — docs_bench_2026_12_11_vulkan_model_b60_it_golden_vk, docs_bench_2026_12_16_sycl_model_b60_it_golden_sycl, docs_bench_2026_12_16_sycl_model_b60_it_sycl_is_deterministic [INFERRED 0.85]
- **Golden validation vs llama.cpp** — docs_bench_2026_12_09_golden_logits_it_golden_logits_harness, docs_bench_2026_12_10_kv_64k_it_golden_full, docs_bench_2026_12_09_cuda_backend_it_golden_gpu_test, docs_bench_2026_12_10_kv_64k_it_d_017_criteria, docs_bench_2026_12_09_golden_logits_it_golden_prompt_corpus [INFERRED 0.85]
- **Hybrid MoE decode: GPU router, cached experts on GPU, cold experts on CPU** — app_expert_placement, app_expert_cache_lfu_decay, app_hybrid_decode_flow, docs_bench_2026_12_10_cpu_experts_compute_bound_cpu_kernels [INFERRED 0.85]
- **Long-context KV memory stack** — docs_bench_2026_12_10_kv_64k_it_quantized_kv_cache, docs_bench_2026_12_10_kv_q4_paged_it_kv_q4_0, docs_bench_2026_12_10_kv_q4_paged_it_paged_kv, docs_bench_2026_12_10_kv_ram_it_kv_offload, docs_bench_2026_12_10_kv_ram_it_kv_block_cache [INFERRED 0.85]
- **Ottimizzazioni decode che portano M4 a 64k in 6 GB** — docs_bench_2026_12_10_kv_64k_kv_cache_q8_0, docs_bench_2026_12_10_kv_64k_qsa_select, docs_bench_2026_12_10_kv_64k_flash_decoding, docs_bench_2026_12_10_mmvq_mmvq_kernel, docs_bench_2026_12_10_mmvq_grouped_experts, docs_bench_2026_12_10_mmvq_disable_event_tracking [INFERRED 0.85]
- **Speculative decoding: drafter, verifica e rollback** — progress_ngram_drafter, progress_mtp_drafter, progress_dflash2_drafter, progress_spec_snapshots, progress_scheduler, progress_d_040 [INFERRED 0.85]
- **Quantized GPU product kernels (matvec, mmvq, MMQ)** — docs_bench_2026_12_09_cuda_quant_matvec_it_quant_cu, docs_bench_2026_12_10_mmvq_it_mmvq_cu, docs_bench_2026_12_10_mmq_it_mmq_cu, docs_bench_2026_12_09_cuda_quant_matvec_it_dequant_sgemm [INFERRED 0.85]
- **Per-layer block components of qwen4exp (mixer + hyper-connections + MoE FFN)** — docs_model_qwen4_35b_a3b_tensors_deltanet_tensors, docs_model_qwen4_35b_a3b_tensors_full_attention_tensors, docs_model_qwen4_35b_a3b_tensors_indexer_tensors, docs_model_qwen4_35b_a3b_tensors_hyper_connection_tensors, docs_model_qwen4_35b_a3b_tensors_router_tensor, docs_model_qwen4_35b_a3b_tensors_routed_expert_tensors, docs_model_qwen4_35b_a3b_tensors_shared_expert_tensors [INFERRED 0.85]
- **Backends behind the Backend trait** — docs_adr_adr_002_backend_trait_it_backend_trait, docs_adr_adr_002_backend_trait_it_cpubackend, docs_adr_adr_004_second_backend_it_vulkan_backend, docs_adr_adr_005_intel_stack_it_sycl_oneapi_backend, docs_adr_adr_004_second_backend_it_rocm_hip_later [INFERRED 0.85]
- **Speculative decoding drafters (n-gram, MTP, DFlash 2) with greedy identity** — docs_bench_2026_12_11_speculative_ngram_it_ngram_drafter, docs_bench_2026_12_11_speculative_ngram_it_mtp_drafter, docs_bench_2026_12_17_f2_dflash2_cpu_dflash2_drafter, docs_bench_2026_12_11_speculative_ngram_it_speccosts, docs_bench_2026_12_11_speculative_ngram_it_rollback [INFERRED 0.85]
- **SYCL integer-dot matvec family (q8_1 activations, shape-only rule)** — docs_bench_2026_12_17_sycl_q6k_mmvq_integer_dot_matvec, docs_bench_2026_12_17_sycl_q8_rows_mmvq_template, docs_bench_2026_12_17_sycl_iq_experts_rsycl_mmvq_ids, docs_bench_2026_12_17_sycl_q6k_vec_dot_q6_k, docs_bench_2026_12_17_sycl_q8_rows_vec_dot_q8_0, docs_bench_2026_12_17_sycl_iq_experts_vec_dot_iq_types, docs_bench_2026_12_17_sycl_q6k_quantize_q8_1, docs_bench_2026_12_17_sycl_kquants_mmvq_types [INFERRED 0.85]
- **Speculative identity chain on SYCL (rollback snapshots, shared decoder, bit-exact multi-token)** — progress_d_044, progress_specsycl, docs_bench_2026_12_17_sycl_splitk_bitexact [INFERRED 0.85]
- **Tokenizer golden fixtures vs llama.cpp** — tests_golden_tokenizer_expected_expected_token_ids, tests_golden_tokenizer_attrs_token_attributes, tests_golden_tokenizer_expected_special_token_parsing [INFERRED 0.95]

## Communities (282 total, 35 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.05
Nodes (23): attend_names(), AttentionState, AttentionWeights, CudaBackend, DeltaNetState, DeltaNetWeights, EngramState, EngramWeights (+15 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.07
Nodes (85): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+77 more)

### Community 2 - "VulkanBackend"
Cohesion: 0.07
Nodes (28): gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, Result (+20 more)

### Community 3 - "SyclBackend"
Cohesion: 0.07
Nodes (27): bytes_f32(), DeltaSnaps, DevMoe, EngramSnaps, f32_bytes(), GEMM_MIN_TOKENS, other(), quant_type() (+19 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.04
Nodes (56): open(), report(), Active, CacheMetrics, Client, collect(), Event, Error (+48 more)

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.04
Nodes (90): Vision usage: describe and image_url data URLs, UD-Q4_K_M quant, Trait Backend (CpuBackend / CudaBackend), M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti, MILESTONES.md - piano di sviluppo rustico, M0 Setup, ricognizione e baseline, M10 Docker, packaging e release, M11 Preparazione multi-backend (+82 more)

### Community 6 - "PROGRESS.md - rustico status and session log"
Cohesion: 0.05
Nodes (78): rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), rustico_cpu::CpuBackend, CpuExperts AVX2 expert FFN kernels (Q8_K activations), CudaBackend, rustico-cuda build.rs (nvcc fatbin, NVRTC fallback), CudaOptions (kv_host, kv_cache_blocks, max_ctx) (+70 more)

### Community 7 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.05
Nodes (9): AttentionMark, Backend, DeviceReport, EngramMark, Heatmap, HcDims, QsaDims, HcMixWeights<'a> (+1 more)

### Community 8 - "disk.rs"
Cohesion: 0.05
Nodes (50): archs(), compile(), find_nvcc(), inline_includes(), main(), Prefix, block(), BlockFile (+42 more)

### Community 9 - "quant.rs"
Cohesion: 0.04
Nodes (18): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), PINNED_NOW, PINNED_PEAK (+10 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.08
Nodes (46): DeltaNetViews, EngramViews, HcMixViews, MoeDims, MoeViews, MtpViews, QsaViews, SharedExpertViews (+38 more)

### Community 11 - "blocks.cu"
Cohesion: 0.07
Nodes (14): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, Matrix<'a>, WeightError, Missing (+6 more)

### Community 12 - "threads.rs"
Cohesion: 0.08
Nodes (62): byte_of(), bytes_ne0(), dp4a(), g64hi(), g64lo(), GridPart, d, g (+54 more)

### Community 13 - "rustico-sycl/src/lib.rs"
Cohesion: 0.09
Nodes (32): ApiError, AppState, auth(), cache_json(), cache_stats(), chat_completions(), completions(), config() (+24 more)

### Community 14 - "GGUF Values"
Cohesion: 0.07
Nodes (48): Call, CTX, device_backend(), device_memory(), devices(), FLUSH_EVENTS, FREES, is_stub() (+40 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.05
Nodes (51): Unreleased changes (Vulkan, reasoning, vision, profiles, tune), D-022 DeltaNet recurrence deferred chunked form, Gated DeltaNet chunked WY form (dn_delta_chunked), ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Backend trait audit (no CUDA types; hidden warp=32/mma assumptions), Conseguenze, Contesto (+43 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.05
Nodes (33): HostBytes, Copied, HostBytes<'m>, Mapped, HostOptions, lock_range(), ATTEND_SMEM, ATTEND_SPLIT (+25 more)

### Community 17 - "PROGRESS.md — Stato di avanzamento di rustico"
Cohesion: 0.05
Nodes (52): M13 GEMM a tile per prefill: pp512 25.8 -> 468 tok/s; joint_matrix XMX scartato (D-043), rustico_moe::CachePolicy (LFU con decadimento), rustico_cpu::reference (grafo f32 di riferimento), D-003 Iperparametri solo da metadata GGUF, D-005 KV in RAM pinned per contesti lunghi (superata da D-008), D-006 Target speculative ridotti, D-007 Vision fuori scope iniziale (poi M15), D-008 Contesto 64k con KV tutta in VRAM (q8_0) (+44 more)

### Community 18 - "CPU Backend"
Cohesion: 0.04
Nodes (38): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+30 more)

### Community 19 - "mmq.cu"
Cohesion: 0.07
Nodes (15): AliasCfg, Candidate, error(), Health, Router, secs(), splitmix(), Target (+7 more)

### Community 20 - "CPU Golden Block Tests"
Cohesion: 0.09
Nodes (21): Rope, Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), get_rows(), grid_rows() (+13 more)

### Community 21 - "tune.rs"
Cohesion: 0.09
Nodes (40): a_candidate_must_beat_the_noise_to_be_adopted(), Args, Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), chrono_stamp(), cmdline(), code_text() (+32 more)

### Community 22 - "Sampler"
Cohesion: 0.09
Nodes (39): MtpDims, route(), select_positions(), HcMixWeights, Matrix, matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN (+31 more)

### Community 23 - "ngram.rs"
Cohesion: 0.09
Nodes (21): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+13 more)

### Community 24 - "rustico-cuda/src/lib.rs"
Cohesion: 0.06
Nodes (29): KeptQ8, Ctx, Result, rsycl_ctx_free(), rsycl_q8_release(), rsycl_q8_stats(), SyclDevice, SyclError (+21 more)

### Community 25 - "GgmlType"
Cohesion: 0.09
Nodes (32): apply_signs(), available(), detected(), dot_scaled(), iq1_m_512(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512() (+24 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.10
Nodes (6): ConfigError, Done, Scheduler<F>, Work, Decode, Prefill

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.08
Nodes (21): CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, launch_err(), ARENA_ALIGN (+13 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.09
Nodes (26): Args, run(), a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit(), device_need() (+18 more)

### Community 29 - "warp_sum"
Cohesion: 0.15
Nodes (38): combine(), gated_mean(), init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean(), norm_streams(), sigmoid() (+30 more)

### Community 30 - "docs/bench/2026-12-10-kv-64k.md"
Cohesion: 0.07
Nodes (35): Decode @64k 39.97 tok/s (1.37x llama.cpp), GPU thermal throttling 1700 -> 900 MHz after ~45 s, Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style), Throttling termico GPU laptop (900 MHz) (+27 more)

### Community 31 - "EngramParams"
Cohesion: 0.09
Nodes (19): EngramParams, hash_rows(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState, EngramWeights, EngramWeights<'a> (+11 more)

### Community 32 - "Forward"
Cohesion: 0.09
Nodes (41): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling) (+33 more)

### Community 33 - "instant"
Cohesion: 0.07
Nodes (21): hw(), scan(), HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range() (+13 more)

### Community 34 - "backend_ops.rs"
Cohesion: 0.14
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 35 - "disk.rs"
Cohesion: 0.12
Nodes (7): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>, chain_keys()

### Community 36 - "scheduler/tests.rs"
Cohesion: 0.17
Nodes (38): a_request_with_images_starts_fresh_and_leaves_no_state_behind(), block_drafting_needs_a_drafter(), block_drafts_keep_greedy_output_identical(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot() (+30 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.05
Nodes (28): Value, Array, Bool, F32, F64, I16, I32, I64 (+20 more)

### Community 38 - "prefix.rs"
Cohesion: 0.10
Nodes (20): a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED, Entry, evicts_least_recently_used_leaf_within_the_budget() (+12 more)

### Community 39 - "reasoning.rs"
Cohesion: 0.08
Nodes (26): collect(), budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), OPEN (+18 more)

### Community 40 - "M4 MoE offloading ibrido (CPU RAM + VRAM)"
Cohesion: 0.06
Nodes (36): ADR-001 — Stack: Rust + cudarc + kernel `.cu` propri, nessun framework ML nel percorso core, Alternative scartate, Conseguenze, Contesto, cudarc (CUDA driver bindings), Decisione, No ML framework (candle/burn/tch) in core path, Own GGUF parser on memmap2 (zero-copy) (+28 more)

### Community 41 - "rustico-server/src/tests.rs"
Cohesion: 0.13
Nodes (30): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+22 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.14
Nodes (29): Blas, dequant_view(), has_mmq(), has_mmvq(), is_supported(), matmul_view(), matmul_view_upto(), MATVEC_MAX_BATCH (+21 more)

### Community 43 - "Device"
Cohesion: 0.06
Nodes (34): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench, ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences (+26 more)

### Community 44 - "json"
Cohesion: 0.11
Nodes (12): main(), post(), VramPeak, check(), main(), complete(), main(), complete() (+4 more)

### Community 45 - "GraphError"
Cohesion: 0.09
Nodes (3): ModelRunner<'_, 'm, B>, Checkpoint, State

### Community 46 - "Sampler"
Cohesion: 0.12
Nodes (15): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+7 more)

### Community 47 - "backend_ops.rs"
Cohesion: 0.12
Nodes (36): rsycl_copy(), rsycl_matvec_ids(), rsycl_zero(), rsycl_rec(), rsycl_ctx, mmvq(), mmvq_any(), mmvq_dispatch() (+28 more)

### Community 48 - "DeviceBuf"
Cohesion: 0.30
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 49 - "rustico-model/src/tests.rs"
Cohesion: 0.10
Nodes (37): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+29 more)

### Community 50 - "avx2.rs"
Cohesion: 0.18
Nodes (31): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+23 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.10
Nodes (30): device_memory(), an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, Hardware (+22 more)

### Community 52 - "scalar.rs"
Cohesion: 0.11
Nodes (23): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+15 more)

### Community 53 - "AppState"
Cohesion: 0.14
Nodes (5): GraphError, Backend, Usage, View, Model<'m, B>

### Community 54 - "CHANGELOG"
Cohesion: 0.06
Nodes (34): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Unreleased: chat template/reasoning, vision, profiles, tune (+26 more)

### Community 55 - "SyclBackend"
Cohesion: 0.16
Nodes (30): available(), dot_fn(), dot_fn(), dot_fn(), DotFn, implementation(), matvec_rows(), quantize_q8k() (+22 more)

### Community 56 - "rustico-cuda/src/lib.rs"
Cohesion: 0.06
Nodes (30): rsycl_ctx, ev, exec, graph, keep_cols, keep_ready, keep_rows, keep_x (+22 more)

### Community 57 - "Plan Results"
Cohesion: 0.08
Nodes (25): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer(), Qwen4 Jinja Chat Template (golden fixture) (+17 more)

### Community 58 - "qsa_select"
Cohesion: 0.09
Nodes (32): qsa_attend_combine(), qsa_scores(), qsa_select(), sel_key(), 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`, Con raffreddamento: CPU in modalità performance, ventole al massimo, Confronto con llama.cpp nelle stesse condizioni, Correttezza (+24 more)

### Community 59 - "Cmd"
Cohesion: 0.16
Nodes (12): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), Guard, list(), Live, MAX_TEXT (+4 more)

### Community 60 - "reasoning.rs"
Cohesion: 0.17
Nodes (28): items(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate(), rsycl_eg_mul() (+20 more)

### Community 61 - "2026-12-10-mmvq.it.md"
Cohesion: 0.08
Nodes (28): 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU, Correttezza (stesso comando), CudaBackend, llama.cpp decode baseline 37.4 tok/s, Osservazioni, Tempo per op sui pesi reali, Velocità del modello troncato (4 layer + testa), 2026-12-09 — matvec quantizzato e matmul (dequant + SGEMM) su CUDA (+20 more)

### Community 62 - "tune.rs"
Cohesion: 0.08
Nodes (27): RUSTICO_NVRTC runtime kernel compilation fallback, Test and validation: golden vs llama.cpp, greedy speculative identical, Working rules: one checklist item at a time, correct before fast, measure, Backend trait (no CUDA types outside rustico-cuda), Golden validation: relative to llama.cpp CUDA vs CPU (D-017), rustico-backend crate, rustico-cpu crate, rustico-cuda crate (+19 more)

### Community 63 - "plan.rs"
Cohesion: 0.13
Nodes (4): Fake, FakeError, FakeState, next_cyclic()

### Community 64 - "sys"
Cohesion: 0.12
Nodes (20): TensorInfo, ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), buffers(), dims() (+12 more)

### Community 65 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 66 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 67 - "reference/dflash.rs"
Cohesion: 0.14
Nodes (13): ctx_of(), DFlash, dot(), Layer, matmul(), PassOut, vec_of(), werr() (+5 more)

### Community 68 - "monitor.rs"
Cohesion: 0.13
Nodes (14): advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb(), raw_snapshot() (+6 more)

### Community 69 - "Template Reference Tools"
Cohesion: 0.08
Nodes (25): B, conv(), D, EPS, F, GRP, H, heads_norm_rope() (+17 more)

### Community 70 - "bench_experts.rs"
Cohesion: 0.13
Nodes (23): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, parse_split_path(), split_err(), split_path(), split_u64(), bad_alignment_rejected() (+15 more)

### Community 71 - "router_tests.rs"
Cohesion: 0.18
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 72 - "RawCtx"
Cohesion: 0.20
Nodes (27): ATTEND_SPLIT_TOKENS, rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+19 more)

### Community 73 - "Expert Sim Deps"
Cohesion: 0.14
Nodes (15): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+7 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.16
Nodes (15): global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer (+7 more)

### Community 75 - "rustico"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 76 - "logs.rs"
Cohesion: 0.09
Nodes (24): AGENTS.md (agent instructions), APP.md (rustico specification), ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike (+16 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.08
Nodes (26): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet linear attention (30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks), llama.cpp / ggml (reference implementation) (+18 more)

### Community 78 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 79 - "convert_dflash.rs"
Cohesion: 0.17
Nodes (23): a_folder_converts_to_a_gguf_with_the_same_values(), Args, config(), convert(), DflashConfig, Dir, folder(), int() (+15 more)

### Community 80 - "golden_full.rs"
Cohesion: 0.12
Nodes (17): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+9 more)

### Community 81 - "inflight.rs"
Cohesion: 0.13
Nodes (15): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+7 more)

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.08
Nodes (23): rustico bench (llama-bench style), 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), scripts/needle.py needle-in-a-haystack, `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`, rustico serve, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`) (+15 more)

### Community 83 - "docs/bench/baseline-llamacpp.md"
Cohesion: 0.09
Nodes (25): Expert VRAM cache with LFU decay policy, GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant (+17 more)

### Community 84 - "MemPool"
Cohesion: 0.11
Nodes (8): ChatArgs, CHATML, BATCH, open(), Args, files_of(), run(), tokenizer_tag()

### Community 85 - "Decode Budget with Real Measurements"
Cohesion: 0.09
Nodes (22): dn_conv(), dn_delta(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA) (+14 more)

### Community 86 - "docs/bench/expert-access.md"
Cohesion: 0.09
Nodes (25): Expert Cache (VRAM), AVX-512 VNNI CPU kernels, AVX2 Q8_K Expert Kernels, Decode synchronization analysis, Hybrid MoE First Full-Model Run, Persisted Expert Statistics Warm-up (--expert-stats), First whole-model run with hybrid MoE, llama.cpp --n-cpu-moe (layer-static expert offload) (+17 more)

### Community 87 - "Prefill GPU Threshold"
Cohesion: 0.09
Nodes (21): Intel Arc Pro B60 (BMG G21, Thunderbolt), B-Line (fork Apache-2.0 di Xenithium, C++20/SYCL/ESIMD), B-Line F0: roofline del decode e costo della verifica, B-Line F1: verifica multi-token economica, B-Line F2: drafter DFlash 2 (feature tap, catena), Trait BlockDrafter (rustico-spec), rustico convert-dflash (safetensors -> GGUF), D-042 Kernel dei blocchi SYCL senza stub host (+13 more)

### Community 88 - "rustico-quant/src/lib.rs"
Cohesion: 0.13
Nodes (8): coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo, enumerate(), Inner, instance()

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 90 - "pathbuf"
Cohesion: 0.18
Nodes (16): imrope_equals_neox_for_text_positions(), Rope, rope_position_zero_is_identity_and_norm_preserving(), RopeExt, bench_basic_kernels(), check(), data(), f32_to_f16_bits() (+8 more)

### Community 91 - "advice.rs"
Cohesion: 0.12
Nodes (11): MoeWeights, Routed, Host, Vram, SharedExpertWeights, QMatrix, row_bytes_of(), Storage (+3 more)

### Community 92 - "respond"
Cohesion: 0.11
Nodes (16): Timings, Usage, Kind, Chat, Completion, Piece, Done, Error (+8 more)

### Community 93 - "arc"
Cohesion: 0.09
Nodes (22): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, rustico-cpu kernels/avx512.rs, rustico bench-experts command, avx2/avx512_is_bit_identical_to_scalar tests, Runtime dispatch AVX-512 / AVX2 / scalar (RUSTICO_NO_AVX512) (+14 more)

### Community 94 - "Sampler Reference Tool"
Cohesion: 0.10
Nodes (25): M6 RAM and disk cache, M7 Speculative decoding (n-gram + MTP), M7 exit: speedup >= 15% and O9 with MTP (not reached), N-gram drafter / cache, Prefix cache (hash chain, L1 RAM / L2 disk), D-040 Speculative: verificare k token costa piu di un decode, D-044 Rollback della speculazione con snapshot per posizione (solo SYCL), Session log (most recent on top) (+17 more)

### Community 95 - "threads.rs"
Cohesion: 0.11
Nodes (23): Web dashboard and playground, Expert placement: routed experts in RAM, hot in VRAM cache, Decode flow: GPU cached experts + CPU cold experts in parallel, O1 hybrid MoE offloading, Prefill expert streaming with double buffering, Router to upstream engines (llama.cpp, vLLM, Ollama), Top 10% experts = 47-63% of accesses, Router config and usage (+15 more)

### Community 96 - "random_weights"
Cohesion: 0.15
Nodes (17): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights, DeltaNetWeights<'a> (+9 more)

### Community 97 - "rustico-gguf/src/lib.rs"
Cohesion: 0.14
Nodes (16): DEFAULT_ALIGNMENT, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, GgufWriter, PendingTensor, put_str() (+8 more)

### Community 98 - "rustico-quant/src/lib.rs"
Cohesion: 0.19
Nodes (23): block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs(), block_iq4_nl() (+15 more)

### Community 99 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.13
Nodes (3): cb_eval(), ids(), main()

### Community 100 - "docs/bench/hw.md"
Cohesion: 0.09
Nodes (23): Hardware tiers: iGPU, discrete Arc, data center, cudarc 0.19, CUDA Memory Pool & Transfers Benchmark, rustico-cuda Memory Pool (stream-ordered cuMemAllocAsync), OutOfBudget error, Indexer Raw Keys (only incomplete block kept), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test (+15 more)

### Community 101 - "inspect.rs"
Cohesion: 0.13
Nodes (19): clip(), collapse(), collapse_and_ranges(), config(), fmt_dims(), GIB, md_cell(), MIB (+11 more)

### Community 102 - "Result"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 103 - "CachePolicy"
Cohesion: 0.15
Nodes (6): Admission, CachePolicy, Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 104 - "Check Script"
Cohesion: 0.27
Nodes (23): bitf(), block_bytes(), block_vals(), byteof(), f16(), grid4(), grid8(), half_to_float() (+15 more)

### Community 105 - "expert-sim/src/main.rs"
Cohesion: 0.14
Nodes (8): DecayLfu, expert_bytes(), Lru, main(), Policy, run(), Static, Trace

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.16
Nodes (20): ALL, Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB (+12 more)

### Community 107 - "mmvq.cu"
Cohesion: 0.19
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 108 - "paged.rs"
Cohesion: 0.17
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 109 - "Sampler Ref Build"
Cohesion: 0.12
Nodes (9): ModelRunner, ModelRunner<'a, 'm, B>, Target, Layer, Mixer, Recurrent, Sparse, Model (+1 more)

### Community 110 - "Piano prestazioni B60"
Cohesion: 0.15
Nodes (20): Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), SYCL/oneAPI backend (rustico-sycl, icpx + FFI), Stop the slower Intel path if < 70% of the other, Per-row bit identity in multi-row kernels, Piano prestazioni B60, Mandatory verifications per item (matvec tests, golden SYCL, clippy, speculative identity, bench), P10 Fit check budget on SYCL/Vulkan, P7 Usabilita e avvio (rustico hw, AOT bmg) (+12 more)

### Community 111 - "Correct Before Fast"
Cohesion: 0.11
Nodes (18): flash_attention_matches test, Split-cell attention (flash-decoding) + qsa_attend_combine, golden_full test (full model), Laptop GPU thermal throttling, qsa_attend_part kernel, Quantized KV cache f16/q8_0 (block_q8_0), backend_ops::sparse_attention_matches test, 2026-12-10 — KV q4_0 e KV paginata (+10 more)

### Community 112 - "Cmd"
Cohesion: 0.10
Nodes (17): Cli, Cmd, Bench, BenchExperts, ConvertDflash, Describe, Hw, Inspect (+9 more)

### Community 113 - "ChatTemplate"
Cohesion: 0.14
Nodes (9): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, raise_exception_is_reported(), Raised (+1 more)

### Community 114 - "RouterConfig"
Cohesion: 0.12
Nodes (6): rms_norm_f32(), softmax_f32(), block_max(), block_sum(), vit_attention(), vit_layernorm()

### Community 115 - "advice.rs"
Cohesion: 0.21
Nodes (19): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+11 more)

### Community 116 - "api.rs"
Cohesion: 0.13
Nodes (15): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text (+7 more)

### Community 117 - "api.rs"
Cohesion: 0.10
Nodes (18): gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S (+10 more)

### Community 118 - "ngram.rs"
Cohesion: 0.16
Nodes (20): ESIMD + DPAS (XMX) decode kernels, Fused hyper-connections (combine + RMSNorm), MoE block in 4 launches, rows packed per expert, Step graph on Level Zero (record_step_graph), Two-stage lm_head with on-device pick, D-050 F1: 8-token step 2.46x a decode, DQ-2 / D-047 IQ3_XXS plus Q4_0/Q8_0 path, DQ-3 / D-048 ESIMD in a separate library (+12 more)

### Community 119 - "M5 Engine, API e contesti lunghi"
Cohesion: 0.11
Nodes (21): Open issue: prefill 3.1x slower than llama.cpp at 64k, Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Prestazioni rimandate da M4 (AVX-512, MMQ, CUDA graphs, workspace), Gated DeltaNet chunked per prefill (D-022), M5 Paged KV cache con CUDA VMM (D-034), M5 Engine, API e contesti lunghi, M5 Scheduler: slot, continuous batching, chunked prefill, priorita, D-033 mmvq con 4 warp a ogni numero di colonne (+13 more)

### Community 120 - "quant.cu"
Cohesion: 0.13
Nodes (14): VkBackendError, Host, Vk, Result, spirv(), vk(), VkError, NoDevice (+6 more)

### Community 121 - "rsycl.cpp"
Cohesion: 0.14
Nodes (7): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, Preprocessor

### Community 122 - "src/engram.rs"
Cohesion: 0.20
Nodes (9): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+1 more)

### Community 123 - "threads.rs"
Cohesion: 0.17
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 124 - "rustico-sycl/src/kernels.rs"
Cohesion: 0.20
Nodes (16): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+8 more)

### Community 125 - "stop.rs"
Cohesion: 0.22
Nodes (14): a_kept_input_gives_the_same_bits(), cases(), f16_bits(), integer_dot(), matvec_bandwidth(), matvec_ids_matches_the_reference_for_every_type(), matvec_matches_the_reference_for_every_type(), q8_1_values() (+6 more)

### Community 126 - "ValueType"
Cohesion: 0.19
Nodes (17): bicubic(), cfg(), clip8(), decode(), flat_image_stays_flat_and_normalizes(), png_roundtrip_decodes(), PRECISION_BITS, PreprocessError (+9 more)

### Community 127 - ".qwen4exp"
Cohesion: 0.12
Nodes (19): Per-expert MoE prefill experiment (discarded), moe_sort counting sort of expert slots, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, 2026-12-17 — F1 chiusa: esperti letti una volta per esperto, soglia del GEMM a 192, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, Modifiche (+11 more)

### Community 128 - "golden_sycl.rs"
Cohesion: 0.24
Nodes (14): cache_dir(), apply_hardware(), apply_profile(), Args, device_memory(), disk_tag(), engram_stats_file(), ENGRAM_STATS_ROWS (+6 more)

### Community 129 - "quant_kernels.rs"
Cohesion: 0.33
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 130 - "scripts/build.sh"
Cohesion: 0.14
Nodes (15): CpuBackend, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-09 — Harness golden dei logit: riferimento CPU contro llama.cpp, Golden logits harness (top-1, KL vs llama.cpp), tests/golden/logits/prompts corpus (7 prompts, 491 tokens), tools/logit-dump, 2026-12-09 — Perplexity su wikitext-2: riferimento CPU contro llama.cpp, APP.md sec.10 criterion (+-1% PPL vs llama.cpp) (+7 more)

### Community 131 - "Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model"
Cohesion: 0.21
Nodes (20): Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure), Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-17 — SYCL ahead-of-time compilation for the B60, SYCL ahead-of-time compilation for the B60, 2026-12-17 — Compilazione SYCL in anticipo (AOT) per la B60, Compilazione SYCL AOT per la B60, librsycl.so, RUSTICO_SYCL_TARGETS env var (+12 more)

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.28
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 133 - "Fake"
Cohesion: 0.11
Nodes (10): split_qwen35(), split_covers_input(), Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE (+2 more)

### Community 134 - "Distribuzione accessi agli esperti e hit rate cache VRAM"
Cohesion: 0.14
Nodes (19): llama.cpp --n-cpu-moe (-ncmoe) layer-static expert placement, Concentrazione degli accessi (per layer, media sui 40 layer), Conclusioni, Corpus (116 774 token), Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09), Distribuzione accessi agli esperti e hit rate cache VRAM, tools/expert-sim (byte hit-rate simulator), tools/expert-trace (+11 more)

### Community 135 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.12
Nodes (14): EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer, Qwen35 (+6 more)

### Community 136 - "ConfigError"
Cohesion: 0.18
Nodes (12): ConfigError, Invalid, Tensor, UnsupportedArch, ARCH, DFlashConfig, DFlashLayerViews, DFlashViews (+4 more)

### Community 137 - "Baseline llama.cpp Qwen4-35B-A3B (2026-12-09)"
Cohesion: 0.12
Nodes (17): Baseline di riferimento per rustico (quant IQ3_XXS, senza MTP), Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09), Comandi (prima passata), Configurazione, Baseline llama.cpp Qwen4-35B-A3B (2026-12-09), Esperti in VRAM (`-t 8`, contesto vuoto, tg128, `-r 3`), Baseline llama.cpp: >= 30 tok/s @ 64k (M4 exit criterion), Osservazioni (+9 more)

### Community 138 - "rustico-cuda/src/kernels.rs"
Cohesion: 0.16
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.27
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 140 - "ModelConfig"
Cohesion: 0.19
Nodes (10): EngramConfig, HyperConnConfig, IndexerConfig, LayerKind, Recurrent, SparseAttention, ModelConfig, MoeConfig (+2 more)

### Community 141 - "Plan"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 142 - "iq_buffer.rs"
Cohesion: 0.12
Nodes (17): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+9 more)

### Community 143 - "run.rs"
Cohesion: 0.29
Nodes (8): main(), main(), main(), main(), random_q8_0(), random_weights(), Rng, small_f16()

### Community 144 - "tests/hw.rs"
Cohesion: 0.28
Nodes (14): pick(), assert_close(), base_kernels_match_f64_references(), dequant_shaders_match_the_reference(), download(), f32s(), gemm_shaders_match_the_reference(), ggml_type() (+6 more)

### Community 145 - "2026-12-16-sycl-vulkan-opt.it.md"
Cohesion: 0.17
Nodes (14): Vulkan tiled GEMM gemm_<type> (64x64, fused dequant), Decision D-043: XMX joint_matrix rejected, RUSTICO_SYCL_PROFILE profiling, SYCL tiled GEMM (64x128, local memory, decode in groups of 8), GEMM_MIN_TOKENS 16 -> 192, GEMM_MIN_TOKENS 16 -> 192, 2026-12-17 — rustico against llama.cpp on the Arc Pro B60, 2026-12-17 — rustico contro llama.cpp sulla Arc Pro B60 (+6 more)

### Community 146 - "SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)"
Cohesion: 0.31
Nodes (17): SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s), IQ grids in local memory (tried, dropped), Matvec esperti SYCL a prodotti interi per i tipi IQ, test matvec_ids_matches_the_reference_for_every_type, rsycl_mmvq_ids (IDS form of mmvq, called by rsycl_matvec_ids), vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m (ported from rustico-cuda mmvq.cu), SYCL Q4_K/Q5_K/IQ4_XS integer-dot matvec (59.4 -> 65.3 tok/s), Matvec Q4_K/Q5_K/IQ4_XS SYCL a prodotti interi (+9 more)

### Community 147 - "encoder.rs"
Cohesion: 0.18
Nodes (17): 2026-12-17 — SYCL split-K matvec on the B60: decode 39.6 → 47.2 tok/s, Speculative decoding bit-for-bit: one-token and multi-token matvec share decoder lane_sum_nt<1>, Correctness, Device busy time 24.3 -> 20.2 ms/token (wall 25.2 -> 21.2), SYCL split-K matvec on B60 (2026-12-17), Regressione Q8_0 8192x256 non diviso: 16.4 -> 19.8 us, Result, Speculative decoding: same output, bit for bit (+9 more)

### Community 148 - "rustico-cli"
Cohesion: 0.38
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 149 - "2026-12-10-flash-attention.it.md"
Cohesion: 0.15
Nodes (14): block_scan(), qsa_tile_blocks(), 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, CudaOptions::flash_attention, Kernel (+6 more)

### Community 150 - "GgufFile"
Cohesion: 0.18
Nodes (8): GgufFile, EncoderError, Missing, Shape, Size, Type, load(), matches_llama_cpp_on_synthetic_images()

### Community 151 - ".qwen4exp"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 152 - "Workspace"
Cohesion: 0.28
Nodes (10): MtpWs, Taps, Workspace, argmax(), diffs(), forward_multi_matches_single(), lone(), M (+2 more)

### Community 153 - ".qwen4exp"
Cohesion: 0.12
Nodes (16): 1. Che cos'è, 2. Numeri pubblicati sulla B60 (1 scheda) e confronto, 3.10 Serving, 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6), 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe, 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto, 3.4 Hyper-connections fuse, 3.5 lm_head a due stadi e scelta sul dispositivo (+8 more)

### Community 154 - "2026-12-10-decode-sync.it.md"
Cohesion: 0.12
Nodes (12): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), hostio::Readback, Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`) (+4 more)

### Community 155 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.14
Nodes (13): Banda dei pesi (subgroup fissato a 32), Correttezza, Intel Arc Pro B60 (BMG G21, 24 GB), Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan shader matvec_q8_0.comp (32-lane subgroup, subgroupAdd), Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11 (+5 more)

### Community 156 - "Tokenizer"
Cohesion: 0.15
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 157 - "FakeTarget"
Cohesion: 0.34
Nodes (10): causal_rows_ignore_later_rows(), configs_the_arithmetic_does_not_cover_are_refused(), FakeTarget, features(), flat(), pass_matches_an_f64_reference(), Rng, the_block_drafter_trait_drafts_a_chain() (+2 more)

### Community 158 - "dequantize"
Cohesion: 0.20
Nodes (14): bf16_to_f32(), dequantize(), f16_to_f32(), is_supported(), QuantError, SizeMismatch, Unsupported, bf16() (+6 more)

### Community 159 - "path"
Cohesion: 0.24
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 160 - "stop.rs"
Cohesion: 0.28
Nodes (13): argmax(), check(), integer_matvec_keeps_the_perplexity(), LAYERS, layers(), model(), run(), SERIAL (+5 more)

### Community 161 - "encoder.rs"
Cohesion: 0.33
Nodes (11): attention(), dot(), gelu(), InputPrep, interpolated_positions(), layer_norm(), linear(), par_chunks() (+3 more)

### Community 162 - "quant_kernels.rs"
Cohesion: 0.15
Nodes (14): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Contesto, Decisione proposta, Fasce hardware, Opzioni di stack (+6 more)

### Community 163 - "THIRD_PARTY.md - Codice e dati di terze parti"
Cohesion: 0.28
Nodes (14): DFlash 2 block drafter (8-token block per pass), D-051 DFlash2 on CPU: 2.84 tokens per step, greedy identical, DQ-1 / D-046 drafter converter to GGUF, F2 DFlash2 drafter (convert, feature tap, chain then tree), THIRD_PARTY.md - Codice e dati di terze parti, B-Line / Xenithium (Apache-2.0), rustico convert-dflash (safetensors → GGUF dflash2), CUDA mmvq.cu port of ggml mul_mat_vec_q (+6 more)

### Community 164 - "2026-12-10-mmq.it.md"
Cohesion: 0.14
Nodes (11): Dequant + cuBLAS SGEMM matmul path, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, bench_quant_products micro-benchmark, Micro-benchmark (`bench_quant_products`, RTX 3060 Laptop), kernels/mmq.cu (q8_1 activations, mma.sync s8), mmq_grouped_* grouped expert kernels, mmq_matches_q8_1 test (+3 more)

### Community 165 - "Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 166 - "Checkpoint"
Cohesion: 0.13
Nodes (13): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), golden_vk test (4-layer truncated model vs CpuBackend), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero) (+5 more)

### Community 167 - "ADR-006 — Dashboard v2: embedded files, log capture, request registry"
Cohesion: 0.16
Nodes (14): 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought, SYCL decode 25 ms/token breakdown: small Q8_0 matvecs 6.4 ms, SYCL matvec uses all 32 lanes per block, Not measured / still open, RUSTICO_SYCL_PROFILE / RUSTICO_VK_PROFILE per-kernel profiling, Result, SYCL on B60: pp512 468, tg128 39.7 tok/s, Tiled GEMM plus moe_sort per-expert GEMM (+6 more)

### Community 168 - "Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni"
Cohesion: 0.21
Nodes (15): SYCL device ordering: OpenCL vs Level Zero backends, 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni, Costi di lancio e trasferimento (micro-benchmark, B60 via Thunderbolt 3), Profilo con timestamp del dispositivo (rsycl_rec, rsycl_prof_tag/collect), Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni, Profilo del decode con i timestamp del dispositivo, Prossimi passi (stime, da misurare), Risultato (+7 more)

### Community 169 - "Modello target: Qwen4-35B-A3B — dump GGUF"
Cohesion: 0.13
Nodes (15): Budget di questo quant (IQ3_XXS GSQ-RCO), Confronto con UD-Q4_K_M (header letto da Hugging Face, 2026-12-09), Dump: Engram (split 2/2), Dump: file principale (split 1/2), Metadata, Metadata, Modello target: Qwen4-35B-A3B — dump GGUF, Scoperte rispetto ad APP.md §3 (+7 more)

### Community 170 - "bench.rs"
Cohesion: 0.29
Nodes (9): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible() (+1 more)

### Community 171 - "Media"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 172 - "rustico-moe/src/lib.rs"
Cohesion: 0.22
Nodes (12): budgets_parse_auto_as_no_limit(), parse_budget(), parse_size(), PlanError, BudgetTooSmall, ExpertCacheTooLarge, Invalid, RamBudgetTooSmall (+4 more)

### Community 173 - "rustico-server/src/vision.rs"
Cohesion: 0.22
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 174 - "4. Primo avvio"
Cohesion: 0.16
Nodes (12): 2026-12-17 — F1, step 1: multi-token matvec decodes each weight part once, Change, Checks, 2026-12-17 — F1, passo 1: il matvec multi-token decodifica ogni parte dei pesi una volta, Modifica, MvRaw (block pointer for types without decoded form), mmvq pre/dotp per-type interface (decode weight part once), Risultati (+4 more)

### Community 175 - "2026-12-17-f2-dflash2-cpu.md"
Cohesion: 0.19
Nodes (13): 2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity, B-Line (reference DFlash implementation), BlockDrafter trait, Command, rustico convert-dflash, Cost on the CPU reference (not the target of F2), DFlash 2 block drafter (RadixArk Qwen4-35B-A3B-Dflash2, BF16 GGUF), Model::enable_taps feature taps (layers 19,23,27,31,35) (+5 more)

### Community 176 - "2026-12-17-f2-dflash2-cpu.it.md"
Cohesion: 0.19
Nodes (13): 2026-12-17 — F2: drafter DFlash 2 sul riferimento CPU, accettazione e identità del greedy, B-Line (reference DFlash implementation), BlockDrafter trait, Comando, rustico convert-dflash, Cosa gira, Costo sul riferimento CPU (non è l'obiettivo di F2), DFlash 2 block drafter (RadixArk Qwen4-35B-A3B-Dflash2, BF16 GGUF) (+5 more)

### Community 177 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 178 - "Golden logits CPU reference vs llama.cpp"
Cohesion: 0.18
Nodes (12): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, AVX2 kernels bit-identical to scalar, AVX-512 VNNI + VBMI lever, rustico bench-experts command, calibrate_threads, CPU expert kernels are compute-bound (~50% RAM bandwidth), Hugepages and software prefetch: no measurable effect (+4 more)

### Community 179 - "bench_experts.rs"
Cohesion: 0.23
Nodes (7): Args, et(), Layer, Raw, rng(), run(), tensor()

### Community 180 - "RouterConfig"
Cohesion: 0.21
Nodes (7): ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings

### Community 181 - "Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60"
Cohesion: 0.15
Nodes (13): splitk_ways(), Contesto da sapere prima di iniziare, Da non fare ora, Dopo la serie, P2 — Pausa dell'host a contesto lungo (~11 ms per token a 16k), P3 — `output` (lm_head) Q6_K: 2.4 ms per token a 175 GB/s, P4 — Righe corte: Q8_0 8192×256 (hc up), 1.6 ms per token, P6 — Matvec medi K-quant e IQ4_XS (12288×2048, 2048×4096) (+5 more)

### Community 182 - "VisionConfig"
Cohesion: 0.23
Nodes (7): main(), VisionConfig, Block, VisionEncoder, PreprocessedImage, pixel(), synthetic()

### Community 183 - "RTX 3060 Laptop 6 GB (sm_86)"
Cohesion: 0.17
Nodes (11): RTX 3060 Laptop 6 GB (sm_86), 2026-12-09 — Kernel CUDA di base (M3), rms_norm CUDA kernel, RoPE CUDA kernel, SwiGLU CUDA kernel, 2026-12-09 — `rustico-cuda`: memory pool e trasferimenti, cuMemAllocAsync stream-ordered allocation, OutOfBudget error (+3 more)

### Community 184 - "2026-12-11-speculative-ngram.it.md"
Cohesion: 0.19
Nodes (12): Base path not bit-for-bit deterministic (experts GPU/CPU, sum order), Decision D-040: MTP cannot give speedup with CPU expert split, hc_concat backend op (CPU+CUDA), MTP drafter (serve --spec mtp, Model::load_mtp, mtp_advance, blk.40), n-gram drafter (--spec ngram), Speculative rollback (DeltaNet state copy + KV/Engram rewind), SpecCosts online cost model, test speculative_greedy_output_equals_sequential (+4 more)

### Community 185 - "2026-12-11-cpu-experts-q4km.it.md"
Cohesion: 0.17
Nodes (9): AVX2 CPU expert kernels (IQ4_XS, Q4_K, Q5_K, Q6_K), test avx2_is_bit_identical_to_scalar, bench-experts (18.3 GB/s ~72% RAM bandwidth), Kernel CPU degli esperti per UD-Q4_K_M (M14b), Qwen4-35B-A3B-UD-Q4_K_M model, Kernel CPU degli esperti per UD-Q4_K_M (M14b), Contesto a ~196k con UD-Q4_K_M, Contesto a ~196k con UD-Q4_K_M (+1 more)

### Community 186 - "Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11"
Cohesion: 0.17
Nodes (11): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Decision D-041: no pre-allocated decode workspaces, Decode scratch pool cost (~1100 allocs/token, 126 ns each, 0.4%), test pool_cost (+3 more)

### Community 187 - "2026-12-16-sycl-model-b60.it.md"
Cohesion: 0.15
Nodes (11): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, ADR-005 Intel path threshold, Correttezza, Lettura, rustico SYCL backend (rustico-sycl), test sycl_is_deterministic (+3 more)

### Community 188 - "Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60"
Cohesion: 0.15
Nodes (13): Decisioni (prese il 2026-12-17), F0 — Misura comune e tetti (prerequisito, piccolo) — fatto 2026-12-17, F1 — Verifica multi-riga economica (sblocca lo speculative), F2 — Drafter a blocchi DFlash2 (la leva più grande, ×1,8–2,6 attesi), F3 — Kernel di decode per Xe2 (ESIMD + DPAS, fusioni), F4 — Campionamento e lm_head sul dispositivo, F5 — Grafo del passo su Level Zero (rivedere D-045), F6 — Prefill con XMX (obiettivo ≥ 3.000 tok/s) (+5 more)

### Community 189 - "THIRD_PARTY.md"
Cohesion: 0.18
Nodes (11): Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, Docker multi-stage CUDA image, Cargo workspace crate layout, Docker: mount real folder, symlinks break in container, Kernels: CUDA mmvq/mmq, CPU AVX2/AVX-512, Workspace crates table, Docker compose with optional llama.cpp router upstream, Qwen4 chat template test fixture (+3 more)

### Community 190 - "golden_dequant.rs"
Cohesion: 0.24
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 191 - "ggml_round.rs"
Cohesion: 0.32
Nodes (9): bf16(), enabled(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid() (+1 more)

### Community 192 - "CHANGELOG.it.md"
Cohesion: 0.17
Nodes (10): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Known: speculative decoding no speedup (D-040) (+2 more)

### Community 194 - "SYCL backend: installation and testing (M13)"
Cohesion: 0.26
Nodes (8): float_repr_like_python(), generation_tags_become_noops(), NAME, py_float_repr(), RAISED_PREFIX, strip_generation_tags(), tojson(), write_py_json()

### Community 196 - "Misure hardware macchina di riferimento"
Cohesion: 0.18
Nodes (12): Banda RAM in lettura (buffer 4 GiB, migliore di 5), D-002: cold experts computed on CPU (confirmed), Misure hardware macchina di riferimento, GPU (trasferimenti 2048 MiB, migliore di 12), Intel i7-11800H (AVX2 + AVX-512), Impatto sulle stime (APP.md §10), Configurazione DIMM asimmetrica (Intel Flex Memory), Misure hardware — macchina di riferimento (+4 more)

### Community 197 - "QuantType"
Cohesion: 0.18
Nodes (11): Engram n-gram embedding table (20B params), Tiered KV: VRAM / pinned RAM / disk, Long context objective 64k in VRAM, Paged and quantized KV cache (f16/q8_0/q4_0), Prefix/KV cache tiers L0 VRAM, L1 RAM, L2 disk, K/V rows in mapped pinned RAM (--kv-offload), Model split files: --split / RUSTICO_SPLIT / symlinks, Finding: Engram is llama.cpp ple, Q8_0 20.27 GiB in split 2 (+3 more)

### Community 198 - "rustico-gguf/src/lib.rs"
Cohesion: 0.18
Nodes (11): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte) (+3 more)

### Community 199 - "rustico-sycl/src/backend.rs"
Cohesion: 0.20
Nodes (11): kvc_copy(), kvc_plan(), Cache dei blocchi K/V in VRAM per il decode (`--kv-cache-blocks`, default 4096), 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB, Cache dei blocchi K/V in VRAM per il decode (`--kv-cache-blocks`, default 4096), Come funziona, Correttezza, Micro-benchmark (`backend_ops::bench_sparse_attention_decode`) (+3 more)

### Community 200 - "2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB"
Cohesion: 0.27
Nodes (10): argmax(), check(), forward_multi_matches_single(), forward_multi_matches_single_cpu(), max_diff(), multi_case(), Logits, All (+2 more)

### Community 202 - "rustico"
Cohesion: 0.18
Nodes (9): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+1 more)

### Community 203 - ".partition_special"
Cohesion: 0.31
Nodes (6): gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort(), rsycl_ctx

### Community 204 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.31
Nodes (8): bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), strs(), toy(), unsupported_pre_tokenizer(), words()

### Community 205 - "2026-12-10-prefix-cache.it.md"
Cohesion: 0.22
Nodes (9): Disco (L2) e slot, stessa macchina, Disco (L2) e slot, stessa macchina, KV disk cache L2 (--kv-disk-cache, zstd), Prefix cache L1 (RAM, --prefix-cache-ram), Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`, test prefix_cache_serves_shared_blocks, test rewind_matches_fresh_sequence, Slot save/restore (--slot-save-path) (+1 more)

### Community 206 - "TensorInfo"
Cohesion: 0.18
Nodes (9): 2026-12-10 — Scheduler e server: decode con più sequenze, 2026-12-10 — Scheduler e server: decode con più sequenze, rustico serve OpenAI endpoints (completions, SSE streaming, stop, cancel), Multi-sequence decode (--parallel, interleaved steps), prefill_gpu_min_tokens calibration fix (time_decode warm-up, threshold >= 2), `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl), `rustico run` (128 token) (+1 more)

### Community 207 - "Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.40
Nodes (11): D-049: batching changed text on SYCL (rows sent to GEMM), fixed, Decode roofline: 2.286 GB weights/token, 213 GB/s (47% of peak), ~200 tok/s ceiling, DFlash2 drafter acceptance (2.6-5.4 tokens/step), Decode roofline and verify cost on the B60 (F0 of the B-Line plan), GEMM_MIN_TOKENS = 16 (tiled f32 GEMM threshold), Roofline del decode e costo della verifica sulla B60 (F0 B-Line), multi_seq bit-for-bit identity, docs/piano-b-line.md (B-Line plan, item F0) (+3 more)

### Community 208 - "rustico-quant/src/tables.rs"
Cohesion: 0.20
Nodes (9): IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS (+1 more)

### Community 212 - "VramPeak"
Cohesion: 0.22
Nodes (10): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+2 more)

### Community 213 - "VRAM only via memory planner respecting --vram-budget"
Cohesion: 0.22
Nodes (8): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, test gpu_matches_cpu, GPU vision encoder (cuBLAS f32 SGEMM + vision.cu, mmproj BF16), Tempi, Tempi

### Community 214 - "rustico tune coding quick"
Cohesion: 0.18
Nodes (10): 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s, A fix: the q8_1 quantization on the device, Checks, Device time per call, 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s, Modello, Tempo del dispositivo per chiamata, Una correzione: la quantizzazione q8_1 sul dispositivo (+2 more)

### Community 216 - "Vulkan B60 Q8_0 matvec"
Cohesion: 0.22
Nodes (8): TokenType, Byte, Control, Normal, Undefined, Unknown, Unused, UserDefined

### Community 217 - "vulkan-spike"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 218 - "No allocation in decode hot path"
Cohesion: 0.22
Nodes (6): golden_gpu test, 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`), Osservazioni, Piano sul modello intero (IQ3_XXS, 5.8 GiB, 64k, KV q8_0 come proiezione), plan_matches_measured_vram test, Validazione contro la VRAM misurata

### Community 219 - "VRAM only via memory planner respecting --vram-budget"
Cohesion: 0.22
Nodes (9): 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39), 2. Calibrazione su llama.cpp, 3. Proiezione per rustico @ 64k, 4. Conclusioni, 5. Aggiornamento: hit rate misurato (stesso giorno), 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M, Budget del decode con le misure reali (2026-12-09), Peso di ogni leva (IQ3_XXS, punto medio hit 30%, BW 16 → 24.8 ms, 40.3 tok/s) (+1 more)

### Community 222 - "Vulkan B60 Q8_0 matvec"
Cohesion: 0.25
Nodes (8): KPart, bq8_offset, d, dmin, iq, m, sc, v

### Community 223 - "vulkan-spike"
Cohesion: 0.36
Nodes (3): Bigram, Bpe, Symbol

### Community 224 - "ConfigError"
Cohesion: 0.39
Nodes (6): ConfigError, Deepstack, Key, NotMmproj, Projector, reads_the_qwen4_mmproj()

### Community 225 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.25
Nodes (8): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Contesto, Decisione proposta, Fasce hardware, Opzioni di stack, Rischi

### Community 226 - "SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms"
Cohesion: 0.57
Nodes (8): SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms, IGC __builtin_IB_dp4a_ss (dot_acc is not lowered to dp4a), Matvec Q6_K SYCL a prodotti interi, matvec_bandwidth micro-benchmark test (RUSTICO_MV_BENCH), mmvq integer-dot matvec (q8_1 activations + dp4a), quantize_q8_1 (activation quantization to q8_1 blocks), RUSTICO_SYCL_NO_MMVQ / SyclDevice::set_integer_matvec(false) float fallback, vec_dot_q6_k (port of ggml vec_dot_q6_K_q8_1)

### Community 227 - "gpus"
Cohesion: 0.29
Nodes (5): gpus(), rsycl_device_backend(), rsycl_device_count(), rsycl_device_mem(), rsycl_device_name()

### Community 228 - ".from_bytes"
Cohesion: 0.33
Nodes (5): R, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 229 - "ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`"
Cohesion: 0.33
Nodes (7): hc_combine(), ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`, Alternative scartate, Conseguenze, Contesto, Decisione, Note di implementazione (2026-12-09)

### Community 230 - "Iq1mPart"
Cohesion: 0.29
Nodes (7): Iq1mPart, delta, dh, g, qb, sc0, sc1

### Community 231 - "2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.29
Nodes (7): 1. Decode roofline (OpenCL, depth 0, 64 tokens), 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan), 2. Cost of verifying k tokens, 3. Client-side speed, Checks, Profile of an 8-token pass (OpenCL, 4 passes), Tools added

### Community 232 - "2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)"
Cohesion: 0.29
Nodes (7): 1. Roofline del decode (OpenCL, profondità 0, 64 token), 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line), 2. Costo della verifica di k token, 3. Velocità vista dal client, Profilo di un passo da 8 token (OpenCL, 4 passi), Strumenti aggiunti, Verifiche

### Community 233 - "Trace"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 234 - "Cfg"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 235 - "Iq4Part"
Cohesion: 0.33
Nodes (6): Iq4Part, d, ls, qb, vx, vy

### Community 236 - "Q6Part"
Cohesion: 0.33
Nodes (6): Q6Part, bq8, d, sc, uo, v

### Community 237 - "Golden logits CPU reference vs llama.cpp"
Cohesion: 0.33
Nodes (6): Golden logits CPU reference vs llama.cpp, Perplexity wikitext-2 vs llama.cpp, Quant quality vs UD-Q8_K_XL, CPU reference graph run, 04-chat golden prompt, Golden logits harness

### Community 238 - "2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione"
Cohesion: 0.33
Nodes (6): 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione, Cosa è stato fatto, con la misura che lo ha giustificato, Dove va il tempo ora (decode SYCL, 25 ms/token), Non misurato / ancora aperto, Provato e scartato, Risultato

### Community 239 - "2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download"
Cohesion: 0.33
Nodes (6): 1. Graph of the decode step: measured, not adopted, 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download, 2. One q8_1 copy of a block's input, 3. Logits download, Checks, Model

### Community 240 - "2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente"
Cohesion: 0.33
Nodes (6): 1. Grafo del passo di decode: misurato, non adottato, 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente, 2. Una sola copia q8_1 dell'input di un blocco, 3. Copia dei logit, Modello, Verifiche

### Community 241 - "2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s"
Cohesion: 0.33
Nodes (6): 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s, Correttezza, Cosa è cambiato, Dove va il tempo ora (20.2 ms per token), Risultato, Speculative decoding: stesso output, bit per bit

### Community 242 - "Backend SYCL: installazione e prova (M13)"
Cohesion: 0.33
Nodes (6): 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04), 2. Compilare e provare, 3. Provare il modello (dopo lo spike), 5. Quale dispositivo, e il primo avvio, 6. oneMKL e la trappola di `compiler/latest`, Backend SYCL: installazione e prova (M13)

### Community 244 - "Codice e dati di terze parti"
Cohesion: 0.33
Nodes (6): B-Line / Xenithium — Apache License 2.0, Chat template di Qwen4-35B-A3B, Codice e dati di terze parti, Dipendenze Rust, Drafter DFlash 2 per Qwen4-35B-A3B (RadixArk) — Apache License 2.0, Immagine Docker

### Community 245 - ".partition_special"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 246 - "2026-12-11-tune-coding-quick.it.md"
Cohesion: 0.40
Nodes (3): 2026-12-11 — `rustico tune --profile coding --quick`, 2026-12-11 — `rustico tune --profile coding --quick`, rustico tune --profile coding --quick

### Community 247 - "2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192"
Cohesion: 0.40
Nodes (5): 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192, Changes, Checks, Results, Target

### Community 248 - "2026-12-17 — SYCL Q6_K matvec with integer dot products on the B60: `output` 2.40 → 1.14 ms"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q6_K matvec with integer dot products on the B60: `output` 2.40 → 1.14 ms, Checks, Micro-benchmark, Model, What changed

### Community 249 - "2026-12-17 — Matvec Q6_K SYCL a prodotti interi sulla B60: `output` 2,40 → 1,14 ms"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q6_K SYCL a prodotti interi sulla B60: `output` 2,40 → 1,14 ms, Cosa è cambiato, Micro-benchmark, Modello, Verifiche

### Community 250 - "2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s, Accuracy, Checks, Device time per call, Model

### Community 251 - "2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s, Modello, Precisione, Tempo del dispositivo per chiamata, Verifiche

### Community 252 - "SYCL backend: installation and testing (M13)"
Cohesion: 0.40
Nodes (5): 1. Install oneAPI (Ubuntu / Pop!_OS 24.04), 2. Build and test, 3. Try the model (after the spike), 4. Notes from the first run on the B60 (2026-12-16), SYCL backend: installation and testing (M13)

### Community 254 - "SyclBackendError"
Cohesion: 0.50
Nodes (4): SyclBackendError, Cpu, Other, Sycl

### Community 255 - "Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11"
Cohesion: 0.50
Nodes (3): Correttezza, Ottimizzazione: letture a 32 bit (stessa sessione), Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

### Community 256 - "2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s"
Cohesion: 0.50
Nodes (4): 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s, Checks, Device time per call, Model

### Community 257 - "2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s"
Cohesion: 0.50
Nodes (4): 2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s, Modello, Tempo del dispositivo per chiamata, Verifiche

## Knowledge Gaps
- **570 isolated node(s):** `Entry<P, C>`, `Slot<S, C>`, `Recurrent`, `Sparse`, `Shape` (+565 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1700 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **35 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `M13 Backend SYCL per Intel Xe2` connect `ngram.rs` to `quant_kernels.rs`, `THIRD_PARTY.md - Codice e dati di terze parti`, `MMVQ & Quant Kernels`, `ADR-006 — Dashboard v2: embedded files, log capture, request registry`, `M4 MoE offloading ibrido (CPU RAM + VRAM)`, `Piano prestazioni B60`, `Model Spec Doc`, `PROGRESS.md — Stato di avanzamento di rustico`, `rustico-model/src/tests.rs`, `encoder.rs`, `Prefill GPU Threshold`, `Sampler Reference Tool`?**
  _High betweenness centrality (0.151) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Entry<P, C>`, `Slot<S, C>`, `Recurrent` to the rest of the system?**
  _570 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.0543956043956044 - nodes in this community are weakly interconnected._
- **Why does `GgmlType` connect `CPU Backend` to `CudaBackend`, `quant_kernels.rs`, `VulkanBackend`, `router_tests.rs`, `blocks.cu`, `scheduler.rs`, `Sampler`, `GgufFile`, `GgmlType`, `Scheduler Core`, `dequantize`, `encoder.rs`, `Scheduler Tests`, `rustico-moe/src/lib.rs`, `avx2.rs`, `SyclBackend`, `golden_dequant.rs`, `ggml_round.rs`, `sys`, `Expert Sim Deps`, `advice.rs`, `rustico-gguf/src/lib.rs`, `rustico-quant/src/lib.rs`, `inspect.rs`, `src/engram.rs`?**
  _High betweenness centrality (0.092) - this node is a cross-community bridge._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.06529209621993128 - nodes in this community are weakly interconnected._
- **Why does `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model` connect `scripts/build.sh` to `2026-12-10-decode-sync.it.md`, `Correct Before Fast`, `CUDA Pool Bench Doc`, `2026-12-10-mmvq.it.md`, `No allocation in decode hot path`, `arc`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._