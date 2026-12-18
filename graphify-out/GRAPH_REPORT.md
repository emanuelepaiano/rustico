# Graph Report - f2-dflash2-68f803  (2026-12-18)

## Corpus Check
- 386 files · ~545,852 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 87 file(s) not represented in the graph (top: .comp 52, .bin 17, (none) 7)

## Summary
- 6434 nodes · 15260 edges · 279 communities (247 shown, 32 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 855 edges (avg confidence: 0.84)
- Token cost: 659,497 input · 0 output

## Graph Freshness
- Built from commit: `e9c8ffa1`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- VulkanBackend
- VulkanBackend
- SyclBackend
- Milestones & Bench Docs
- PROGRESS.md - stato di avanzamento rustico
- PROGRESS.md - rustico status and session log
- PROGRESS.md - stato di avanzamento rustico
- disk.rs
- quant.rs
- router_tests.rs
- blocks.cu
- GridPart
- rustico-sycl/src/lib.rs
- GGUF Values
- GUIDA.it.md
- rustico-cuda/tests/multi_seq.rs
- SyclBackend (rustico-sycl)
- CPU Backend
- mmq.cu
- MILESTONES.md - Piano di sviluppo
- tune.rs
- Matrix
- ngram.rs
- tests/qsa.rs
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
- SYCL decode profile on B60 (2026-12-17)
- avx2.rs
- rustico-tokenizer/src/lib.rs
- scalar.rs
- AppState
- CHANGELOG
- SyclBackend
- rustico-cuda/src/lib.rs
- Qwen4 Jinja Chat Template (golden fixture)
- qsa_select
- Cmd
- reasoning.rs
- 2026-12-10-mmvq.it.md
- tune.rs
- rustico-vulkan/src/backend.rs
- sys
- Guida pratica a rustico
- Guida pratica a rustico
- src/model.rs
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
- docs/bench/hw.md
- context
- M5 Engine, API, long context
- Fake
- run.rs
- rustico-vulkan/src/device.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- pathbuf
- rustico-cuda/src/backend.rs
- respond
- arc
- QTensor
- threads.rs
- DeltaNetDims
- rustico-gguf/src/lib.rs
- rustico-quant/src/lib.rs
- MILESTONES.md - Piano di sviluppo
- src/engram.rs
- inspect.rs
- Result
- CachePolicy
- Check Script
- expert-sim/src/main.rs
- rustico-gguf/src/tests.rs
- mmvq.cu
- paged.rs
- Model
- Piano prestazioni B60
- 2026-12-10-flash-attention.it.md
- Cmd
- ChatTemplate
- RouterConfig
- 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB
- api.rs
- api.rs
- ngram.rs
- main
- QsaDims
- rsycl.cpp
- pathbuf
- threads.rs
- src/hw.rs
- Rng
- ValueType
- 2026-12-17-f1-verify.it.md
- golden_sycl.rs
- quant_kernels.rs
- scripts/build.sh
- Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model
- rustico-server/src/lib.rs
- Fake
- Distribuzione accessi agli esperti e hit rate cache VRAM
- rustico-tokenizer/src/lib.rs
- drafter.rs
- ADR-001-stack.it.md
- rustico-cuda/src/kernels.rs
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- ModelConfig
- Plan
- iq_buffer.rs
- Piano prestazioni decode SYCL B60
- 2026-12-10-decode-sync.it.md
- 2026-12-16-sycl-vulkan-opt.it.md
- SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms
- encoder.rs
- rustico-cli
- 2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance
- GgufFile
- .qwen4exp
- Workspace
- .qwen4exp
- 2026-12-09-cuda-backend.it.md
- 2026-12-16 — Decode workspace: what the pool costs per token
- Tokenizer
- FakeTarget
- dequantize
- AppState
- stop.rs
- encoder.rs
- 2026-12-17-f1-verify.md
- THIRD_PARTY.md - Codice e dati di terze parti
- 2026-12-10-mmq.it.md
- Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL
- chat.rs
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- instant
- Modello target: Qwen4-35B-A3B — dump GGUF
- bench.rs
- Media
- 2026-12-10-long-context.it.md
- rustico-server/src/vision.rs
- decode
- 2026-12-17-f2-dflash2-cpu.md
- 2026-12-17-f2-dflash2-cpu.it.md
- steps
- engram_stats.rs
- bench_experts.rs
- RouterConfig
- Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60
- VisionConfig
- Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1)
- 2026-12-11-speculative-ngram.it.md
- 2026-12-11-cpu-experts-q4km.it.md
- Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11
- 2026-12-16-sycl-model-b60.it.md
- Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60
- golden_full.rs
- golden_dequant.rs
- gpus
- .from_gguf
- .pass
- 2026-12-17-f1-iq4xs.it.md
- Tokenizer
- Iq4Part
- Golden logits harness
- rustico-gguf/src/lib.rs
- dequant_ref.c
- vec_dot_q8_0
- rustico
- rustico
- .partition_special
- 2026-12-16 — Decode workspace: what the pool costs per token
- 2026-12-10-prefix-cache.it.md
- TensorInfo
- Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- rustico-quant/src/tables.rs
- Policy
- Buffer
- stop.rs
- docs/bench/baseline-llamacpp.md
- VRAM only via memory planner respecting --vram-budget
- SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)
- golden_backend.rs
- Vulkan B60 Q8_0 matvec
- vulkan-spike
- No allocation in decode hot path
- VRAM only via memory planner respecting --vram-budget
- rustico tune coding quick
- Vision encoder on GPU (M15)
- KPart
- golden.rs
- ConfigError
- ADR-005 — Stack Intel (piano futuro)
- attend
- .partition_special
- .from_bytes
- ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`
- 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192
- 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s
- 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)
- Trace
- Cfg
- 2026-12-11-vulkan-model-b60.it.md
- Q6Part
- Golden logits CPU reference vs llama.cpp
- 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione
- 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download
- 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente
- 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s
- Backend SYCL: installazione e prova (M13)
- 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement
- Codice e dati di terze parti
- 2026-12-17 — Matvec Q6_K SYCL a prodotti interi sulla B60: `output` 2,40 → 1,14 ms
- 2026-12-11-tune-coding-quick.it.md
- .max_batch
- 2026-12-17 — SYCL Q6_K matvec with integer dot products on the B60: `output` 2.40 → 1.14 ms
- Q8Part
- 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s
- Weights read per token: 378 MB experts + 1914 MB VRAM
- SYCL backend: installation and testing (M13)
- reference/dflash.rs
- ids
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
9. `GgufModel` - 70 edges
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
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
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

## Communities (279 total, 32 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.06
Nodes (20): attend_names(), AttentionState, CudaBackend, DeltaNetState, EngramState, EngramWeights, GpuExpert, grid2() (+12 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.07
Nodes (85): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+77 more)

### Community 2 - "VulkanBackend"
Cohesion: 0.12
Nodes (7): Result, VkAttnState, Other, VkBuf, VkDeltaState, VkEngramState, VulkanBackend

### Community 3 - "SyclBackend"
Cohesion: 0.07
Nodes (28): Rope, bytes_f32(), DeltaSnaps, DevMoe, EngramSnaps, f32_bytes(), GEMM_MIN_TOKENS, other() (+20 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (46): Active, CacheMetrics, Client, collect(), Event, Error, Logprobs, Started (+38 more)

### Community 5 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.04
Nodes (107): Gated DeltaNet chunked per prefill (D-022), M5 Paged KV cache con CUDA VMM (D-034), M0 Setup, ricognizione e baseline, M1 GGUF loader, quantizzazioni, tokenizer, M2 Riferimento CPU (lento ma corretto), M5 Engine, API e contesti lunghi, M5 Scheduler: slot, continuous batching, chunked prefill, priorita, D-002 Esperti non in cache calcolati su CPU in decode, streaming GPU in prefill (+99 more)

### Community 6 - "PROGRESS.md - rustico status and session log"
Cohesion: 0.04
Nodes (76): rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_moe::CachePolicy (LFU con decadimento), rustico_tokenizer::chat::ChatTemplate (minijinja), rustico_cpu::CpuBackend, CpuExperts AVX2 expert FFN kernels (Q8_K activations), rustico_cpu::reference (grafo f32 di riferimento), CudaBackend (+68 more)

### Community 7 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.05
Nodes (8): AttentionMark, Backend, DeviceReport, EngramMark, Heatmap, HcDims, HcMixWeights<'a>, Spec

### Community 8 - "disk.rs"
Cohesion: 0.10
Nodes (26): block(), BlockFile, Counters, damaged_or_foreign_files_are_misses(), DiskCache, DiskStats, encode(), EXT (+18 more)

### Community 9 - "quant.rs"
Cohesion: 0.04
Nodes (18): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), pinned_bytes(), PINNED_NOW (+10 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.08
Nodes (40): QTensor<'m>, ViewError, Missing, Shape, views_check_sizes_and_split_matrices(), GgufModel, ARCH, load() (+32 more)

### Community 11 - "blocks.cu"
Cohesion: 0.09
Nodes (14): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, enabled(), Matrix<'a>, matvec_and_swiglu() (+6 more)

### Community 12 - "GridPart"
Cohesion: 0.08
Nodes (61): byte_of(), bytes_ne0(), dp4a(), g64hi(), g64lo(), GridPart, d, g (+53 more)

### Community 13 - "rustico-sycl/src/lib.rs"
Cohesion: 0.09
Nodes (32): DetokenizeRequest, TokenizeRequest, ApiError, AppState, auth(), cache_json(), cache_stats(), completions() (+24 more)

### Community 14 - "GGUF Values"
Cohesion: 0.04
Nodes (64): KeptQ8, SyclBackendError, Cpu, Other, Sycl, Call, Ctx, CTX (+56 more)

### Community 15 - "GUIDA.it.md"
Cohesion: 0.04
Nodes (51): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Known: speculative decoding no speedup (D-040) (+43 more)

### Community 16 - "rustico-cuda/tests/multi_seq.rs"
Cohesion: 0.27
Nodes (10): argmax(), check(), forward_multi_matches_single(), forward_multi_matches_single_cpu(), max_diff(), multi_case(), Logits, All (+2 more)

### Community 17 - "SyclBackend (rustico-sycl)"
Cohesion: 0.10
Nodes (20): Intel Arc Pro B60 (BMG G21, Thunderbolt), B-Line (fork Apache-2.0 di Xenithium, C++20/SYCL/ESIMD), B-Line F0: roofline del decode e costo della verifica, B-Line F1: verifica multi-token economica, B-Line F2: drafter DFlash 2 (feature tap, catena), Trait BlockDrafter (rustico-spec), rustico convert-dflash (safetensors -> GGUF), Drafter DFlash 2 (dflash.rs, passata f32 CPU) (+12 more)

### Community 18 - "CPU Backend"
Cohesion: 0.04
Nodes (39): TYPES, GgmlType, BF16, F16, F32, F64, F8_E4M3, I16 (+31 more)

### Community 19 - "mmq.cu"
Cohesion: 0.07
Nodes (15): AliasCfg, Candidate, error(), Health, Router, secs(), splitmix(), Target (+7 more)

### Community 20 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.04
Nodes (80): MILESTONES.md - Piano di sviluppo, Trait Backend (CpuBackend / CudaBackend), M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti, MILESTONES.md - piano di sviluppo rustico, M0 Setup and baseline, M1 GGUF loader, quant, tokenizer, M10 Docker, packaging e release, M11 Preparazione multi-backend (+72 more)

### Community 21 - "tune.rs"
Cohesion: 0.09
Nodes (39): a_candidate_must_beat_the_noise_to_be_adopted(), Args, Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), chrono_stamp(), cmdline(), code_text() (+31 more)

### Community 22 - "Matrix"
Cohesion: 0.14
Nodes (19): MtpDims, HcMixWeights, Matrix, Layer, Mixer, Recurrent, Sparse, Model (+11 more)

### Community 23 - "ngram.rs"
Cohesion: 0.10
Nodes (20): ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES, NgramCache (+12 more)

### Community 24 - "tests/qsa.rs"
Cohesion: 0.12
Nodes (27): is_stub(), a_kept_input_gives_the_same_bits(), cases(), f16_bits(), integer_dot(), matvec_bandwidth(), matvec_ids_matches_the_reference_for_every_type(), matvec_matches_the_reference_for_every_type() (+19 more)

### Community 25 - "GgmlType"
Cohesion: 0.12
Nodes (28): entry!, apply_signs(), dot_scaled(), iq1_m_512(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512(), iq3_s_512() (+20 more)

### Community 26 - "GGUF Tests & Splits"
Cohesion: 0.09
Nodes (8): ConfigError, Done, Scheduler<F>, SchedulerConfig, SpecCosts, Work, Decode, Prefill

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.13
Nodes (11): kerr(), u32a(), VIT_MAX_TOKENS, VitDType, BF16, F16, F32, VitGpu (+3 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.13
Nodes (20): Args, run(), a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit(), device_need() (+12 more)

### Community 29 - "warp_sum"
Cohesion: 0.15
Nodes (37): route(), combine(), gated_mean(), init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean(), norm_streams() (+29 more)

### Community 30 - "docs/bench/2026-12-10-kv-64k.md"
Cohesion: 0.06
Nodes (37): Decode @64k 39.97 tok/s (1.37x llama.cpp), GPU thermal throttling 1700 -> 900 MHz after ~45 s, Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Open issue: prefill 3.1x slower than llama.cpp at 64k, Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection (+29 more)

### Community 31 - "EngramParams"
Cohesion: 0.09
Nodes (18): EngramParams, hash_rows(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState, EngramWeights, EngramWeights<'a> (+10 more)

### Community 32 - "Forward"
Cohesion: 0.12
Nodes (32): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), Expert quant types per layer (IQ1_M..IQ3_S, Q4_K at MTP), GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits) (+24 more)

### Community 33 - "instant"
Cohesion: 0.15
Nodes (9): HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range(), sum(), sum_avx2() (+1 more)

### Community 34 - "backend_ops.rs"
Cohesion: 0.14
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 35 - "disk.rs"
Cohesion: 0.12
Nodes (6): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>

### Community 36 - "scheduler/tests.rs"
Cohesion: 0.17
Nodes (38): a_request_with_images_starts_fresh_and_leaves_no_state_behind(), block_drafting_needs_a_drafter(), block_drafts_keep_greedy_output_identical(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot() (+30 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.05
Nodes (28): Value, Array, Bool, F32, F64, I16, I32, I64 (+20 more)

### Community 38 - "prefix.rs"
Cohesion: 0.10
Nodes (22): Prefix, a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED (+14 more)

### Community 39 - "reasoning.rs"
Cohesion: 0.08
Nodes (27): chat_completions(), collect(), budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets() (+19 more)

### Community 40 - "M4 MoE offloading ibrido (CPU RAM + VRAM)"
Cohesion: 0.10
Nodes (22): D-013 GSQ-RCO-IQ3_XXS chosen for speed, Decode time model t = G + ctx + sync + W·(1−hit)/BW_cpu, Decode bound by RAM bandwidth (~15 GB/s effective), Thermal throttling and power profile, Engram / PLE table (per_layer_token_embd, 20.27 GiB Q8_0), GSQ-RCO-IQ3_XXS quant, MTP layer included as blk.40, Qwen4-35B-A3B (qwen4exp MoE) (+14 more)

### Community 41 - "rustico-server/src/tests.rs"
Cohesion: 0.13
Nodes (30): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+22 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.08
Nodes (51): Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), get_rows(), grid_rows(), rms_norm_f32() (+43 more)

### Community 43 - "Device"
Cohesion: 0.08
Nodes (28): ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences, Decisions, ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste, Conseguenze, Decisioni, inflight::Registry and request capture/cancel, Stderr capture into log ring buffer (/api/logs) (+20 more)

### Community 44 - "json"
Cohesion: 0.06
Nodes (31): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+23 more)

### Community 45 - "GraphError"
Cohesion: 0.09
Nodes (3): ModelRunner<'_, 'm, B>, Checkpoint, State

### Community 46 - "Sampler"
Cohesion: 0.13
Nodes (11): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+3 more)

### Community 47 - "backend_ops.rs"
Cohesion: 0.13
Nodes (34): rsycl_matvec_ids(), rsycl_rec(), rsycl_ctx, mmvq(), mmvq_any(), mmvq_dispatch(), quantize_into(), quantize_q8_1() (+26 more)

### Community 48 - "DeviceBuf"
Cohesion: 0.30
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 49 - "SYCL decode profile on B60 (2026-12-17)"
Cohesion: 0.18
Nodes (18): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+10 more)

### Community 50 - "avx2.rs"
Cohesion: 0.15
Nodes (33): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+25 more)

### Community 51 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.11
Nodes (29): an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, Hardware, Auto (+21 more)

### Community 52 - "scalar.rs"
Cohesion: 0.12
Nodes (20): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+12 more)

### Community 53 - "AppState"
Cohesion: 0.14
Nodes (5): GraphError, Backend, Usage, View, Model<'m, B>

### Community 54 - "CHANGELOG"
Cohesion: 0.06
Nodes (34): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Unreleased: chat template/reasoning, vision, profiles, tune (+26 more)

### Community 55 - "SyclBackend"
Cohesion: 0.17
Nodes (30): available(), dot_fn(), available(), detected(), dot_fn(), dot_fn(), DotFn, implementation() (+22 more)

### Community 56 - "rustico-cuda/src/lib.rs"
Cohesion: 0.06
Nodes (30): rsycl_ctx, ev, exec, graph, keep_cols, keep_ready, keep_rows, keep_x (+22 more)

### Community 57 - "Qwen4 Jinja Chat Template (golden fixture)"
Cohesion: 0.15
Nodes (9): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: <|endoftext|> document boundaries (Engram), Golden tokenizer token attributes (ids 248044-248319: CONTROL=8 / UNUSED=2), Golden tokenizer expected ids (plain vs parse_special, llama.cpp) (+1 more)

### Community 58 - "qsa_select"
Cohesion: 0.09
Nodes (32): qsa_attend_combine(), qsa_scores(), qsa_select(), sel_key(), 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`, Con raffreddamento: CPU in modalità performance, ventole al massimo, Confronto con llama.cpp nelle stesse condizioni, Correttezza (+24 more)

### Community 59 - "Cmd"
Cohesion: 0.13
Nodes (12): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), Guard, list(), Live, MAX_TEXT (+4 more)

### Community 60 - "reasoning.rs"
Cohesion: 0.16
Nodes (30): items(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+22 more)

### Community 61 - "2026-12-10-mmvq.it.md"
Cohesion: 0.12
Nodes (19): VRAM expert cache, Router logits wait (host sync), 2026-12-10 — Primo run del modello intero con il MoE ibrido, Conclusioni, Dove va il tempo (run 3, contatori di `CudaBackend::moe_profile`, ~53 ms per token), --expert-stats persisted expert statistics, Hybrid MoE (GPU expert cache + CPU missed experts), CudaBackend::moe_profile (+11 more)

### Community 62 - "tune.rs"
Cohesion: 0.05
Nodes (43): RUSTICO_NVRTC runtime kernel compilation fallback, Test and validation: golden vs llama.cpp, greedy speculative identical, Backend trait (no CUDA types outside rustico-cuda), Golden validation: relative to llama.cpp CUDA vs CPU (D-017), rustico-backend crate, rustico-cpu crate, rustico-cuda crate, rustico-gguf crate (GGUF parser, mmap) (+35 more)

### Community 63 - "rustico-vulkan/src/backend.rs"
Cohesion: 0.09
Nodes (20): gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, shader_of() (+12 more)

### Community 64 - "sys"
Cohesion: 0.09
Nodes (32): TensorInfo, ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), budgets_parse_auto_as_no_limit(), buffers() (+24 more)

### Community 65 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 66 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 67 - "src/model.rs"
Cohesion: 0.20
Nodes (5): ctx_of(), BlockDrafter, Draft, DraftContext, DraftTarget

### Community 68 - "monitor.rs"
Cohesion: 0.14
Nodes (15): advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb(), raw_snapshot() (+7 more)

### Community 69 - "Template Reference Tools"
Cohesion: 0.07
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
Cohesion: 0.12
Nodes (16): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+8 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.16
Nodes (15): global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer (+7 more)

### Community 75 - "rustico"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 76 - "logs.rs"
Cohesion: 0.06
Nodes (37): AGENTS.md (agent instructions), Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench (+29 more)

### Community 77 - "Guida pratica a rustico"
Cohesion: 0.09
Nodes (25): VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet linear attention (30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks), llama.cpp / ggml (reference implementation), MTP multi-token prediction layer (+17 more)

### Community 78 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 79 - "convert_dflash.rs"
Cohesion: 0.12
Nodes (31): a_folder_converts_to_a_gguf_with_the_same_values(), Args, config(), convert(), DflashConfig, Dir, folder(), int() (+23 more)

### Community 80 - "golden_full.rs"
Cohesion: 0.22
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 81 - "inflight.rs"
Cohesion: 0.08
Nodes (15): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+7 more)

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.14
Nodes (13): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Forward::forward_batch, Model::forward_multi, forward_multi_matches_single test (+5 more)

### Community 83 - "docs/bench/hw.md"
Cohesion: 0.07
Nodes (31): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant (+23 more)

### Community 84 - "context"
Cohesion: 0.11
Nodes (9): ChatArgs, CHATML, BATCH, open(), text_arg(), Args, files_of(), run() (+1 more)

### Community 85 - "M5 Engine, API, long context"
Cohesion: 0.15
Nodes (13): ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze (+5 more)

### Community 86 - "Fake"
Cohesion: 0.13
Nodes (4): Fake, FakeError, FakeState, next_cyclic()

### Community 87 - "run.rs"
Cohesion: 0.13
Nodes (6): Args, generate(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, run(), Utf8Stream

### Community 88 - "rustico-vulkan/src/device.rs"
Cohesion: 0.06
Nodes (23): VkBackendError, Host, Vk, coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo (+15 more)

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 90 - "pathbuf"
Cohesion: 0.38
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 91 - "rustico-cuda/src/backend.rs"
Cohesion: 0.04
Nodes (48): HostBytes, Copied, HostBytes<'m>, Mapped, HostOptions, lock_range(), ATTEND_SMEM, ATTEND_SPLIT (+40 more)

### Community 92 - "respond"
Cohesion: 0.11
Nodes (17): Timings, Usage, Kind, Chat, Completion, Piece, Done, Error (+9 more)

### Community 93 - "arc"
Cohesion: 0.09
Nodes (22): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, rustico-cpu kernels/avx512.rs, rustico bench-experts command, avx2/avx512_is_bit_identical_to_scalar tests, Runtime dispatch AVX-512 / AVX2 / scalar (RUSTICO_NO_AVX512) (+14 more)

### Community 94 - "QTensor"
Cohesion: 0.20
Nodes (11): DeltaNetViews, EngramViews, HcMixViews, MoeDims, MoeViews, MtpViews, QsaViews, SharedExpertViews (+3 more)

### Community 95 - "threads.rs"
Cohesion: 0.06
Nodes (40): Web dashboard and playground, Engram n-gram embedding table (20B params), Expert placement: routed experts in RAM, hot in VRAM cache, Decode flow: GPU cached experts + CPU cold experts in parallel, Tiered KV: VRAM / pinned RAM / disk, Long context objective 64k in VRAM, O1 hybrid MoE offloading, Paged and quantized KV cache (f16/q8_0/q4_0) (+32 more)

### Community 96 - "DeltaNetDims"
Cohesion: 0.15
Nodes (17): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights, DeltaNetWeights<'a> (+9 more)

### Community 97 - "rustico-gguf/src/lib.rs"
Cohesion: 0.14
Nodes (16): DEFAULT_ALIGNMENT, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, GgufWriter, PendingTensor, put_str() (+8 more)

### Community 98 - "rustico-quant/src/lib.rs"
Cohesion: 0.19
Nodes (23): block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs(), block_iq4_nl() (+15 more)

### Community 100 - "src/engram.rs"
Cohesion: 0.21
Nodes (9): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+1 more)

### Community 101 - "inspect.rs"
Cohesion: 0.15
Nodes (16): clip(), collapse(), collapse_and_ranges(), fmt_dims(), GIB, md_cell(), MIB, Options (+8 more)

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
Cohesion: 0.24
Nodes (5): DecayLfu, expert_bytes(), main(), run(), Trace

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.13
Nodes (20): ALL, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB, plan() (+12 more)

### Community 107 - "mmvq.cu"
Cohesion: 0.19
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 108 - "paged.rs"
Cohesion: 0.20
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 109 - "Model"
Cohesion: 0.12
Nodes (9): ModelRunner, ModelRunner<'a, 'm, B>, Target, Layer, Mixer, Recurrent, Sparse, Model (+1 more)

### Community 110 - "Piano prestazioni B60"
Cohesion: 0.16
Nodes (19): Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), SYCL/oneAPI backend (rustico-sycl, icpx + FFI), Stop the slower Intel path if < 70% of the other, Per-row bit identity in multi-row kernels, Piano prestazioni B60, Mandatory verifications per item (matvec tests, golden SYCL, clippy, speculative identity, bench), P10 Fit check budget on SYCL/Vulkan, P7 Usabilita e avvio (rustico hw, AOT bmg) (+11 more)

### Community 111 - "2026-12-10-flash-attention.it.md"
Cohesion: 0.06
Nodes (32): bench_block_ops_gpu, 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, CudaOptions::flash_attention, flash_attention_matches test, qsa_flash_* FlashAttention-2 sparse prefill kernel, qsa_tile_blocks, Prestazioni (+24 more)

### Community 112 - "Cmd"
Cohesion: 0.12
Nodes (16): Cli, Cmd, Bench, BenchExperts, ConvertDflash, Describe, Hw, Inspect (+8 more)

### Community 113 - "ChatTemplate"
Cohesion: 0.16
Nodes (9): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, raise_exception_is_reported(), Raised (+1 more)

### Community 114 - "RouterConfig"
Cohesion: 0.12
Nodes (8): rms_norm_f32(), softmax_f32(), qsa_attend_impl(), block_max(), block_sum(), warp_sum(), vit_attention(), vit_layernorm()

### Community 115 - "2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB"
Cohesion: 0.12
Nodes (18): block_scan(), kvc_copy(), kvc_plan(), qsa_tile_blocks(), 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, Kernel, Prestazioni (+10 more)

### Community 116 - "api.rs"
Cohesion: 0.14
Nodes (15): SamplerParams, Request, ChatRequest, CompletionRequest, fields_map_to_params(), GenFields, GenParams, Prompt (+7 more)

### Community 117 - "api.rs"
Cohesion: 0.11
Nodes (17): gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S (+9 more)

### Community 118 - "ngram.rs"
Cohesion: 0.16
Nodes (20): ESIMD + DPAS (XMX) decode kernels, Fused hyper-connections (combine + RMSNorm), MoE block in 4 launches, rows packed per expert, Step graph on Level Zero (record_step_graph), Two-stage lm_head with on-device pick, D-050 F1: 8-token step 2.46x a decode, DQ-2 / D-047 IQ3_XXS plus Q4_0/Q8_0 path, DQ-3 / D-048 ESIMD in a separate library (+12 more)

### Community 119 - "main"
Cohesion: 0.18
Nodes (10): config(), hw(), main(), scan(), tokenize(), best(), device_summary(), DeviceSummary (+2 more)

### Community 120 - "QsaDims"
Cohesion: 0.10
Nodes (23): QsaDims, select_positions(), imrope_equals_neox_for_text_positions(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm(), rms_norm_groups(), rms_norm_groups_per_head() (+15 more)

### Community 121 - "rsycl.cpp"
Cohesion: 0.15
Nodes (7): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, Preprocessor

### Community 122 - "pathbuf"
Cohesion: 0.12
Nodes (17): archs(), compile(), find_nvcc(), inline_includes(), main(), logits(), p1(), sampler_matches_llama_cpp() (+9 more)

### Community 123 - "threads.rs"
Cohesion: 0.15
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 124 - "src/hw.rs"
Cohesion: 0.20
Nodes (16): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+8 more)

### Community 125 - "Rng"
Cohesion: 0.17
Nodes (22): main(), main(), main(), main(), pick(), random_q8_0(), random_weights(), Rng (+14 more)

### Community 126 - "ValueType"
Cohesion: 0.19
Nodes (17): bicubic(), cfg(), clip8(), decode(), flat_image_stays_flat_and_normalizes(), png_roundtrip_decodes(), PRECISION_BITS, PreprocessError (+9 more)

### Community 127 - "2026-12-17-f1-verify.it.md"
Cohesion: 0.15
Nodes (14): Per-expert MoE prefill experiment (discarded), moe_sort counting sort of expert slots, 2026-12-17 — F1 chiusa: esperti letti una volta per esperto, soglia del GEMM a 192, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, Modifiche, mmvq MV_SORTED expert slots grouped by expert, Obiettivo (+6 more)

### Community 128 - "golden_sycl.rs"
Cohesion: 0.26
Nodes (13): apply_hardware(), apply_profile(), Args, device_memory(), disk_tag(), engram_stats_file(), ENGRAM_STATS_ROWS, engram_tag() (+5 more)

### Community 129 - "quant_kernels.rs"
Cohesion: 0.33
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 130 - "scripts/build.sh"
Cohesion: 0.14
Nodes (15): CpuBackend, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-09 — Harness golden dei logit: riferimento CPU contro llama.cpp, Golden logits harness (top-1, KL vs llama.cpp), tests/golden/logits/prompts corpus (7 prompts, 491 tokens), tools/logit-dump, 2026-12-09 — Perplexity su wikitext-2: riferimento CPU contro llama.cpp, APP.md sec.10 criterion (+-1% PPL vs llama.cpp) (+7 more)

### Community 131 - "Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model"
Cohesion: 0.12
Nodes (34): Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure), SYCL device ordering: OpenCL vs Level Zero backends, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-17 — SYCL ahead-of-time compilation for the B60, SYCL ahead-of-time compilation for the B60, 2026-12-17 — Compilazione SYCL in anticipo (AOT) per la B60, Compilazione SYCL AOT per la B60, librsycl.so (+26 more)

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.28
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 133 - "Fake"
Cohesion: 0.13
Nodes (8): split_qwen35(), split_covers_input(), Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE

### Community 134 - "Distribuzione accessi agli esperti e hit rate cache VRAM"
Cohesion: 0.05
Nodes (48): Baseline di riferimento per rustico (quant IQ3_XXS, senza MTP), Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09), Comandi (prima passata), Configurazione, Baseline llama.cpp Qwen4-35B-A3B (2026-12-09), Esperti in VRAM (`-t 8`, contesto vuoto, tg128, `-r 3`), Baseline llama.cpp: >= 30 tok/s @ 64k (M4 exit criterion), llama.cpp --n-cpu-moe (-ncmoe) layer-static expert placement (+40 more)

### Community 135 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.17
Nodes (9): Bigram, EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer (+1 more)

### Community 136 - "drafter.rs"
Cohesion: 0.20
Nodes (7): build(), open(), report(), DFlash, Layer, SchedulerStats, DFlashConfig

### Community 137 - "ADR-001-stack.it.md"
Cohesion: 0.17
Nodes (13): ADR-001 — Stack: Rust + cudarc + kernel `.cu` propri, nessun framework ML nel percorso core, Alternative scartate, Conseguenze, Contesto, cudarc (CUDA driver bindings), Decisione, No ML framework (candle/burn/tch) in core path, Own GGUF parser on memmap2 (zero-copy) (+5 more)

### Community 138 - "rustico-cuda/src/kernels.rs"
Cohesion: 0.10
Nodes (17): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+9 more)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.27
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 140 - "ModelConfig"
Cohesion: 0.16
Nodes (10): EngramConfig, HyperConnConfig, IndexerConfig, LayerKind, Recurrent, SparseAttention, ModelConfig, MoeConfig (+2 more)

### Community 141 - "Plan"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 142 - "iq_buffer.rs"
Cohesion: 0.12
Nodes (17): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+9 more)

### Community 143 - "Piano prestazioni decode SYCL B60"
Cohesion: 0.17
Nodes (20): Da non fare ora: grafo SYCL del decode, XMX joint_matrix, Piano prestazioni decode SYCL B60, P1 Attenzione sparsa a contesto lungo, P2 Pausa host a contesto lungo, P3 output (lm_head) Q6_K, P4 Righe corte Q8_0 8192x256 (hc up), P5 Matvec esperti IQ con tabelle in memoria locale, P6 Matvec medi K-quant e IQ4_XS (+12 more)

### Community 144 - "2026-12-10-decode-sync.it.md"
Cohesion: 0.15
Nodes (11): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`), hostio::UploadRing (pinned ring) (+3 more)

### Community 145 - "2026-12-16-sycl-vulkan-opt.it.md"
Cohesion: 0.17
Nodes (13): Decision D-043: XMX joint_matrix rejected, RUSTICO_SYCL_PROFILE profiling, SYCL tiled GEMM (64x128, local memory, decode in groups of 8), GEMM_MIN_TOKENS 16 -> 192, GEMM_MIN_TOKENS 16 -> 192, 2026-12-17 — rustico against llama.cpp on the Arc Pro B60, 2026-12-17 — rustico contro llama.cpp sulla Arc Pro B60, KHR_coopmat / XMX cooperative matrices (+5 more)

### Community 146 - "SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms"
Cohesion: 0.22
Nodes (18): SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms, IGC __builtin_IB_dp4a_ss (dot_acc is not lowered to dp4a), Matvec Q6_K SYCL a prodotti interi, matvec_bandwidth micro-benchmark test (RUSTICO_MV_BENCH), mmvq integer-dot matvec (q8_1 activations + dp4a), quantize_q8_1 (activation quantization to q8_1 blocks), RUSTICO_SYCL_NO_MMVQ / SyclDevice::set_integer_matvec(false) float fallback, vec_dot_q6_k (port of ggml vec_dot_q6_K_q8_1) (+10 more)

### Community 147 - "encoder.rs"
Cohesion: 0.18
Nodes (17): 2026-12-17 — SYCL split-K matvec on the B60: decode 39.6 → 47.2 tok/s, Speculative decoding bit-for-bit: one-token and multi-token matvec share decoder lane_sum_nt<1>, Correctness, Device busy time 24.3 -> 20.2 ms/token (wall 25.2 -> 21.2), SYCL split-K matvec on B60 (2026-12-17), Regressione Q8_0 8192x256 non diviso: 16.4 -> 19.8 us, Result, Speculative decoding: same output, bit for bit (+9 more)

### Community 148 - "rustico-cli"
Cohesion: 0.38
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 149 - "2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance"
Cohesion: 0.12
Nodes (14): 2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance, Greedy identity, 2026-12-18 — F2: drafter DFlash 2 sulla B60 (SYCL), tok/s e accettazione, Cosa gira sul dispositivo, Dove va il tempo, prossimi passi, Identità greedy, Secondo giro: prodotti raggruppati, attenzione e top-k su un pool (stesso giorno), Test (B60) (+6 more)

### Community 150 - "GgufFile"
Cohesion: 0.18
Nodes (8): GgufFile, EncoderError, Missing, Shape, Size, Type, load(), matches_llama_cpp_on_synthetic_images()

### Community 151 - ".qwen4exp"
Cohesion: 0.33
Nodes (7): ConfigError, Invalid, Missing, Tensor, UnsupportedArch, Meta, Result

### Community 152 - "Workspace"
Cohesion: 0.28
Nodes (10): MtpWs, Taps, Workspace, argmax(), diffs(), forward_multi_matches_single(), lone(), M (+2 more)

### Community 153 - ".qwen4exp"
Cohesion: 0.12
Nodes (16): 1. Che cos'è, 2. Numeri pubblicati sulla B60 (1 scheda) e confronto, 3.10 Serving, 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6), 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe, 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto, 3.4 Hyper-connections fuse, 3.5 lm_head a due stadi e scelta sul dispositivo (+8 more)

### Community 154 - "2026-12-09-cuda-backend.it.md"
Cohesion: 0.10
Nodes (17): 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU, Correttezza (stesso comando), CudaBackend, llama.cpp decode baseline 37.4 tok/s, Osservazioni, RTX 3060 Laptop 6 GB (sm_86), Tempo per op sui pesi reali, Velocità del modello troncato (4 layer + testa) (+9 more)

### Community 155 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.11
Nodes (16): Banda dei pesi (subgroup fissato a 32), Correttezza, Intel Arc Pro B60 (BMG G21, 24 GB), Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan shader matvec_q8_0.comp (32-lane subgroup, subgroupAdd), Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11 (+8 more)

### Community 156 - "Tokenizer"
Cohesion: 0.15
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 157 - "FakeTarget"
Cohesion: 0.35
Nodes (11): a_backend_device_matches_the_host_pass(), causal_rows_ignore_later_rows(), configs_the_arithmetic_does_not_cover_are_refused(), FakeTarget, features(), flat(), pass_matches_an_f64_reference(), Rng (+3 more)

### Community 158 - "dequantize"
Cohesion: 0.20
Nodes (14): bf16_to_f32(), dequantize(), f16_to_f32(), is_supported(), QuantError, SizeMismatch, Unsupported, bf16() (+6 more)

### Community 159 - "AppState"
Cohesion: 0.20
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 160 - "stop.rs"
Cohesion: 0.28
Nodes (13): argmax(), check(), integer_matvec_keeps_the_perplexity(), LAYERS, layers(), model(), run(), SERIAL (+5 more)

### Community 161 - "encoder.rs"
Cohesion: 0.33
Nodes (11): attention(), dot(), gelu(), InputPrep, interpolated_positions(), layer_norm(), linear(), par_chunks() (+3 more)

### Community 162 - "2026-12-17-f1-verify.md"
Cohesion: 0.19
Nodes (11): 2026-12-17 — F1, step 1: multi-token matvec decodes each weight part once, Change, Checks, MvRaw (block pointer for types without decoded form), mmvq pre/dotp per-type interface (decode weight part once), Results, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity (+3 more)

### Community 163 - "THIRD_PARTY.md - Codice e dati di terze parti"
Cohesion: 0.28
Nodes (14): DFlash 2 block drafter (8-token block per pass), D-051 DFlash2 on CPU: 2.84 tokens per step, greedy identical, DQ-1 / D-046 drafter converter to GGUF, F2 DFlash2 drafter (convert, feature tap, chain then tree), THIRD_PARTY.md - Codice e dati di terze parti, B-Line / Xenithium (Apache-2.0), rustico convert-dflash (safetensors → GGUF dflash2), CUDA mmvq.cu port of ggml mul_mat_vec_q (+6 more)

### Community 164 - "2026-12-10-mmq.it.md"
Cohesion: 0.09
Nodes (20): dn_conv(), dn_delta(), 2026-12-10 — Gated DeltaNet a blocchi (ADR-003), 2026-12-10 — Gated DeltaNet a blocchi (ADR-003), ADR-003 chunked Gated DeltaNet, dn_delta_chunked_16_64 kernel, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati (+12 more)

### Community 165 - "Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 166 - "chat.rs"
Cohesion: 0.26
Nodes (8): float_repr_like_python(), generation_tags_become_noops(), NAME, py_float_repr(), RAISED_PREFIX, strip_generation_tags(), tojson(), write_py_json()

### Community 167 - "ADR-006 — Dashboard v2: embedded files, log capture, request registry"
Cohesion: 0.12
Nodes (18): 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought, SYCL decode 25 ms/token breakdown: small Q8_0 matvecs 6.4 ms, SYCL matvec uses all 32 lanes per block, Not measured / still open, RUSTICO_SYCL_PROFILE / RUSTICO_VK_PROFILE per-kernel profiling, Result, SYCL on B60: pp512 468, tg128 39.7 tok/s, Tiled GEMM plus moe_sort per-expert GEMM (+10 more)

### Community 168 - "instant"
Cohesion: 0.24
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 169 - "Modello target: Qwen4-35B-A3B — dump GGUF"
Cohesion: 0.13
Nodes (15): Budget di questo quant (IQ3_XXS GSQ-RCO), Confronto con UD-Q4_K_M (header letto da Hugging Face, 2026-12-09), Dump: Engram (split 2/2), Dump: file principale (split 1/2), Metadata, Metadata, Modello target: Qwen4-35B-A3B — dump GGUF, Scoperte rispetto ad APP.md §3 (+7 more)

### Community 170 - "bench.rs"
Cohesion: 0.29
Nodes (9): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible() (+1 more)

### Community 171 - "Media"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 172 - "2026-12-10-long-context.it.md"
Cohesion: 0.17
Nodes (10): rustico bench (llama-bench style), 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), scripts/needle.py needle-in-a-haystack, `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`, rustico serve, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`) (+2 more)

### Community 173 - "rustico-server/src/vision.rs"
Cohesion: 0.22
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 174 - "decode"
Cohesion: 0.61
Nodes (4): decode(), read_slot(), Reader, Reader<'a>

### Community 175 - "2026-12-17-f2-dflash2-cpu.md"
Cohesion: 0.19
Nodes (13): 2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity, B-Line (reference DFlash implementation), BlockDrafter trait, Command, rustico convert-dflash, Cost on the CPU reference (not the target of F2), DFlash 2 block drafter (RadixArk Qwen4-35B-A3B-Dflash2, BF16 GGUF), Model::enable_taps feature taps (layers 19,23,27,31,35) (+5 more)

### Community 176 - "2026-12-17-f2-dflash2-cpu.it.md"
Cohesion: 0.19
Nodes (13): 2026-12-17 — F2: drafter DFlash 2 sul riferimento CPU, accettazione e identità del greedy, B-Line (reference DFlash implementation), BlockDrafter trait, Comando, rustico convert-dflash, Cosa gira, Costo sul riferimento CPU (non è l'obiettivo di F2), DFlash 2 block drafter (RadixArk Qwen4-35B-A3B-Dflash2, BF16 GGUF) (+5 more)

### Community 177 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 178 - "engram_stats.rs"
Cohesion: 0.28
Nodes (5): load(), MAGIC, round_trip_halves_counts_and_checks_the_tag(), save(), VERSION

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

### Community 183 - "Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1)"
Cohesion: 0.28
Nodes (9): Decision D-004 (Engram on NVMe), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), GGUF split files (split.no/split.count/split.tensors.count), rustico-gguf parser, rustico inspect command, per_layer_token_embd.weight (128x160003584 Q8_0, 21.76 GB), Engram/PLE projection tensors at blk.1 (ple_key, ple_value, ple_conv1d, ple_norm_*), Split 2/2 tensor table (Engram) (+1 more)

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
Cohesion: 0.14
Nodes (12): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, ADR-005 Intel path threshold, Correttezza (+4 more)

### Community 188 - "Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60"
Cohesion: 0.15
Nodes (13): Decisioni (prese il 2026-12-17), F0 — Misura comune e tetti (prerequisito, piccolo) — fatto 2026-12-17, F1 — Verifica multi-riga economica (sblocca lo speculative), F2 — Drafter a blocchi DFlash2 (la leva più grande, ×1,8–2,6 attesi), F3 — Kernel di decode per Xe2 (ESIMD + DPAS, fusioni), F4 — Campionamento e lm_head sul dispositivo, F5 — Grafo del passo su Level Zero (rivedere D-045), F6 — Prefill con XMX (obiettivo ≥ 3.000 tok/s) (+5 more)

### Community 189 - "golden_full.rs"
Cohesion: 0.26
Nodes (6): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats

### Community 190 - "golden_dequant.rs"
Cohesion: 0.24
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 191 - "gpus"
Cohesion: 0.29
Nodes (5): gpus(), rsycl_device_backend(), rsycl_device_count(), rsycl_device_mem(), rsycl_device_name()

### Community 192 - ".from_gguf"
Cohesion: 0.18
Nodes (8): Result, TokenizerError, Invalid, Missing, Unsupported, byte_to_char_table(), CATEGORY_RANGES, WHITESPACE

### Community 194 - "2026-12-17-f1-iq4xs.it.md"
Cohesion: 0.33
Nodes (6): 2026-12-17 — F1, passo 1: il matvec multi-token decodifica ogni parte dei pesi una volta, Modifica, MvRaw (block pointer for types without decoded form), mmvq pre/dotp per-type interface (decode weight part once), Risultati, Verifiche

### Community 195 - "Tokenizer"
Cohesion: 0.25
Nodes (4): Bpe, Symbol, TokenId, Tokenizer

### Community 196 - "Iq4Part"
Cohesion: 0.33
Nodes (6): Iq4Part, d, ls, qb, vx, vy

### Community 197 - "Golden logits harness"
Cohesion: 0.18
Nodes (9): Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn), Golden prompt: numbers and digits, Golden prompt: multilingual / multi-script (DE, ES, ZH, FR, emoji, RU), docs/bench/2026-12-09-golden-logits.md, Golden logits harness, rustico-cpu golden_logits test (+1 more)

### Community 198 - "rustico-gguf/src/lib.rs"
Cohesion: 0.18
Nodes (11): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte) (+3 more)

### Community 200 - "vec_dot_q8_0"
Cohesion: 0.67
Nodes (4): mmvq_shape(), vec_dot_q8_0(), Cosa è cambiato, What changed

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
Cohesion: 0.18
Nodes (19): 1. Decode roofline (OpenCL, depth 0, 64 tokens), 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan), 2. Cost of verifying k tokens, 3. Client-side speed, Checks, D-049: batching changed text on SYCL (rows sent to GEMM), fixed, Decode roofline: 2.286 GB weights/token, 213 GB/s (47% of peak), ~200 tok/s ceiling, DFlash2 drafter acceptance (2.6-5.4 tokens/step) (+11 more)

### Community 208 - "rustico-quant/src/tables.rs"
Cohesion: 0.20
Nodes (9): IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS (+1 more)

### Community 209 - "Policy"
Cohesion: 0.20
Nodes (3): Lru, Policy, Static

### Community 210 - "Buffer"
Cohesion: 0.17
Nodes (3): Buffer, VkDevice, Pipeline

### Community 211 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 212 - "docs/bench/baseline-llamacpp.md"
Cohesion: 0.04
Nodes (57): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, Expert VRAM cache with LFU decay policy, CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention) (+49 more)

### Community 213 - "VRAM only via memory planner respecting --vram-budget"
Cohesion: 0.22
Nodes (8): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, test gpu_matches_cpu, GPU vision encoder (cuBLAS f32 SGEMM + vision.cu, mmproj BF16), Tempi, Tempi

### Community 214 - "SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)"
Cohesion: 0.13
Nodes (25): 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s, Checks, Device time per call, SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s), IQ grids in local memory (tried, dropped), 2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s, Matvec esperti SYCL a prodotti interi per i tipi IQ, Modello (+17 more)

### Community 215 - "golden_backend.rs"
Cohesion: 0.70
Nodes (4): argmax(), batched_backend_equals_reference(), model(), same_bits()

### Community 216 - "Vulkan B60 Q8_0 matvec"
Cohesion: 0.22
Nodes (8): TokenType, Byte, Control, Normal, Undefined, Unknown, Unused, UserDefined

### Community 217 - "vulkan-spike"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 218 - "No allocation in decode hot path"
Cohesion: 0.12
Nodes (13): golden_gpu test, 2026-12-09 — `rustico-cuda`: memory pool e trasferimenti, cuMemAllocAsync stream-ordered allocation, OutOfBudget error, rustico VRAM memory pool, 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`), Memory planner (inspect --vram-budget), Osservazioni (+5 more)

### Community 219 - "VRAM only via memory planner respecting --vram-budget"
Cohesion: 0.22
Nodes (9): 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39), 2. Calibrazione su llama.cpp, 3. Proiezione per rustico @ 64k, 4. Conclusioni, 5. Aggiornamento: hit rate misurato (stesso giorno), 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M, Budget del decode con le misure reali (2026-12-09), Peso di ogni leva (IQ3_XXS, punto medio hit 30%, BW 16 → 24.8 ms, 40.3 tok/s) (+1 more)

### Community 222 - "KPart"
Cohesion: 0.25
Nodes (8): KPart, bq8_offset, d, dmin, iq, m, sc, v

### Community 223 - "golden.rs"
Cohesion: 0.44
Nodes (7): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer()

### Community 224 - "ConfigError"
Cohesion: 0.39
Nodes (6): ConfigError, Deepstack, Key, NotMmproj, Projector, reads_the_qwen4_mmproj()

### Community 225 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.25
Nodes (8): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Contesto, Decisione proposta, Fasce hardware, Opzioni di stack, Rischi

### Community 226 - "attend"
Cohesion: 0.50
Nodes (5): attend(), floats(), select(), upload(), words()

### Community 227 - ".partition_special"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 228 - ".from_bytes"
Cohesion: 0.33
Nodes (5): R, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 229 - "ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`"
Cohesion: 0.33
Nodes (7): hc_combine(), ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`, Alternative scartate, Conseguenze, Contesto, Decisione, Note di implementazione (2026-12-09)

### Community 230 - "2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192"
Cohesion: 0.40
Nodes (5): 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192, Changes, Checks, Results, Target

### Community 231 - "2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s, Modello, Tempo del dispositivo per chiamata, Una correzione: la quantizzazione q8_1 sul dispositivo, Verifiche

### Community 232 - "2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)"
Cohesion: 0.29
Nodes (7): 1. Roofline del decode (OpenCL, profondità 0, 64 token), 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line), 2. Costo della verifica di k token, 3. Velocità vista dal client, Profilo di un passo da 8 token (OpenCL, 4 passi), Strumenti aggiunti, Verifiche

### Community 233 - "Trace"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 234 - "Cfg"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 235 - "2026-12-11-vulkan-model-b60.it.md"
Cohesion: 0.20
Nodes (9): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), golden_vk test (4-layer truncated model vs CpuBackend), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11, RUSTICO_VK_PROFILE / RUSTICO_VK_STATS profiling, Vulkan tiled GEMM gemm_<type> (64x64, fused dequant) (+1 more)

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

### Community 243 - "2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement"
Cohesion: 0.40
Nodes (4): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, Reading, Speed

### Community 244 - "Codice e dati di terze parti"
Cohesion: 0.29
Nodes (7): B-Line / Xenithium — Apache License 2.0, Chat template di Qwen4-35B-A3B, Codice e dati di terze parti, Dipendenze Rust, Drafter DFlash 2 per Qwen4-35B-A3B (RadixArk) — Apache License 2.0, Immagine Docker, llama.cpp / ggml — MIT License, Copyright (c) 2023-2026 The ggml authors

### Community 245 - "2026-12-17 — Matvec Q6_K SYCL a prodotti interi sulla B60: `output` 2,40 → 1,14 ms"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q6_K SYCL a prodotti interi sulla B60: `output` 2,40 → 1,14 ms, Cosa è cambiato, Micro-benchmark, Modello, Verifiche

### Community 246 - "2026-12-11-tune-coding-quick.it.md"
Cohesion: 0.40
Nodes (3): 2026-12-11 — `rustico tune --profile coding --quick`, 2026-12-11 — `rustico tune --profile coding --quick`, rustico tune --profile coding --quick

### Community 248 - "2026-12-17 — SYCL Q6_K matvec with integer dot products on the B60: `output` 2.40 → 1.14 ms"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q6_K matvec with integer dot products on the B60: `output` 2.40 → 1.14 ms, Checks, Micro-benchmark, Model, What changed

### Community 249 - "Q8Part"
Cohesion: 0.50
Nodes (4): Q8Part, d, iqs, w

### Community 250 - "2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s, Accuracy, Checks, Device time per call, Model

### Community 251 - "Weights read per token: 378 MB experts + 1914 MB VRAM"
Cohesion: 0.67
Nodes (3): Weights read per token: 378 MB experts + 1914 MB VRAM, Experts read per decode token ~378 MB, Memory budget by tensor role (routed experts 11.70 GiB)

### Community 252 - "SYCL backend: installation and testing (M13)"
Cohesion: 0.40
Nodes (5): 1. Install oneAPI (Ubuntu / Pop!_OS 24.04), 2. Build and test, 3. Try the model (after the spike), 4. Notes from the first run on the B60 (2026-12-16), SYCL backend: installation and testing (M13)

### Community 253 - "reference/dflash.rs"
Cohesion: 0.11
Nodes (16): berr(), Bufs, DFlash<'a, Host>, dot(), DraftDevice, ensure(), Host, matmul() (+8 more)

## Knowledge Gaps
- **571 isolated node(s):** `DFlash<'a, Host>`, `Entry<P, C>`, `Slot<S, C>`, `Shape`, `Config` (+566 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1723 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **32 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `M13 Backend SYCL per Intel Xe2` connect `ngram.rs` to `THIRD_PARTY.md - Codice e dati di terze parti`, `PROGRESS.md - stato di avanzamento rustico`, `ADR-006 — Dashboard v2: embedded files, log capture, request registry`, `M4 MoE offloading ibrido (CPU RAM + VRAM)`, `Piano prestazioni B60`, `Piano prestazioni decode SYCL B60`, `SYCL decode profile on B60 (2026-12-17)`, `encoder.rs`, `MILESTONES.md - Piano di sviluppo`, `tune.rs`?**
  _High betweenness centrality (0.159) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `DFlash<'a, Host>`, `Entry<P, C>`, `Slot<S, C>` to the rest of the system?**
  _571 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.06025641025641026 - nodes in this community are weakly interconnected._
- **Why does `GgmlType` connect `CPU Backend` to `CudaBackend`, `quant_kernels.rs`, `router_tests.rs`, `blocks.cu`, `Matrix`, `GgufFile`, `GgmlType`, `Scheduler Core`, `dequantize`, `encoder.rs`, `Scheduler Tests`, `SyclBackend`, `golden_dequant.rs`, `rustico-vulkan/src/backend.rs`, `sys`, `Expert Sim Deps`, `convert_dflash.rs`, `rustico-cuda/src/backend.rs`, `QTensor`, `rustico-gguf/src/lib.rs`, `rustico-quant/src/lib.rs`, `src/engram.rs`, `inspect.rs`, `QsaDims`?**
  _High betweenness centrality (0.121) - this node is a cross-community bridge._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.06529209621993128 - nodes in this community are weakly interconnected._
- **Why does `MILESTONES.md - Piano di sviluppo` connect `MILESTONES.md - Piano di sviluppo` to `PROGRESS.md - stato di avanzamento rustico`, `M4 MoE offloading ibrido (CPU RAM + VRAM)`, `ADR-001-stack.it.md`, `Device`, `logs.rs`, `GUIDA.it.md`, `M5 Engine, API, long context`, `ngram.rs`, `docs/bench/2026-12-10-kv-64k.md`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._