# Graph Report - piano-cuda  (2026-12-18)

## Corpus Check
- 397 files · ~548,215 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 87 file(s) not represented in the graph (top: .comp 52, .bin 17, (none) 7)

## Summary
- 6421 nodes · 14963 edges · 264 communities (230 shown, 34 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 858 edges (avg confidence: 0.83)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4dae03cb`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- VulkanBackend
- mount
- rustico-sycl/src/lib.rs
- Milestones & Bench Docs
- MMVQ & Quant Kernels
- PROGRESS.md — Stato di avanzamento di rustico
- docs/tecnica.html
- Device
- quant.rs
- router_tests.rs
- blocks.cu
- threads.rs
- KPart
- GGUF Values
- Model Spec Doc
- scheduler.rs
- scheduler.rs
- CPU Backend
- mmq.cu
- Session log (most recent on top)
- GgmlType
- Sampler
- Backend
- rustico-cuda/src/lib.rs
- GgmlType
- GgufModel
- rustico-sycl/src/lib.rs
- Scheduler Core
- warp_sum
- Forward
- rsycl.cpp
- Forward
- rustico-cuda/src/lib.rs
- scalar.rs
- backend_ops.rs
- reasoning.rs
- preprocess.rs
- golden_blocks.rs
- MemPool
- gpu.rs
- plan.rs
- Scheduler Tests
- Device
- M16 Dashboard v2: log, playground interattivo, ispezione richieste
- GraphError
- DeviceBuf
- backend_ops.rs
- logs.rs
- rustico-model/src/tests.rs
- hardware.rs
- State
- scalar.rs
- rsycl_ctx
- blocks.cu
- SyclBackend
- rustico-cuda/src/lib.rs
- golden.rs
- kernels/experts.rs
- Cmd
- reference/mod.rs
- Guida pratica a rustico
- Guida pratica a rustico
- DeviceBuf
- M5 scheduler (slots, continuous batching, chunked prefill)
- Fake
- router_tests.rs
- RawCtx
- DeltaNetDims
- Template Reference Tools
- bench_experts.rs
- mmq.cu
- RawCtx
- rustico-cuda/src/backend.rs
- Backend trait (no CUDA types outside rustico-cuda)
- ADR-004-second-backend.it.md
- logs.rs
- rustico-quant/src/lib.rs
- respond
- rustico-vulkan/src/backend.rs
- docs/bench/hw.md
- inflight.rs
- CUDA Pool Bench Doc
- Voci in ordine di priorità
- MemPool
- Decode Budget with Real Measurements
- ChatTemplate
- inspect.rs
- rustico-quant/src/lib.rs
- 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`
- pathbuf
- advice.rs
- M13 Backend SYCL per Intel Xe2
- arc
- Sampler Reference Tool
- threads.rs
- random_weights
- monitor.rs
- Buffer
- MILESTONES.md - Piano di sviluppo
- HostBuffer
- arc
- threads.rs
- advice.rs
- Check Script
- 2026-12-10-kv-q4-paged.it.md
- rustico-gguf/src/tests.rs
- Value
- iq_buffer.rs
- Sampler Ref Build
- src/hw.rs
- Correct Before Fast
- QuantType
- 2026-12-10-kv-64k.it.md
- RouterConfig
- serve.rs
- GridPart
- api.rs
- ngram.rs
- 2026-12-11-speculative-ngram.it.md
- quant.cu
- golden_gpu.rs
- graph.rs
- docs/GUIDA.md
- rustico-sycl/src/kernels.rs
- docs/bench/2026-12-10-cpu-experts.md
- ValueType
- .qwen4exp
- golden_sycl.rs
- piano-b-line.md
- scripts/build.sh
- QTensor
- rustico-server/src/lib.rs
- ModelConfig
- pathbuf
- Type
- Tokenizer
- docs/bench/2026-12-10-kv-64k.md
- SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- arc
- SyclDevice
- GgufWriter
- Golden logits harness
- 3. Da dove viene la velocità di B-Line
- THIRD_PARTY.md - Codice e dati di terze parti
- 2026-12-09-cuda-backend.it.md
- encoder.rs
- SYCL split-K matvec on B60 (2026-12-17)
- act_dump.cpp
- M5 Engine, API e contesti lunghi
- chatopts.rs
- golden_sycl.rs
- Flags
- ADR-001-stack.it.md
- 2026-12-16 — Decode workspace: what the pool costs per token
- Tokenizer
- docs/bench/2026-12-16-sycl-vulkan-opt.md
- Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni
- Modello target: Qwen4-35B-A3B — dump GGUF
- stop.rs
- Media
- run.rs
- rustico-server/src/vision.rs
- steps
- docs/adr/ADR-005-intel-stack.md
- 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)
- ADR-006 — Dashboard v2: embedded files, log capture, request registry
- HcDims
- 2026-12-18 — C1b: the expert cache lends VRAM to big prefill passes (RTX 3060 Laptop 6 GB)
- 2026-12-18 — C5: MTP with a confidence threshold on CUDA — no gain on 6 GB (RTX 3060 Laptop)
- RouterConfig
- 2026-12-18 — C0: CUDA baseline and verify-pass cost (RTX 3060 Laptop 6 GB)
- Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL
- 4. Primo avvio
- 2026-12-18 — C2: the CPU computes the uncached experts few prompt tokens use (RTX 3060 Laptop 6 GB)
- 2026-12-10-long-context.it.md
- 2026-12-11-cpu-experts-q4km.it.md
- Golden logits CPU reference vs llama.cpp
- Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60
- 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)
- 2026-12-18 — Start-up CPU calibration: what it decides, how it moves, and what it does to A/B runs (RTX 3060 Laptop 6 GB)
- GgufHeader
- engram_stats.rs
- Result
- Intel Arc Pro B60 (BMG G21, 24 GB)
- 2026-12-16-sycl-model-b60.it.md
- Misure hardware macchina di riferimento
- Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60
- ggml_round.rs
- 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)
- q8_pair
- Speculative decoding con drafter n-gram (M7, prima parte)
- decode
- SYCL backend: installation and testing (M13)
- rustico-tokenizer/src/tests.rs
- 2026-12-10-scheduler.it.md
- QuantType
- THIRD_PARTY.md
- Iq1mPart
- 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB
- rustico
- ngram_build.rs
- docs/bench/expert-access.md
- 2026-12-16 — Decode workspace: what the pool costs per token
- 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s
- CHANGELOG
- stop.rs
- 2026-12-18 — C9: sm_86 switches — two already present, three not buildable to a measurable gain here
- path
- golden_sampler.rs
- VramPeak
- VRAM only via memory planner respecting --vram-budget
- rustico tune coding quick
- 2026-12-18-c8-cuda-graphs.md
- Vulkan B60 Q8_0 matvec
- No allocation in decode hot path
- rustico tune coding quick
- Vulkan B60 Q8_0 matvec
- vulkan-spike
- rustico-cuda/tests/multi_seq.rs
- 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)
- Trace
- Cfg
- Golden logits CPU reference vs llama.cpp
- 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download
- 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente
- 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s
- Backend SYCL: installazione e prova (M13)
- dequant_ref.c
- 2026-12-11-tune-coding-quick.it.md
- 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s
- 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s
- SYCL backend: installation and testing (M13)
- sys
- build.sh script
- Measured rustico CUDA state (decode, prefill, verify cost)
- check.sh
- VramPeak
- Entry<P, C>
- Workspace<B>
- CUDA memory pool bench
- Chunked Gated DeltaNet bench
- CPU expert kernels UD-Q4_K_M (M14b)
- Greedy speculative identity check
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
5. `WeightError` - 94 edges
6. `DeviceBuf` - 77 edges
7. `SyclBackend` - 75 edges
8. `QsaDims` - 72 edges
9. `VulkanBackend` - 70 edges
10. `PROGRESS.md — Stato di avanzamento di rustico` - 70 edges

## Surprising Connections (you probably didn't know these)
- `Change` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-iq4xs.md → crates/rustico-sycl/cpp/rsycl.cpp
- `Modifica` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-iq4xs.it.md → crates/rustico-sycl/cpp/rsycl.cpp
- `Changes` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-verify.md → crates/rustico-sycl/cpp/rsycl.cpp
- `Modifiche` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-verify.it.md → crates/rustico-sycl/cpp/rsycl.cpp
- `F1 — Verifica multi-riga economica (sblocca lo speculative)` --references--> `mmvq()`  [INFERRED]
  docs/piano-b-line.md → crates/rustico-sycl/cpp/rsycl.cpp

## Import Cycles
- 1-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/backend.rs`
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-cpu/src/kernels/experts.rs -> crates/rustico-cpu/src/kernels/experts.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 1-file cycle: `crates/rustico-cpu/src/reference/mod.rs -> crates/rustico-cpu/src/reference/mod.rs`
- 2-file cycle: `crates/rustico-backend/src/lib.rs -> crates/rustico-backend/src/tensor.rs -> crates/rustico-backend/src/lib.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`
- 2-file cycle: `crates/rustico-cpu/src/backend.rs -> crates/rustico-cpu/src/lib.rs -> crates/rustico-cpu/src/backend.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/device.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/device.rs`
- 2-file cycle: `crates/rustico-cuda/src/kernels.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/kernels.rs`
- 2-file cycle: `crates/rustico-engine/src/lib.rs -> crates/rustico-engine/src/stop.rs -> crates/rustico-engine/src/lib.rs`

## Hyperedges (group relationships)
- **Dashboard v2 / M16 sessions (web UI, logs, slots, sensors, refresh, shutdown)** — milestones_m16, progress_s_2026_12_16_dashv2, progress_s_2026_12_16_slots, progress_s_2026_12_16_sensors, progress_s_2026_12_17_refresh, progress_s_2026_12_17_shutdown [EXTRACTED 0.95]
- **APP.md section 3 vs real GGUF discoveries** — docs_model_qwen4_35b_a3b_app_md_section3, docs_model_qwen4_35b_a3b_engram_ple, docs_model_qwen4_35b_a3b_mtp_nextn_layer, docs_model_qwen4_35b_a3b_attention_layer_layout, docs_model_qwen4_35b_a3b_deltanet, docs_model_qwen4_35b_a3b_hyper_connections, docs_model_qwen4_35b_a3b_indexer, docs_model_qwen4_35b_a3b_rope_sections [EXTRACTED 1.00]
- **B60 performance plan steps P1-P7 (qsa, Q6_K, Q8_0 rows, IQ experts, K-quants, AOT, graph)** — docs_bench_2026_12_17_sycl_qsa_doc, docs_bench_2026_12_17_sycl_q6k_doc, docs_bench_2026_12_17_sycl_q8_rows_doc, docs_bench_2026_12_17_sycl_iq_experts_doc, docs_bench_2026_12_17_sycl_kquants_doc, docs_bench_2026_12_17_sycl_aot_doc, docs_bench_2026_12_17_sycl_graph_probe_doc [EXTRACTED 1.00]
- **B60 SYCL decode performance series (profile, split-K, plan)** — docs_bench_2026_12_17_sycl_decode_profile_doc, docs_bench_2026_12_17_sycl_splitk_doc, docs_piano_prestazioni_b60_doc, progress_s_2026_12_17_profile, progress_s_2026_12_17_splitk [EXTRACTED 1.00]
- **B-Line parity plan phases F0-F7** — docs_piano_b_line_f0, docs_piano_b_line_f1, milestones_f2_dflash2_drafter, docs_piano_b_line_f3, docs_piano_b_line_f4, docs_piano_b_line_f5, docs_piano_b_line_f6, docs_piano_b_line_f7 [EXTRACTED 1.00]
- **Backend trait implementations (CPU reference, CUDA, block ops)** — app_backend_trait, docs_adr_adr_002_backend_trait_block_level_ops, app_rustico_cpu, app_rustico_cuda [EXTRACTED 1.00]
- **C4 verification kernel techniques** — docs_piano_cuda_mv_sorted_grouped_experts, docs_piano_cuda_mmvq_il, docs_piano_cuda_qsa_rows [EXTRACTED 1.00]
- **Cheap verification enables speculative drafters (C4 -> C5/C6 via r)** — docs_piano_cuda_c4_cheap_verify, docs_piano_cuda_verify_cost_ratio_r, docs_piano_cuda_c5_mtp_confidence, docs_piano_cuda_c6_dflash2_cuda [EXTRACTED 1.00]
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
- **Splitting missing experts between CPU and GPU/PCIe** — docs_piano_cuda_c2_prefill_cpu_share, docs_piano_cuda_c3_pcie_share, docs_piano_cuda_cpu_experts_pool, crates_rustico_cuda_src_experts [INFERRED 0.85]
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
- **Speculative decoding drafters (n-gram, MTP, DFlash 2) with greedy identity** — docs_bench_2026_12_11_speculative_ngram_it_ngram_drafter, docs_bench_2026_12_11_speculative_ngram_it_mtp_drafter, docs_bench_2026_12_11_speculative_ngram_it_speccosts, docs_bench_2026_12_11_speculative_ngram_it_rollback [INFERRED 0.85]
- **SYCL integer-dot matvec family (q8_1 activations, shape-only rule)** — docs_bench_2026_12_17_sycl_q6k_mmvq_integer_dot_matvec, docs_bench_2026_12_17_sycl_q8_rows_mmvq_template, docs_bench_2026_12_17_sycl_iq_experts_rsycl_mmvq_ids, docs_bench_2026_12_17_sycl_q6k_vec_dot_q6_k, docs_bench_2026_12_17_sycl_q8_rows_vec_dot_q8_0, docs_bench_2026_12_17_sycl_iq_experts_vec_dot_iq_types, docs_bench_2026_12_17_sycl_q6k_quantize_q8_1, docs_bench_2026_12_17_sycl_kquants_mmvq_types [INFERRED 0.85]
- **Speculative identity chain on SYCL (rollback snapshots, shared decoder, bit-exact multi-token)** — progress_d_044, progress_specsycl, docs_bench_2026_12_17_sycl_splitk_bitexact [INFERRED 0.85]
- **Tokenizer golden fixtures vs llama.cpp** — tests_golden_tokenizer_expected_expected_token_ids, tests_golden_tokenizer_attrs_token_attributes, tests_golden_tokenizer_expected_special_token_parsing [INFERRED 0.95]

## Communities (264 total, 34 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.06
Nodes (18): AttentionState, CudaBackend, DeltaNetState, EngramState, EngramWeights, GpuExpert, grid2(), invalid() (+10 more)

### Community 1 - "VulkanBackend"
Cohesion: 0.07
Nodes (29): Rope, bytes_f32(), DeltaSnaps, DevMoe, EngramSnaps, f32_bytes(), GEMM_MIN_TOKENS, other() (+21 more)

### Community 2 - "mount"
Cohesion: 0.07
Nodes (85): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+77 more)

### Community 3 - "rustico-sycl/src/lib.rs"
Cohesion: 0.06
Nodes (50): Call, CTX, device_backend(), device_memory(), devices(), FLUSH_EVENTS, FREES, LONG_GAP_NS (+42 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (63): rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), rustico_cpu::CpuBackend, CpuExperts AVX2 expert FFN kernels (Q8_K activations), CudaBackend, CudaOptions (kv_host, kv_cache_blocks, max_ctx), D-002 Esperti non in cache calcolati su CPU in decode, streaming GPU in prefill (+55 more)

### Community 5 - "MMVQ & Quant Kernels"
Cohesion: 0.05
Nodes (55): EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageTower, VRAM_BUDGET, main(), ConfigError (+47 more)

### Community 6 - "PROGRESS.md — Stato di avanzamento di rustico"
Cohesion: 0.04
Nodes (65): Tiered KV: VRAM / pinned RAM / disk, Prefix/KV cache tiers L0 VRAM, L1 RAM, L2 disk, K/V rows in mapped pinned RAM (--kv-offload), Cache tiers: expert cache, prefix L1/L2, Engram, slots, M13 GEMM a tile per prefill: pp512 25.8 -> 468 tok/s; joint_matrix XMX scartato (D-043), Intel Arc Pro B60 (BMG G21, Thunderbolt), B-Line (fork Apache-2.0 di Xenithium, C++20/SYCL/ESIMD), B-Line F0: roofline del decode e costo della verifica (+57 more)

### Community 7 - "docs/tecnica.html"
Cohesion: 0.08
Nodes (32): Web dashboard and playground, Expert placement: routed experts in RAM, hot in VRAM cache, Decode flow: GPU cached experts + CPU cold experts in parallel, Long context objective 64k in VRAM, O1 hybrid MoE offloading, Paged and quantized KV cache (f16/q8_0/q4_0), Prefill expert streaming with double buffering, Router to upstream engines (llama.cpp, vLLM, Ollama) (+24 more)

### Community 8 - "Device"
Cohesion: 0.04
Nodes (16): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), pinned_bytes(), PINNED_NOW (+8 more)

### Community 9 - "quant.rs"
Cohesion: 0.06
Nodes (57): is_stub(), a_kept_input_gives_the_same_bits(), cases(), f16_bits(), integer_dot(), matvec_bandwidth(), matvec_ids_matches_the_reference_for_every_type(), matvec_matches_the_reference_for_every_type() (+49 more)

### Community 10 - "router_tests.rs"
Cohesion: 0.10
Nodes (25): block(), BlockFile, Counters, damaged_or_foreign_files_are_misses(), DiskCache, DiskStats, encode(), EXT (+17 more)

### Community 11 - "blocks.cu"
Cohesion: 0.04
Nodes (97): Vision usage: describe and image_url data URLs, Trait Backend (CpuBackend / CudaBackend), M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti, MILESTONES.md - piano di sviluppo rustico, M0 Setup, ricognizione e baseline, M10 Docker, packaging e release, M11 Preparazione multi-backend, M12 Backend Vulkan e stack Intel (+89 more)

### Community 12 - "threads.rs"
Cohesion: 0.11
Nodes (34): Kernels, Blas, dequant(), dequant_view(), has_mmq(), has_mmvq(), is_supported(), matmul() (+26 more)

### Community 13 - "KPart"
Cohesion: 0.09
Nodes (32): dp4a(), iq1_m_dotp(), iq2_two_scales_dotp(), iq2_xxs_dotp(), iq3_s_dotp(), iq3_xxs_dotp(), iq4_values(), iq4_xs_dotp() (+24 more)

### Community 14 - "GGUF Values"
Cohesion: 0.17
Nodes (37): a_request_with_images_starts_fresh_and_leaves_no_state_behind(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass(), drain(), failed_forward_reports_and_frees_the_slot(), finished_requests_feed_the_ngram_cache(), goes_back_to_the_prompt_checkpoint() (+29 more)

### Community 15 - "Model Spec Doc"
Cohesion: 0.05
Nodes (52): Unreleased changes (Vulkan, reasoning, vision, profiles, tune), D-022 DeltaNet recurrence deferred chunked form, Gated DeltaNet chunked WY form (dn_delta_chunked), Re-evaluating D-013 with real UD-Q4_K_M header, D-013 GSQ-RCO-IQ3_XXS chosen for speed, Decode time model t = G + ctx + sync + W·(1−hit)/BW_cpu, Decode bound by RAM bandwidth (~15 GB/s effective), Decode Speed Levers (expert cache, sparse attention, CPU kernels, hugepages) (+44 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.12
Nodes (7): Result, VkAttnState, Other, VkBuf, VkDeltaState, VkEngramState, VulkanBackend

### Community 17 - "scheduler.rs"
Cohesion: 0.05
Nodes (46): Active, CacheMetrics, Client, collect(), Event, Error, Logprobs, Started (+38 more)

### Community 18 - "CPU Backend"
Cohesion: 0.12
Nodes (29): DetokenizeRequest, TokenizeRequest, ApiError, auth(), cache_json(), cache_stats(), chat_completions(), completions() (+21 more)

### Community 19 - "mmq.cu"
Cohesion: 0.06
Nodes (23): VkBackendError, Host, Vk, coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo (+15 more)

### Community 20 - "Session log (most recent on top)"
Cohesion: 0.07
Nodes (36): Expert VRAM cache with LFU decay policy, rustico run on CPU Reference Graph, CPU Reference Graph (rustico_cpu::reference::model, f64 accumulation), set_threads (row-split matvec threading), Decode at 64k 39.97 tok/s with cooling (1.37x llama.cpp 29.11), llama.cpp --n-cpu-moe static layer cache (+23% at short ctx, +12% @64k), M4 exit criterion: >= 30 tok/s @ 64k on IQ3_XXS, Thermal protocol: Performance profile, 180 s cooldown, A/B alternation (+28 more)

### Community 21 - "GgmlType"
Cohesion: 0.04
Nodes (38): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+30 more)

### Community 22 - "Sampler"
Cohesion: 0.08
Nodes (16): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, enabled(), Matrix<'a>, matvec_and_swiglu() (+8 more)

### Community 23 - "Backend"
Cohesion: 0.05
Nodes (7): AttentionMark, Backend, DeviceReport, EngramMark, Heatmap, QsaDims, Spec

### Community 24 - "rustico-cuda/src/lib.rs"
Cohesion: 0.08
Nodes (11): Candidate, error(), Health, Router, secs(), splitmix(), Target, Local (+3 more)

### Community 25 - "GgmlType"
Cohesion: 0.10
Nodes (37): a_candidate_must_beat_the_noise_to_be_adopted(), Args, Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), chrono_stamp(), cmdline(), code_text() (+29 more)

### Community 26 - "GgufModel"
Cohesion: 0.15
Nodes (18): QTensor<'m>, ViewError, Missing, Shape, views_check_sizes_and_split_matrices(), GgufModel, check(), load() (+10 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.09
Nodes (21): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+13 more)

### Community 28 - "Scheduler Core"
Cohesion: 0.06
Nodes (40): Per-expert MoE prefill experiment (discarded), moe_sort counting sort of expert slots, 2026-12-17 — F1, step 1: multi-token matvec decodes each weight part once, Change, Checks, 2026-12-17 — F1, passo 1: il matvec multi-token decodifica ogni parte dei pesi una volta, Modifica, MvRaw (block pointer for types without decoded form) (+32 more)

### Community 29 - "warp_sum"
Cohesion: 0.08
Nodes (19): HostBytes, Copied, HostBytes<'m>, Mapped, HostOptions, lock_range(), PinnedBuf, COPY_THREADS (+11 more)

### Community 30 - "Forward"
Cohesion: 0.10
Nodes (9): Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>, Work, Decode (+1 more)

### Community 31 - "rsycl.cpp"
Cohesion: 0.10
Nodes (43): rsycl_matvec_ids(), rsycl_rec(), rsycl_ctx, gpus(), mgraph, mmvq(), mmvq_any(), mmvq_dispatch() (+35 more)

### Community 32 - "Forward"
Cohesion: 0.08
Nodes (26): RUSTICO_NVRTC runtime kernel compilation fallback, Working rules: one checklist item at a time, correct before fast, measure, Backend trait (no CUDA types outside rustico-cuda), rustico-backend crate, rustico-cpu crate, rustico-cuda crate, rustico-gguf crate (GGUF parser, mmap), rustico-model crate (+18 more)

### Community 33 - "rustico-cuda/src/lib.rs"
Cohesion: 0.09
Nodes (18): CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, launch_err(), kerr() (+10 more)

### Community 34 - "scalar.rs"
Cohesion: 0.09
Nodes (52): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+44 more)

### Community 35 - "backend_ops.rs"
Cohesion: 0.14
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 36 - "reasoning.rs"
Cohesion: 0.08
Nodes (26): collect(), budget_from(), ChatDefaults, CLOSE, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), OPEN (+18 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.12
Nodes (30): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+22 more)

### Community 38 - "golden_blocks.rs"
Cohesion: 0.24
Nodes (26): silu(), Act, act_dir(), bf16_roundtrip(), compare(), deltanet_matches_llama_cpp(), engram_matches_llama_cpp(), f32_vec() (+18 more)

### Community 39 - "MemPool"
Cohesion: 0.09
Nodes (19): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+11 more)

### Community 40 - "gpu.rs"
Cohesion: 0.11
Nodes (21): Args, BATCH, run(), a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit() (+13 more)

### Community 41 - "plan.rs"
Cohesion: 0.06
Nodes (42): TensorInfo, ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), budgets_parse_auto_as_no_limit(), buffers() (+34 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.11
Nodes (16): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+8 more)

### Community 43 - "Device"
Cohesion: 0.10
Nodes (22): Prefix, a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED (+14 more)

### Community 44 - "M16 Dashboard v2: log, playground interattivo, ispezione richieste"
Cohesion: 0.06
Nodes (34): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench, ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences (+26 more)

### Community 45 - "GraphError"
Cohesion: 0.12
Nodes (4): ConfigError, Done, Scheduler<F>, SchedulerConfig

### Community 46 - "DeviceBuf"
Cohesion: 0.30
Nodes (7): ci(), f(), fm(), need(), SyclDevice, um(), chk()

### Community 47 - "backend_ops.rs"
Cohesion: 0.13
Nodes (12): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), Guard, list(), Live, MAX_TEXT (+4 more)

### Community 48 - "logs.rs"
Cohesion: 0.11
Nodes (16): ServerConfig, global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line (+8 more)

### Community 49 - "rustico-model/src/tests.rs"
Cohesion: 0.08
Nodes (44): Weights read per token: 378 MB experts + 1914 MB VRAM, APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Experts read per decode token ~378 MB, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128) (+36 more)

### Community 50 - "hardware.rs"
Cohesion: 0.11
Nodes (29): device_memory(), an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, Hardware (+21 more)

### Community 51 - "State"
Cohesion: 0.06
Nodes (12): ModelRunner<'_, 'm, B>, Checkpoint, checkpoint_bytes_round_trip(), GraphError, Backend, Usage, View, LayerMark (+4 more)

### Community 52 - "scalar.rs"
Cohesion: 0.16
Nodes (30): items(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+22 more)

### Community 53 - "rsycl_ctx"
Cohesion: 0.06
Nodes (30): rsycl_ctx, ev, exec, graph, keep_cols, keep_ready, keep_rows, keep_x (+22 more)

### Community 54 - "blocks.cu"
Cohesion: 0.12
Nodes (21): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+13 more)

### Community 55 - "SyclBackend"
Cohesion: 0.09
Nodes (32): qsa_attend_combine(), qsa_scores(), qsa_select(), sel_key(), 2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`, Con raffreddamento: CPU in modalità performance, ventole al massimo, Confronto con llama.cpp nelle stesse condizioni, Correttezza (+24 more)

### Community 56 - "rustico-cuda/src/lib.rs"
Cohesion: 0.07
Nodes (32): Test and validation: golden vs llama.cpp, greedy speculative identical, Engram n-gram embedding table (20B params), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet linear attention (30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Golden validation: relative to llama.cpp CUDA vs CPU (D-017), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual) (+24 more)

### Community 57 - "golden.rs"
Cohesion: 0.44
Nodes (7): chat_template_fixture_is_the_model_template(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), token_attributes_match_llama_cpp(), tokenizer()

### Community 58 - "kernels/experts.rs"
Cohesion: 0.11
Nodes (20): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, ExpertError, Shape, Unsupported, ExpertLayer (+12 more)

### Community 59 - "Cmd"
Cohesion: 0.16
Nodes (29): available(), dot_fn(), dot_fn(), dot_fn(), DotFn, implementation(), matvec_rows(), supported() (+21 more)

### Community 60 - "reference/mod.rs"
Cohesion: 0.14
Nodes (19): select_positions(), imrope_equals_neox_for_text_positions(), PARALLEL_MIN, rms_norm(), rms_norm_groups(), rms_norm_groups_per_head(), rms_norm_unit_rms(), Rope (+11 more)

### Community 61 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 62 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 63 - "DeviceBuf"
Cohesion: 0.12
Nodes (16): Stream, add_assign_f32(), axpy_f32(), fill_f32(), get_rows(), grid_rows(), rms_norm_f32(), rope_f32() (+8 more)

### Community 64 - "M5 scheduler (slots, continuous batching, chunked prefill)"
Cohesion: 0.07
Nodes (33): B-Line F2: drafter DFlash 2 (feature tap, catena), Trait BlockDrafter (rustico-spec), rustico convert-dflash (safetensors -> GGUF), rustico_cpu::reference (grafo f32 di riferimento), D-016 Grafo di riferimento f32 in rustico_cpu::reference::model, D-022 DeltaNet GPU: kernel ricorrente unico (chunked rimandato), D-031 Scheduler a slot con un forward per sequenza, Dashboard v2 (web/, ADR-006) (+25 more)

### Community 65 - "Fake"
Cohesion: 0.14
Nodes (4): Fake, FakeError, FakeState, next_cyclic()

### Community 66 - "router_tests.rs"
Cohesion: 0.18
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 67 - "RawCtx"
Cohesion: 0.20
Nodes (27): ATTEND_SPLIT_TOKENS, rsycl_copy(), rsycl_dn_conv(), rsycl_dn_delta(), rsycl_dn_gate(), rsycl_dn_l2(), rsycl_eg_conv(), rsycl_eg_gate() (+19 more)

### Community 68 - "DeltaNetDims"
Cohesion: 0.15
Nodes (16): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights<'a>, dims() (+8 more)

### Community 69 - "Template Reference Tools"
Cohesion: 0.07
Nodes (28): CUDA_ARCHS, args, context, dockerfile, resources, command, image, profiles (+20 more)

### Community 70 - "bench_experts.rs"
Cohesion: 0.10
Nodes (16): Cli, Cmd, Bench, BenchExperts, ConvertDflash, Describe, Hw, Inspect (+8 more)

### Community 71 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 72 - "RawCtx"
Cohesion: 0.17
Nodes (23): a_folder_converts_to_a_gguf_with_the_same_values(), Args, config(), convert(), DflashConfig, Dir, folder(), int() (+15 more)

### Community 73 - "rustico-cuda/src/backend.rs"
Cohesion: 0.05
Nodes (37): attend_names(), ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, AttentionWeights, DeltaNetWeights (+29 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.09
Nodes (22): dn_conv(), dn_delta(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA) (+14 more)

### Community 75 - "ADR-004-second-backend.it.md"
Cohesion: 0.08
Nodes (24): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze (+16 more)

### Community 76 - "logs.rs"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 77 - "rustico-quant/src/lib.rs"
Cohesion: 0.08
Nodes (44): bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs() (+36 more)

### Community 78 - "respond"
Cohesion: 0.11
Nodes (17): Timings, Usage, Kind, Chat, Completion, Piece, Done, Error (+9 more)

### Community 79 - "rustico-vulkan/src/backend.rs"
Cohesion: 0.09
Nodes (20): gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache, shader_of() (+12 more)

### Community 80 - "docs/bench/hw.md"
Cohesion: 0.15
Nodes (14): Hardware tiers: iGPU, discrete Arc, data center, cudarc 0.19, CUDA Memory Pool & Transfers Benchmark, rustico-cuda Memory Pool (stream-ordered cuMemAllocAsync), OutOfBudget error, Asymmetric DIMMs (Intel flex memory): some zones 29 GB/s, Asymmetric DIMM (Intel Flex Memory) single-channel RAM, PCIe H2D 6.3 GB/s (~25% of Gen4 x16), IOMMU DMA-FQ (+6 more)

### Community 81 - "inflight.rs"
Cohesion: 0.13
Nodes (13): EngramParams, hash_rows(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState, EngramWeights, EngramWeights<'a> (+5 more)

### Community 82 - "CUDA Pool Bench Doc"
Cohesion: 0.12
Nodes (8): rms_norm_f32(), softmax_f32(), qsa_attend_impl(), block_max(), block_sum(), warp_sum(), vit_attention(), vit_layernorm()

### Community 83 - "Voci in ordine di priorità"
Cohesion: 0.08
Nodes (23): AGENTS.md, C0 — Misura di partenza e costo della verifica (prerequisito, nessun codice), C1 — Prefill: pezzi più grandi e anello di upload dimensionato in byte, C2 — Prefill: quota della CPU per gli esperti con pochi token, C3 — Decode: una parte degli esperti mancanti sul PCIe invece che sulla CPU, C4 — Verifica a più token economica (prerequisito di C5 e C6), C5 — MTP su CUDA rivalutato, con soglia di confidenza, C6 — DFlash2 sul dispositivo CUDA (+15 more)

### Community 84 - "MemPool"
Cohesion: 0.15
Nodes (15): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant (+7 more)

### Community 85 - "Decode Budget with Real Measurements"
Cohesion: 0.22
Nodes (9): main(), post(), complete(), main(), complete(), main(), main(), one() (+1 more)

### Community 86 - "ChatTemplate"
Cohesion: 0.11
Nodes (17): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, float_repr_like_python(), generation_tags_become_noops() (+9 more)

### Community 87 - "inspect.rs"
Cohesion: 0.12
Nodes (20): cache_type(), clip(), collapse(), collapse_and_ranges(), config(), fmt_dims(), GIB, md_cell() (+12 more)

### Community 88 - "rustico-quant/src/lib.rs"
Cohesion: 0.12
Nodes (23): ALL, Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB (+15 more)

### Community 89 - "2026-12-10 — KV quantizzata, attenzione sparsa su GPU, 64k in 6 GB, `rustico bench`"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 90 - "pathbuf"
Cohesion: 0.15
Nodes (7): Admission, CachePolicy, evict_coldest_empties_the_lowest_scores_first(), Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 91 - "advice.rs"
Cohesion: 0.27
Nodes (23): bitf(), block_bytes(), block_vals(), byteof(), f16(), grid4(), grid8(), half_to_float() (+15 more)

### Community 92 - "M13 Backend SYCL per Intel Xe2"
Cohesion: 0.10
Nodes (44): Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), SYCL/oneAPI backend (rustico-sycl, icpx + FFI), Piano prestazioni B60, Da non fare ora: grafo SYCL del decode, XMX joint_matrix, Piano prestazioni decode SYCL B60, P1 Attenzione sparsa a contesto lungo, P10 Fit check budget on SYCL/Vulkan, P2 Pausa host a contesto lungo (+36 more)

### Community 93 - "arc"
Cohesion: 0.15
Nodes (9): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: <|endoftext|> document boundaries (Engram), Golden tokenizer token attributes (ids 248044-248319: CONTROL=8 / UNUSED=2), Golden tokenizer expected ids (plain vs parse_special, llama.cpp) (+1 more)

### Community 94 - "Sampler Reference Tool"
Cohesion: 0.12
Nodes (23): MoeDims, MtpDims, route(), DeltaNetWeights, HcMixWeights, Matrix, swiglu_ffn(), Layer (+15 more)

### Community 95 - "threads.rs"
Cohesion: 0.19
Nodes (22): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+14 more)

### Community 96 - "random_weights"
Cohesion: 0.20
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 97 - "monitor.rs"
Cohesion: 0.13
Nodes (18): AppState, router(), serve(), advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics() (+10 more)

### Community 98 - "Buffer"
Cohesion: 0.17
Nodes (3): Buffer, VkDevice, Pipeline

### Community 99 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.14
Nodes (8): DecayLfu, expert_bytes(), Lru, main(), Policy, run(), Static, Trace

### Community 100 - "HostBuffer"
Cohesion: 0.14
Nodes (10): scan(), HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range(), sum() (+2 more)

### Community 101 - "arc"
Cohesion: 0.10
Nodes (17): hw(), best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport, Image, Fatbin (+9 more)

### Community 102 - "threads.rs"
Cohesion: 0.17
Nodes (9): Job, part(), parts_cover_the_range(), physical_cores(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool (+1 more)

### Community 103 - "advice.rs"
Cohesion: 0.21
Nodes (19): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+11 more)

### Community 104 - "Check Script"
Cohesion: 0.13
Nodes (16): CpuBackend, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-09 — Harness golden dei logit: riferimento CPU contro llama.cpp, Golden logits harness (top-1, KL vs llama.cpp), tests/golden/logits/prompts corpus (7 prompts, 491 tokens), tools/logit-dump, 2026-12-09 — Perplexity su wikitext-2: riferimento CPU contro llama.cpp, APP.md sec.10 criterion (+-1% PPL vs llama.cpp) (+8 more)

### Community 105 - "2026-12-10-kv-q4-paged.it.md"
Cohesion: 0.08
Nodes (25): RTX 3060 Laptop 6 GB (sm_86), 2026-12-09 — `rustico-cuda`: memory pool e trasferimenti, cuMemAllocAsync stream-ordered allocation, OutOfBudget error, rustico VRAM memory pool, Memory planner (inspect --vram-budget), 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza (+17 more)

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.19
Nodes (18): parse_split_path(), split_path(), bad_alignment_rejected(), custom_alignment(), every_truncation_is_an_error_not_a_panic(), inconsistent_splits_rejected(), mmap_tensor_data(), open_by_first_split_and_explicit_files() (+10 more)

### Community 107 - "Value"
Cohesion: 0.06
Nodes (28): Value, Array, Bool, F32, F64, I16, I32, I64 (+20 more)

### Community 108 - "iq_buffer.rs"
Cohesion: 0.07
Nodes (27): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+19 more)

### Community 109 - "Sampler Ref Build"
Cohesion: 0.15
Nodes (13): ChatRequest, CompletionRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text, Texts (+5 more)

### Community 110 - "src/hw.rs"
Cohesion: 0.20
Nodes (16): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+8 more)

### Community 112 - "QuantType"
Cohesion: 0.10
Nodes (18): gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S (+10 more)

### Community 113 - "2026-12-10-kv-64k.it.md"
Cohesion: 0.15
Nodes (14): Split-cell attention (flash-decoding) + qsa_attend_combine, golden_full test (full model), Laptop GPU thermal throttling, qsa_attend_part kernel, 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB, Come funziona, Correttezza, K/V block cache in VRAM (kvc_plan, kvc_copy, CLOCK-like) (+6 more)

### Community 114 - "RouterConfig"
Cohesion: 0.14
Nodes (15): BlockDrafter, C0 - Baseline measurement and verification cost, C1 - Larger prefill chunks and byte-sized upload ring, C2 - Prefill CPU share for low-token experts, C3 - Decode PCIe share of missing experts, C4 - Cheap multi-token verification, C5 - MTP on CUDA with confidence threshold, C6 - DFlash2 drafter on CUDA (+7 more)

### Community 115 - "serve.rs"
Cohesion: 0.24
Nodes (14): apply_hardware(), apply_profile(), Args, device_memory(), disk_tag(), engram_stats_file(), ENGRAM_STATS_ROWS, engram_tag() (+6 more)

### Community 116 - "GridPart"
Cohesion: 0.13
Nodes (29): byte_of(), bytes_ne0(), g64hi(), g64lo(), GridPart, d, g, qb (+21 more)

### Community 117 - "api.rs"
Cohesion: 0.31
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 118 - "ngram.rs"
Cohesion: 0.33
Nodes (17): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), fixture(), FIXTURES (+9 more)

### Community 119 - "2026-12-11-speculative-ngram.it.md"
Cohesion: 0.13
Nodes (17): Disco (L2) e slot, stessa macchina, Disco (L2) e slot, stessa macchina, KV disk cache L2 (--kv-disk-cache, zstd), Base path not bit-for-bit deterministic (experts GPU/CPU, sum order), Prefix cache L1 (RAM, --prefix-cache-ram), Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`, test prefix_cache_serves_shared_blocks, test rewind_matches_fresh_sequence (+9 more)

### Community 120 - "quant.cu"
Cohesion: 0.21
Nodes (20): Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure), Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-17 — SYCL ahead-of-time compilation for the B60, SYCL ahead-of-time compilation for the B60, 2026-12-17 — Compilazione SYCL in anticipo (AOT) per la B60, Compilazione SYCL AOT per la B60, librsycl.so, RUSTICO_SYCL_TARGETS env var (+12 more)

### Community 121 - "golden_gpu.rs"
Cohesion: 0.07
Nodes (32): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+24 more)

### Community 122 - "graph.rs"
Cohesion: 0.08
Nodes (23): ModelRunner, ModelRunner<'a, 'm, B>, Layer, LayerState, Recurrent, Sparse, LOGIT_ROWS, Mixer (+15 more)

### Community 123 - "docs/GUIDA.md"
Cohesion: 0.11
Nodes (22): AGENTS.md (agent instructions), APP.md (rustico specification), Docker multi-stage CUDA image, Online advice rules (7 rules, evidence thresholds), Install: make check/build, build.sh chooses CUDA/NVRTC/CPU, Common problems table, Docker: mount real folder, symlinks break in container, Chat template and reasoning controls (effort, budget, format) (+14 more)

### Community 124 - "rustico-sycl/src/kernels.rs"
Cohesion: 0.13
Nodes (17): VRAM expert cache, Router logits wait (host sync), 2026-12-10 — Primo run del modello intero con il MoE ibrido, Conclusioni, Dove va il tempo (run 3, contatori di `CudaBackend::moe_profile`, ~53 ms per token), --expert-stats persisted expert statistics, Hybrid MoE (GPU expert cache + CPU missed experts), 2026-12-10 — mmvq (attivazioni q8_1 + `dp4a`) ed esperti raggruppati (+9 more)

### Community 125 - "docs/bench/2026-12-10-cpu-experts.md"
Cohesion: 0.06
Nodes (34): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, rustico-cpu kernels/avx512.rs, rustico bench-experts command (+26 more)

### Community 126 - "ValueType"
Cohesion: 0.18
Nodes (18): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+10 more)

### Community 127 - ".qwen4exp"
Cohesion: 0.14
Nodes (19): llama.cpp --n-cpu-moe (-ncmoe) layer-static expert placement, Concentrazione degli accessi (per layer, media sui 40 layer), Conclusioni, Corpus (116 774 token), Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09), Distribuzione accessi agli esperti e hit rate cache VRAM, tools/expert-sim (byte hit-rate simulator), tools/expert-trace (+11 more)

### Community 128 - "golden_sycl.rs"
Cohesion: 0.11
Nodes (18): q6_k_dotp(), Q6Part, bq8, d, sc, uo, v, vec_dot_q6_k() (+10 more)

### Community 129 - "piano-b-line.md"
Cohesion: 0.19
Nodes (14): ESIMD + DPAS (XMX) decode kernels, Fused hyper-connections (combine + RMSNorm), MoE block in 4 launches, rows packed per expert, Step graph on Level Zero (record_step_graph), Two-stage lm_head with on-device pick, DQ-2 / D-047 IQ3_XXS plus Q4_0/Q8_0 path, DQ-3 / D-048 ESIMD in a separate library, F3 ESIMD/DPAS decode kernels and fusions (+6 more)

### Community 130 - "scripts/build.sh"
Cohesion: 0.12
Nodes (17): Baseline di riferimento per rustico (quant IQ3_XXS, senza MTP), Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09), Comandi (prima passata), Configurazione, Baseline llama.cpp Qwen4-35B-A3B (2026-12-09), Esperti in VRAM (`-t 8`, contesto vuoto, tg128, `-r 3`), Baseline llama.cpp: >= 30 tok/s @ 64k (M4 exit criterion), Osservazioni (+9 more)

### Community 131 - "QTensor"
Cohesion: 0.16
Nodes (14): DeltaNetViews, EngramViews, HcMixViews, MoeViews, MtpViews, QsaViews, SharedExpertViews, QTensor (+6 more)

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.27
Nodes (15): dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at(), ld16() (+7 more)

### Community 133 - "ModelConfig"
Cohesion: 0.15
Nodes (17): ConfigError, Invalid, Missing, Tensor, UnsupportedArch, EngramConfig, HyperConnConfig, IndexerConfig (+9 more)

### Community 134 - "pathbuf"
Cohesion: 0.13
Nodes (14): archs(), compile(), find_nvcc(), inline_includes(), main(), find_icpx(), gcc_install_dir(), main() (+6 more)

### Community 135 - "Type"
Cohesion: 0.12
Nodes (17): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+9 more)

### Community 136 - "Tokenizer"
Cohesion: 0.08
Nodes (24): Bigram, Bpe, EOG_TEXTS, Fragment, Text, Token, K_MERGES, K_MODEL (+16 more)

### Community 137 - "docs/bench/2026-12-10-kv-64k.md"
Cohesion: 0.07
Nodes (35): Decode @64k 39.97 tok/s (1.37x llama.cpp), GPU thermal throttling 1700 -> 900 MHz after ~45 s, Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style), Throttling termico GPU laptop (900 MHz) (+27 more)

### Community 138 - "SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)"
Cohesion: 0.31
Nodes (17): SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s), IQ grids in local memory (tried, dropped), Matvec esperti SYCL a prodotti interi per i tipi IQ, test matvec_ids_matches_the_reference_for_every_type, rsycl_mmvq_ids (IDS form of mmvq, called by rsycl_matvec_ids), vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m (ported from rustico-cuda mmvq.cu), SYCL Q4_K/Q5_K/IQ4_XS integer-dot matvec (59.4 -> 65.3 tok/s), Matvec Q4_K/Q5_K/IQ4_XS SYCL a prodotti interi (+9 more)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.37
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 140 - "arc"
Cohesion: 0.33
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 141 - "SyclDevice"
Cohesion: 0.12
Nodes (16): KeptQ8, SyclBackendError, Cpu, Other, Sycl, Ctx, SyclDevice, SyclError (+8 more)

### Community 142 - "GgufWriter"
Cohesion: 0.19
Nodes (12): MAGIC, GgufWriter, PendingTensor, put_str(), put_value(), cfg(), layer_kinds_fall_back_to_interval(), no_engram_is_fine() (+4 more)

### Community 143 - "Golden logits harness"
Cohesion: 0.11
Nodes (17): Per-row bit identity in multi-row kernels, Mandatory verifications per item (matvec tests, golden SYCL, clippy, speculative identity, bench), Harness golden (top-1 / KL vs llama.cpp, D-017), Greedy output identical with/without speculative, M2 Implementazione di riferimento su CPU, Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn) (+9 more)

### Community 144 - "3. Da dove viene la velocità di B-Line"
Cohesion: 0.12
Nodes (16): 1. Che cos'è, 2. Numeri pubblicati sulla B60 (1 scheda) e confronto, 3.10 Serving, 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6), 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe, 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto, 3.4 Hyper-connections fuse, 3.5 lm_head a due stadi e scelta sul dispositivo (+8 more)

### Community 145 - "THIRD_PARTY.md - Codice e dati di terze parti"
Cohesion: 0.17
Nodes (19): DFlash 2 block drafter (8-token block per pass), Tuning levers on different hardware, D-051 DFlash2 on CPU: 2.84 tokens per step, greedy identical, DQ-1 / D-046 drafter converter to GGUF, D-040 speculative verify ≈ n × decode, F2 DFlash2 drafter (convert, feature tap, chain then tree), THIRD_PARTY.md - Codice e dati di terze parti, B-Line / Xenithium (Apache-2.0) (+11 more)

### Community 146 - "2026-12-09-cuda-backend.it.md"
Cohesion: 0.15
Nodes (12): 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU, Correttezza (stesso comando), CudaBackend, llama.cpp decode baseline 37.4 tok/s, Osservazioni, Tempo per op sui pesi reali, Velocità del modello troncato (4 layer + testa), 2026-12-09 — matvec quantizzato e matmul (dequant + SGEMM) su CUDA (+4 more)

### Community 147 - "encoder.rs"
Cohesion: 0.13
Nodes (19): Vulkan tiled GEMM gemm_<type> (64x64, fused dequant), rustico SYCL backend (rustico-sycl), 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione, Cosa è stato fatto, con la misura che lo ha giustificato, Decision D-043: XMX joint_matrix rejected, Dove va il tempo ora (decode SYCL, 25 ms/token), Non misurato / ancora aperto, Provato e scartato (+11 more)

### Community 148 - "SYCL split-K matvec on B60 (2026-12-17)"
Cohesion: 0.24
Nodes (13): 2026-12-17 — SYCL split-K matvec on the B60: decode 39.6 → 47.2 tok/s, Speculative decoding bit-for-bit: one-token and multi-token matvec share decoder lane_sum_nt<1>, Correctness, Device busy time 24.3 -> 20.2 ms/token (wall 25.2 -> 21.2), SYCL split-K matvec on B60 (2026-12-17), Regressione Q8_0 8192x256 non diviso: 16.4 -> 19.8 us, Result, Speculative decoding: same output, bit for bit (+5 more)

### Community 149 - "act_dump.cpp"
Cohesion: 0.15
Nodes (7): main(), state, buf, dir, seen, want, write_tensor()

### Community 150 - "M5 Engine, API e contesti lunghi"
Cohesion: 0.12
Nodes (19): Open issue: prefill 3.1x slower than llama.cpp at 64k, Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Prestazioni rimandate da M4 (AVX-512, MMQ, CUDA graphs, workspace), Gated DeltaNet chunked per prefill (D-022), M5 Paged KV cache con CUDA VMM (D-034), M5 Engine, API e contesti lunghi, M5 Scheduler: slot, continuous batching, chunked prefill, priorita, D-034 KV paginata con CUDA VMM (+11 more)

### Community 151 - "chatopts.rs"
Cohesion: 0.20
Nodes (3): ChatArgs, CHATML, tokenize()

### Community 152 - "golden_sycl.rs"
Cohesion: 0.25
Nodes (13): argmax(), check(), integer_matvec_keeps_the_perplexity(), LAYERS, layers(), model(), run(), SERIAL (+5 more)

### Community 153 - "Flags"
Cohesion: 0.09
Nodes (14): Result, TokenizerError, Invalid, Missing, Unsupported, byte_to_char_table(), Flags, .DEFINED (+6 more)

### Community 154 - "ADR-001-stack.it.md"
Cohesion: 0.15
Nodes (15): ADR-001 — Stack: Rust + cudarc + kernel `.cu` propri, nessun framework ML nel percorso core, Alternative scartate, Conseguenze, Contesto, cudarc (CUDA driver bindings), Decisione, No ML framework (candle/burn/tch) in core path, Own GGUF parser on memmap2 (zero-copy) (+7 more)

### Community 155 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.14
Nodes (11): Dequant + cuBLAS SGEMM matmul path, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, bench_quant_products micro-benchmark, Micro-benchmark (`bench_quant_products`, RTX 3060 Laptop), kernels/mmq.cu (q8_1 activations, mma.sync s8), mmq_grouped_* grouped expert kernels, mmq_matches_q8_1 test (+3 more)

### Community 156 - "Tokenizer"
Cohesion: 0.14
Nodes (13): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Forward::forward_batch, Model::forward_multi, forward_multi_matches_single test (+5 more)

### Community 157 - "docs/bench/2026-12-16-sycl-vulkan-opt.md"
Cohesion: 0.16
Nodes (14): 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought, SYCL decode 25 ms/token breakdown: small Q8_0 matvecs 6.4 ms, SYCL matvec uses all 32 lanes per block, Not measured / still open, RUSTICO_SYCL_PROFILE / RUSTICO_VK_PROFILE per-kernel profiling, Result, SYCL on B60: pp512 468, tg128 39.7 tok/s, Tiled GEMM plus moe_sort per-expert GEMM (+6 more)

### Community 158 - "Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni"
Cohesion: 0.21
Nodes (15): SYCL device ordering: OpenCL vs Level Zero backends, 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni, Costi di lancio e trasferimento (micro-benchmark, B60 via Thunderbolt 3), Profilo con timestamp del dispositivo (rsycl_rec, rsycl_prof_tag/collect), Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni, Profilo del decode con i timestamp del dispositivo, Prossimi passi (stime, da misurare), Risultato (+7 more)

### Community 159 - "Modello target: Qwen4-35B-A3B — dump GGUF"
Cohesion: 0.13
Nodes (15): Budget di questo quant (IQ3_XXS GSQ-RCO), Confronto con UD-Q4_K_M (header letto da Hugging Face, 2026-12-09), Dump: Engram (split 2/2), Dump: file principale (split 1/2), Metadata, Metadata, Modello target: Qwen4-35B-A3B — dump GGUF, Scoperte rispetto ad APP.md §3 (+7 more)

### Community 160 - "stop.rs"
Cohesion: 0.29
Nodes (9): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible() (+1 more)

### Community 161 - "Media"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 162 - "run.rs"
Cohesion: 0.18
Nodes (5): Args, generate(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, Utf8Stream

### Community 163 - "rustico-server/src/vision.rs"
Cohesion: 0.22
Nodes (10): base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), extract_images(), extracts_data_urls_and_rejects_others(), ImageEncoder (+2 more)

### Community 164 - "steps"
Cohesion: 0.14
Nodes (13): runs-on, steps, jobs, cpu-only, name, on, pull_request, push (+5 more)

### Community 165 - "docs/adr/ADR-005-intel-stack.md"
Cohesion: 0.16
Nodes (13): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Contesto, Decisione proposta, Fasce hardware, Opzioni di stack (+5 more)

### Community 166 - "2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C1: pezzi di prefill più grandi su CUDA (RTX 3060 Laptop 6 GB), Controlli, Modifica, Non fatto, `rustico bench --pp N --tg 0 --depth 0 --batch B --ctx 8192|16384` (+4 more)

### Community 167 - "ADR-006 — Dashboard v2: embedded files, log capture, request registry"
Cohesion: 0.23
Nodes (7): Args, et(), Layer, Raw, rng(), run(), tensor()

### Community 168 - "HcDims"
Cohesion: 0.13
Nodes (16): HcDims, combine(), gated_mean(), HcMixWeights<'a>, init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean() (+8 more)

### Community 169 - "2026-12-18 — C1b: the expert cache lends VRAM to big prefill passes (RTX 3060 Laptop 6 GB)"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C1b: the expert cache lends VRAM to big prefill passes (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C1b: la cache esperti presta VRAM ai grandi passi di prefill (RTX 3060 Laptop 6 GB), Controlli, Il problema lasciato da C1, Modifica, Non fatto (+4 more)

### Community 170 - "2026-12-18 — C5: MTP with a confidence threshold on CUDA — no gain on 6 GB (RTX 3060 Laptop)"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C5: MTP with a confidence threshold on CUDA — no gain on 6 GB (RTX 3060 Laptop), Also in this step: golden CUDA, and a regression it led to, Change, Decision, Identity of the greedy text (AGENTS.md §6) — corrected on 2026-12-18 (`2026-12-18-calibration.md`), 2026-12-18 — C5: MTP con soglia di confidenza su CUDA — nessun guadagno sui 6 GB (RTX 3060 Laptop), Anche in questo passo: golden CUDA, e una regressione che ne è nata, Decisione (+4 more)

### Community 171 - "RouterConfig"
Cohesion: 0.15
Nodes (11): AliasCfg, ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings (+3 more)

### Community 172 - "2026-12-18 — C0: CUDA baseline and verify-pass cost (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C0: CUDA baseline and verify-pass cost (RTX 3060 Laptop 6 GB), Baseline (runs 2 and 3, tok/s), 2026-12-18 — C0: baseline CUDA e costo del passo di verifica (RTX 3060 Laptop 6 GB), Baseline (run 2 e 3, tok/s), Lettura, Non fatto / prossimo, Passo di verifica, testo vero, ms per passata (run 2 / run 3), Not done / next (+2 more)

### Community 173 - "Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL"
Cohesion: 0.15
Nodes (13): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+5 more)

### Community 174 - "4. Primo avvio"
Cohesion: 0.10
Nodes (15): 2026-12-09 — Kernel CUDA di base (M3), rms_norm CUDA kernel, RoPE CUDA kernel, SwiGLU CUDA kernel, 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward) (+7 more)

### Community 175 - "2026-12-18 — C2: the CPU computes the uncached experts few prompt tokens use (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C2: the CPU computes the uncached experts few prompt tokens use (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C2: la CPU calcola gli esperti non in cache usati da pochi token del prompt (RTX 3060 Laptop 6 GB), Controlli, Modifica, Non fatto, Risultati (pp tok/s, due ripetizioni) (+2 more)

### Community 176 - "2026-12-10-long-context.it.md"
Cohesion: 0.17
Nodes (10): rustico bench (llama-bench style), 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), scripts/needle.py needle-in-a-haystack, `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`, rustico serve, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`) (+2 more)

### Community 177 - "2026-12-11-cpu-experts-q4km.it.md"
Cohesion: 0.17
Nodes (9): AVX2 CPU expert kernels (IQ4_XS, Q4_K, Q5_K, Q6_K), test avx2_is_bit_identical_to_scalar, bench-experts (18.3 GB/s ~72% RAM bandwidth), Kernel CPU degli esperti per UD-Q4_K_M (M14b), Qwen4-35B-A3B-UD-Q4_K_M model, Kernel CPU degli esperti per UD-Q4_K_M (M14b), Contesto a ~196k con UD-Q4_K_M, Contesto a ~196k con UD-Q4_K_M (+1 more)

### Community 178 - "Golden logits CPU reference vs llama.cpp"
Cohesion: 0.17
Nodes (11): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Decision D-041: no pre-allocated decode workspaces, Decode scratch pool cost (~1100 allocs/token, 126 ns each, 0.4%), test pool_cost (+3 more)

### Community 179 - "Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60"
Cohesion: 0.15
Nodes (13): Decisioni (prese il 2026-12-17), F0 — Misura comune e tetti (prerequisito, piccolo) — fatto 2026-12-17, F1 — Verifica multi-riga economica (sblocca lo speculative), F2 — Drafter a blocchi DFlash2 (la leva più grande, ×1,8–2,6 attesi), F3 — Kernel di decode per Xe2 (ESIMD + DPAS, fusioni), F4 — Campionamento e lm_head sul dispositivo, F5 — Grafo del passo su Level Zero (rivedere D-045), F6 — Prefill con XMX (obiettivo ≥ 3.000 tok/s) (+5 more)

### Community 180 - "2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C3: parte degli esperti mancanti sul PCIe nel decode — risultato negativo (RTX 3060 Laptop 6 GB), Cosa è stato provato, Decisione, Perché (non misurato a parte), Risultati (decode tok/s), Results (decode tok/s) (+2 more)

### Community 181 - "2026-12-18 — Start-up CPU calibration: what it decides, how it moves, and what it does to A/B runs (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — Start-up CPU calibration: what it decides, how it moves, and what it does to A/B runs (RTX 3060 Laptop 6 GB), Change and rules, Does the decision it takes matter?, How the measure moves, 2026-12-18 — Calibrazione CPU all'avvio: cosa decide, come si muove e cosa fa alle prove A/B (RTX 3060 Laptop 6 GB), Come si muove la misura, Cosa fa alle misure, La decisione che prende conta? (+2 more)

### Community 182 - "GgufHeader"
Cohesion: 0.09
Nodes (11): DEFAULT_ALIGNMENT, GgufFile, GgufHeader, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, KEY_SPLIT_COUNT, KEY_SPLIT_NO (+3 more)

### Community 183 - "engram_stats.rs"
Cohesion: 0.29
Nodes (6): fnv64(), load(), MAGIC, round_trip_halves_counts_and_checks_the_tag(), save(), VERSION

### Community 185 - "Intel Arc Pro B60 (BMG G21, 24 GB)"
Cohesion: 0.11
Nodes (16): Banda dei pesi (subgroup fissato a 32), Correttezza, Intel Arc Pro B60 (BMG G21, 24 GB), Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan shader matvec_q8_0.comp (32-lane subgroup, subgroupAdd), Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11 (+8 more)

### Community 186 - "2026-12-16-sycl-model-b60.it.md"
Cohesion: 0.08
Nodes (23): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), golden_vk test (4-layer truncated model vs CpuBackend), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero) (+15 more)

### Community 187 - "Misure hardware macchina di riferimento"
Cohesion: 0.18
Nodes (12): Banda RAM in lettura (buffer 4 GiB, migliore di 5), D-002: cold experts computed on CPU (confirmed), Misure hardware macchina di riferimento, GPU (trasferimenti 2048 MiB, migliore di 12), Intel i7-11800H (AVX2 + AVX-512), Impatto sulle stime (APP.md §10), Configurazione DIMM asimmetrica (Intel Flex Memory), Misure hardware — macchina di riferimento (+4 more)

### Community 188 - "Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60"
Cohesion: 0.17
Nodes (12): Contesto da sapere prima di iniziare, Da non fare ora, Dopo la serie, P2 — Pausa dell'host a contesto lungo (~11 ms per token a 16k), P3 — `output` (lm_head) Q6_K: 2.4 ms per token a 175 GB/s, P4 — Righe corte: Q8_0 8192×256 (hc up), 1.6 ms per token, P6 — Matvec medi K-quant e IQ4_XS (12288×2048, 2048×4096), P7 — Usabilità e avvio (piccole, indipendenti) (+4 more)

### Community 189 - "ggml_round.rs"
Cohesion: 0.36
Nodes (8): bf16(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid(), q8_k()

### Community 190 - "2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)"
Cohesion: 0.20
Nodes (8): 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C7: avvio a caldo della cache esperti da un profilo — nessun guadagno robusto (RTX 3060 Laptop 6 GB), Cosa è cambiato, Decisione, Misura, Measure, What changed

### Community 191 - "q8_pair"
Cohesion: 0.41
Nodes (11): apply_signs(), dot_scaled(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512(), iq3_s_512(), iq3_xxs_512(), ksigns4() (+3 more)

### Community 192 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.18
Nodes (11): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte) (+3 more)

### Community 193 - "decode"
Cohesion: 0.61
Nodes (4): decode(), read_slot(), Reader, Reader<'a>

### Community 194 - "SYCL backend: installation and testing (M13)"
Cohesion: 0.31
Nodes (6): gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort(), rsycl_ctx

### Community 195 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.23
Nodes (10): split_qwen35(), bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), split_covers_input(), strs(), toy() (+2 more)

### Community 196 - "2026-12-10-scheduler.it.md"
Cohesion: 0.18
Nodes (9): 2026-12-10 — Scheduler e server: decode con più sequenze, 2026-12-10 — Scheduler e server: decode con più sequenze, rustico serve OpenAI endpoints (completions, SSE streaming, stop, cancel), Multi-sequence decode (--parallel, interleaved steps), prefill_gpu_min_tokens calibration fix (time_decode warm-up, threshold >= 2), `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl), `rustico run` (128 token) (+1 more)

### Community 197 - "QuantType"
Cohesion: 0.40
Nodes (11): D-049: batching changed text on SYCL (rows sent to GEMM), fixed, Decode roofline: 2.286 GB weights/token, 213 GB/s (47% of peak), ~200 tok/s ceiling, DFlash2 drafter acceptance (2.6-5.4 tokens/step), Decode roofline and verify cost on the B60 (F0 of the B-Line plan), GEMM_MIN_TOKENS = 16 (tiled f32 GEMM threshold), Roofline del decode e costo della verifica sulla B60 (F0 B-Line), multi_seq bit-for-bit identity, docs/piano-b-line.md (B-Line plan, item F0) (+3 more)

### Community 198 - "THIRD_PARTY.md"
Cohesion: 0.33
Nodes (6): Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, tools/expert-trace and tools/expert-sim, Kernels: CUDA mmvq/mmq, CPU AVX2/AVX-512, Qwen4 chat template test fixture, llama.cpp / ggml (MIT) derived code attributions, Rust crates dependencies MIT/Apache-2.0

### Community 199 - "Iq1mPart"
Cohesion: 0.29
Nodes (7): Iq1mPart, delta, dh, g, qb, sc0, sc1

### Community 200 - "2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB"
Cohesion: 0.24
Nodes (10): mmvq_shape(), q8_0_dotp(), q8_0_pre(), Q8Part, d, iqs, w, vec_dot_q8_0() (+2 more)

### Community 201 - "rustico"
Cohesion: 0.29
Nodes (8): Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a), quant::matmul (dequant tiles + cuBLAS SGEMM)

### Community 202 - "ngram_build.rs"
Cohesion: 0.53
Nodes (4): Args, files_of(), run(), tokenizer_tag()

### Community 203 - "docs/bench/expert-access.md"
Cohesion: 0.11
Nodes (22): CudaBackend, Expert Cache (VRAM), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, AVX-512 VNNI CPU kernels, AVX2 Q8_K Expert Kernels, Decode synchronization analysis, Hybrid MoE First Full-Model Run (+14 more)

### Community 204 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.22
Nodes (8): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, test gpu_matches_cpu, GPU vision encoder (cuBLAS f32 SGEMM + vision.cu, mmproj BF16), Tempi, Tempi

### Community 205 - "2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s"
Cohesion: 0.18
Nodes (10): 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s, A fix: the q8_1 quantization on the device, Checks, Device time per call, 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s, Modello, Tempo del dispositivo per chiamata, Una correzione: la quantizzazione q8_1 sul dispositivo (+2 more)

### Community 207 - "CHANGELOG"
Cohesion: 0.05
Nodes (42): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog (+34 more)

### Community 208 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 209 - "2026-12-18 — C9: sm_86 switches — two already present, three not buildable to a measurable gain here"
Cohesion: 0.33
Nodes (4): 2026-12-18 — C9: sm_86 switches — two already present, three not buildable to a measurable gain here, Decision, 2026-12-18 — C9: interruttori sm_86 — due già presenti, tre non costruibili fino a un guadagno misurabile qui, Decisione

### Community 210 - "path"
Cohesion: 0.16
Nodes (16): argmax(), batched_backend_equals_reference(), model(), same_bits(), Logits, All, Last, None (+8 more)

### Community 211 - "golden_sampler.rs"
Cohesion: 0.31
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 212 - "VramPeak"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 213 - "VRAM only via memory planner respecting --vram-budget"
Cohesion: 0.22
Nodes (6): golden_gpu test, 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`), Osservazioni, Piano sul modello intero (IQ3_XXS, 5.8 GiB, 64k, KV q8_0 come proiezione), plan_matches_measured_vram test, Validazione contro la VRAM misurata

### Community 214 - "rustico tune coding quick"
Cohesion: 0.22
Nodes (9): 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39), 2. Calibrazione su llama.cpp, 3. Proiezione per rustico @ 64k, 4. Conclusioni, 5. Aggiornamento: hit rate misurato (stesso giorno), 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M, Budget del decode con le misure reali (2026-12-09), Peso di ogni leva (IQ3_XXS, punto medio hit 30%, BW 16 → 24.8 ms, 40.3 tok/s) (+1 more)

### Community 220 - "rustico tune coding quick"
Cohesion: 0.57
Nodes (8): SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms, IGC __builtin_IB_dp4a_ss (dot_acc is not lowered to dp4a), Matvec Q6_K SYCL a prodotti interi, matvec_bandwidth micro-benchmark test (RUSTICO_MV_BENCH), mmvq integer-dot matvec (q8_1 activations + dp4a), quantize_q8_1 (activation quantization to q8_1 blocks), RUSTICO_SYCL_NO_MMVQ / SyclDevice::set_integer_matvec(false) float fallback, vec_dot_q6_k (port of ggml vec_dot_q6_K_q8_1)

### Community 222 - "Vulkan B60 Q8_0 matvec"
Cohesion: 0.20
Nodes (11): block_scan(), kvc_copy(), kvc_plan(), qsa_tile_blocks(), 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, Kernel, Prestazioni (+3 more)

### Community 223 - "vulkan-spike"
Cohesion: 0.33
Nodes (7): hc_combine(), ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`, Alternative scartate, Conseguenze, Contesto, Decisione, Note di implementazione (2026-12-09)

### Community 225 - "rustico-cuda/tests/multi_seq.rs"
Cohesion: 0.52
Nodes (6): argmax(), check(), forward_multi_matches_single(), forward_multi_matches_single_cpu(), max_diff(), multi_case()

### Community 229 - "2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.29
Nodes (7): 1. Decode roofline (OpenCL, depth 0, 64 tokens), 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan), 2. Cost of verifying k tokens, 3. Client-side speed, Checks, Profile of an 8-token pass (OpenCL, 4 passes), Tools added

### Community 230 - "2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)"
Cohesion: 0.29
Nodes (7): 1. Roofline del decode (OpenCL, profondità 0, 64 token), 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line), 2. Costo della verifica di k token, 3. Velocità vista dal client, Profilo di un passo da 8 token (OpenCL, 4 passi), Strumenti aggiunti, Verifiche

### Community 231 - "Trace"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 232 - "Cfg"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 235 - "Golden logits CPU reference vs llama.cpp"
Cohesion: 0.33
Nodes (6): Golden logits CPU reference vs llama.cpp, Perplexity wikitext-2 vs llama.cpp, Quant quality vs UD-Q8_K_XL, CPU reference graph run, 04-chat golden prompt, Golden logits harness

### Community 237 - "2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download"
Cohesion: 0.33
Nodes (6): 1. Graph of the decode step: measured, not adopted, 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download, 2. One q8_1 copy of a block's input, 3. Logits download, Checks, Model

### Community 238 - "2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente"
Cohesion: 0.33
Nodes (6): 1. Grafo del passo di decode: misurato, non adottato, 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente, 2. Una sola copia q8_1 dell'input di un blocco, 3. Copia dei logit, Modello, Verifiche

### Community 239 - "2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s"
Cohesion: 0.33
Nodes (6): 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s, Correttezza, Cosa è cambiato, Dove va il tempo ora (20.2 ms per token), Risultato, Speculative decoding: stesso output, bit per bit

### Community 240 - "Backend SYCL: installazione e prova (M13)"
Cohesion: 0.33
Nodes (6): 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04), 2. Compilare e provare, 3. Provare il modello (dopo lo spike), 5. Quale dispositivo, e il primo avvio, 6. oneMKL e la trappola di `compiler/latest`, Backend SYCL: installazione e prova (M13)

### Community 245 - "2026-12-11-tune-coding-quick.it.md"
Cohesion: 0.40
Nodes (3): 2026-12-11 — `rustico tune --profile coding --quick`, 2026-12-11 — `rustico tune --profile coding --quick`, rustico tune --profile coding --quick

### Community 249 - "2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s, Accuracy, Checks, Device time per call, Model

### Community 250 - "2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s, Modello, Precisione, Tempo del dispositivo per chiamata, Verifiche

### Community 251 - "SYCL backend: installation and testing (M13)"
Cohesion: 0.40
Nodes (5): 1. Install oneAPI (Ubuntu / Pop!_OS 24.04), 2. Build and test, 3. Try the model (after the spike), 4. Notes from the first run on the B60 (2026-12-16), SYCL backend: installation and testing (M13)

### Community 261 - "Measured rustico CUDA state (decode, prefill, verify cost)"
Cohesion: 0.67
Nodes (3): Qwen4-35B-A3B IQ3_XXS model (with Engram n-gram shard), RTX 3060 Laptop 6 GB / RTX 3060 12 GB (seldon), Measured rustico CUDA state (decode, prefill, verify cost)

## Knowledge Gaps
- **577 isolated node(s):** `Vram`, `Host`, `Vram`, `Hybrid`, `Stop` (+572 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1775 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **34 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `M13 Backend SYCL per Intel Xe2` connect `M13 Backend SYCL per Intel Xe2` to `piano-b-line.md`, `docs/adr/ADR-005-intel-stack.md`, `PROGRESS.md — Stato di avanzamento di rustico`, `blocks.cu`, `ADR-004-second-backend.it.md`, `Model Spec Doc`, `THIRD_PARTY.md - Codice e dati di terze parti`, `Session log (most recent on top)`, `Scheduler Core`, `docs/bench/2026-12-16-sycl-vulkan-opt.md`, `ValueType`?**
  _High betweenness centrality (0.147) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Vram`, `Host`, `Vram` to the rest of the system?**
  _577 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.060246360582306833 - nodes in this community are weakly interconnected._
- **Why does `GgmlType` connect `GgmlType` to `CudaBackend`, `QTensor`, `MMVQ & Quant Kernels`, `threads.rs`, `GgufWriter`, `Sampler`, `GgufModel`, `warp_sum`, `scalar.rs`, `MemPool`, `plan.rs`, `GgufHeader`, `kernels/experts.rs`, `Cmd`, `reference/mod.rs`, `ggml_round.rs`, `rustico-cuda/src/backend.rs`, `rustico-quant/src/lib.rs`, `rustico-vulkan/src/backend.rs`, `inspect.rs`, `Sampler Reference Tool`, `iq_buffer.rs`, `ngram.rs`?**
  _High betweenness centrality (0.068) - this node is a cross-community bridge._
- **Should `VulkanBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.07366838487972509 - nodes in this community are weakly interconnected._
- **Why does `Backend` connect `Backend` to `CudaBackend`, `VulkanBackend`, `run.rs`, `QTensor`, `backend_ops.rs`, `rustico-cuda/src/backend.rs`, `rustico-vulkan/src/backend.rs`, `scheduler.rs`, `path`, `serve.rs`, `Sampler`, `golden_sycl.rs`, `golden_gpu.rs`, `graph.rs`, `Sampler Reference Tool`?**
  _High betweenness centrality (0.063) - this node is a cross-community bridge._