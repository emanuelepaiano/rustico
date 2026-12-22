# Graph Report - rustico  (2026-12-22)

## Corpus Check
- 513 files · ~909,853 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 115 file(s) not represented in the graph (top: .comp 52, .bin 43, (none) 7)

## Summary
- 8214 nodes · 19527 edges · 351 communities (313 shown, 38 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 1217 edges (avg confidence: 0.83)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `d4dbe361`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- SyclBackend
- mount
- rustico-sycl/src/lib.rs
- Milestones & Bench Docs
- Scheduler<F>
- M12 Backend Vulkan e stack Intel
- rustico-sycl/src/nemochonk.rs
- Device
- rsycl_rec
- reference/mod.rs
- DeviceBuf
- hashmap
- grammar.rs
- GGUF Values
- rustico-cuda/src/backend.rs
- scheduler.rs
- scheduler.rs
- rustico-server/src/lib.rs
- mmq.cu
- O9 decode >= 40 tok/s @ 64k
- GgmlType
- WeightError
- Backend
- router.rs
- tune.rs
- GgufModel
- rustico-sycl/src/lib.rs
- 2026-12-17-f1-verify.md
- MemPool
- tests/hw.rs
- rsycl.cpp
- ADR-004-second-backend.it.md
- rustico-cuda/src/lib.rs
- rustico-quant/src/lib.rs
- backend_ops.rs
- reasoning.rs
- preprocess.rs
- golden_blocks.rs
- 8. Piano di lavoro operativo (branch `feature/sycl-esimd-kernels`)
- gpu.rs
- plan.rs
- Scheduler Tests
- SyclDevice
- M16 Dashboard v2: log, playground interattivo, ispezione richieste
- respond
- DeviceBuf
- backend_ops.rs
- logs.rs
- GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)
- hardware.rs
- State
- scalar.rs
- rsycl_ctx
- blocks.cu
- Harness golden (top-1 / KL vs llama.cpp, D-017)
- docs/bench/2026-12-11-speculative-ngram.md
- ModelControl
- kernels/experts.rs
- Cmd
- GraphError
- Guida pratica a rustico
- Guida pratica a rustico
- instant
- RawCtx
- 2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)
- router_tests.rs
- moe_dpas.cpp
- EngramParams
- rustico
- rustico-cuda/src/backend.rs
- mmq.cu
- convert_dflash.rs
- rustico-vulkan/src/backend.rs
- Backend trait (no CUDA types outside rustico-cuda)
- 2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance
- logs.rs
- dequantize
- NemoChonk<'m>
- PROGRESS.md - stato di avanzamento rustico
- 2026-12-10-kv-64k.it.md
- rustico-sycl/src/vision.rs
- toolcalls.rs
- Voci in ordine di priorità
- expert-sim/src/main.rs
- json
- ChatTemplateError
- inspect.rs
- D-043 Prefill SYCL con GEMM f32 a tile, non XMX joint_matrix
- rustico-gguf/src/lib.rs
- disk.rs
- dequant.h
- dflash_tests.rs
- quant.rs
- golden_nemochonk.rs
- threads.rs
- random_weights
- monitor.rs
- encode.rs
- rustico-cli/src/vision.rs
- chatopts.rs
- scalar.rs
- bench_experts.rs
- GgufFile
- Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model
- rustico-tokenizer/src/lib.rs
- rustico-gguf/src/tests.rs
- SYCL decode profile on B60 (2026-12-17)
- profile.rs
- Sampler Ref Build
- run.rs
- expert_trace.cpp
- stop.rs
- 2026-12-10-mmvq.it.md
- RouterConfig
- serve.rs
- rsycl.cpp
- Matrix
- ngram.rs
- 2026-12-11-speculative-ngram.it.md
- SYCL decode: graph probe, shared q8_1 input, direct logits download
- Q6Part
- advice.rs
- rustico-cuda/tests/multi_seq.rs
- 2026-12-09-cuda-backend.it.md
- 2026-12-10-cpu-avx512.it.md
- docs/budget-decode.md
- Distribuzione accessi agli esperti e hit rate cache VRAM
- Q6Part
- GgufWriter
- TokenType
- graph.rs
- rustico-server/src/lib.rs
- docs/GUIDA.md
- preprocess.rs
- .pass
- Tokenizer
- docs/bench/2026-12-10-kv-64k.md
- CachePolicy
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- Budget del decode con le misure reali (2026-12-09)
- tests/qsa.rs
- GgufWriter
- matvec.rs
- result
- Qwen4-35B-A3B model (qwen4exp)
- Cmd
- 2026-12-16-sycl-vulkan-opt.it.md
- 2026-12-10-flash-attention.it.md
- PROGRESS.md — Stato di avanzamento di rustico
- warp_sum
- golden_gpu.rs
- BlockQ8K
- ADR-001-stack.it.md
- DraftError
- embed.rs
- Tokenizer
- moe_dpas.rs
- quantize.rs
- Budget del decode con le misure reali (2026-12-09)
- stop.rs
- Media
- dpas.cpp
- rustico-server/src/vision.rs
- steps
- Baseline llama.cpp Qwen4-35B-A3B (2026-12-09)
- 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)
- src/hw.rs
- mtp_advance.rs
- instant
- steps
- ModelConfig
- golden_vk.rs
- ADR-005 — Stack Intel (piano futuro)
- 2026-12-17-f1-verify.md
- Tokenizer
- act_dump.cpp
- 2026-12-11-cpu-experts-q4km.it.md
- QuantType
- chat.rs
- 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)
- qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)
- HostBuffer
- docs/tecnica.html
- sys
- Intel Arc Pro B60 (BMG G21, 24 GB)
- rustico-cuda/tests/multi_seq.rs
- DraftError
- TokenType
- ThreadPool
- 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)
- 2026-12-10-mmq.it.md
- Speculative decoding con drafter n-gram (M7, prima parte)
- Buffer
- rsycl.h
- iq_buffer.rs
- 2026-12-10-scheduler.it.md
- Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- Q40Part
- docs/bench/2026-12-10-cpu-experts.md
- Q8Part
- tests/nemochonk.rs
- instant
- 2026-12-09-memory-plan.it.md
- 2026-12-16 — Decode workspace: what the pool costs per token
- SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)
- Qwen4 Jinja Chat Template (golden fixture)
- path
- docs/budget-decode.md
- CudaBackend Benchmark (truncated model full-GPU)
- vision.cpp
- nemochonk/config.rs
- VramPeak
- Misure hardware macchina di riferimento
- 2026-12-10-long-context.it.md
- 2026-12-18-c8-cuda-graphs.md
- src/mqa.rs
- Plan
- mxfp4_experts.rs
- environment
- Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60
- VisionConfig
- docs/adr/ADR-005-intel-stack.md
- rustico-sycl/tests/multi_seq.rs
- docs/bench/expert-access.md
- docs/bench/hw.md
- 2026-12-10-decode-sync.it.md
- src/mxfp4.rs
- golden_full.rs
- golden_sycl.rs
- src/dflash.rs
- Parser
- ModelConfig
- Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL
- Expert placement: routed experts in RAM, hot in VRAM cache
- Golden logits CPU reference vs llama.cpp
- 2026-12-19 — Greedy verification without downloading the logits (X2): +28% with n-gram speculation
- jobs
- PreprocessedImage
- docs/bench/2026-12-10-cpu-experts.md
- ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`
- 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s
- 2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization)
- lm_head.cpp
- 2026-12-11-tune-coding-quick.it.md
- 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- 2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity
- golden_dequant.rs
- 2. Dettaglio micro-benchmark e profiling per fase
- 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)
- CudaBackend Benchmark (truncated model full-GPU)
- ggml_round.rs
- prefill.rs
- 2026-12-18 — F3, first round: where the decode time goes, and four ideas that do not pay
- llamacpp
- rustico-intel
- reference/dflash.rs
- services
- build.sh script
- qsa_select
- Measured rustico CUDA state (decode, prefill, verify cost)
- q8_pair
- 2026-12-16-decode-workspace.it.md
- check.sh
- steps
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
- Workspace
- mmvq
- EngramParams
- ref
- render_ref.cpp
- args
- x-rustico-common
- MILESTONES.md - Piano di sviluppo
- GgufHeader
- Qwen4-35B-A3B model (qwen4exp)
- with
- rustico-moe/src/lib.rs
- x-rustico-env
- package-release.sh
- NemoChonk sulla Arc Pro B60: primo forward completo (2026-12-22)
- Xenithium on the Arc Pro B60: reference for plan X0 (2026-12-19)
- Xenithium sulla Arc Pro B60: riferimento per la voce X0 del piano (2026-12-19)
- StDir
- Fake
- release.yml
- CudaError
- SpecCosts
- VisionConfig
- normalize_tool_arguments
- Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video)
- golden.rs
- golden_vk.rs
- rustico-cuda/src/hwbench.rs
- release
- src/gdp.rs
- ConfigError
- Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60
- SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms
- 2026-12-19-xmx-probe.md
- ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`
- gemm.cpp
- ADR-004 — Secondo backend: Vulkan prima, ROCm dopo
- basic.cu
- 2026-12-19-expert-cache-size-3060.md
- xmx-probe/README.md
- 2026-12-19-vision-sycl.md
- LocalKind
- Cfg
- Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)
- THIRD_PARTY.md - Codice e dati di terze parti
- CHANGELOG
- 2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K)
- ngram_build.rs
- 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s
- ngram_build.rs
- 2026-12-11-vulkan-model-b60.it.md
- 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s
- ADR-004 — Secondo backend: Vulkan prima, ROCm dopo
- Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11
- scripts/build.sh
- .max_batch
- golden_sampler.rs
- State
- golden_sampler.rs
- LayerState

## God Nodes (most connected - your core abstractions)
1. `DeviceBuf` - 163 edges
2. `PROGRESS.md - stato di avanzamento rustico` - 154 edges
3. `GgmlType` - 151 edges
4. `WeightError` - 113 edges
5. `CudaBackend` - 112 edges
6. `RawCtx` - 108 edges
7. `chk()` - 107 edges
8. `DeviceBuf` - 103 edges
9. `SyclBackend` - 90 edges
10. `GgufModel` - 81 edges

## Surprising Connections (you probably didn't know these)
- `Stato misurato (commit `1bf5107`, OpenCL `--sycl 0`)` --references--> `qsa_select()`  [INFERRED]
  docs/piano-prestazioni-b60.md → crates/rustico-cuda/kernels/blocks.cu
- `Changes` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-verify.md → crates/rustico-sycl/cpp/rsycl.cpp
- `Modifiche` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-verify.it.md → crates/rustico-sycl/cpp/rsycl.cpp
- `F1 — Verifica multi-riga economica (sblocca lo speculative)` --references--> `mmvq()`  [INFERRED]
  docs/piano-b-line.md → crates/rustico-sycl/cpp/rsycl.cpp
- `1. Progressione cumulativa (`scripts/stream_bench.py --runs 2`, `--ctx 8192`, greedy)` --references--> `rsycl_qsa_prep()`  [INFERRED]
  docs/bench/2026-12-20-sycl-fase2.md → crates/rustico-sycl/cpp/blocks.cpp

## Import Cycles
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-sycl/tests/gdp.rs -> crates/rustico-sycl/tests/gdp.rs`
- 1-file cycle: `crates/rustico-cpu/src/kernels/mxfp4.rs -> crates/rustico-cpu/src/kernels/mxfp4.rs`
- 1-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/backend.rs`
- 1-file cycle: `crates/rustico-cpu/src/kernels/experts.rs -> crates/rustico-cpu/src/kernels/experts.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-backend/src/host.rs -> crates/rustico-backend/src/host.rs`
- 2-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/vision.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/mxfp4.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-model/src/qwen4exp/graph.rs -> crates/rustico-model/src/qwen4exp/mod.rs -> crates/rustico-model/src/qwen4exp/graph.rs`
- 2-file cycle: `crates/rustico-server/src/api.rs -> crates/rustico-server/src/lib.rs -> crates/rustico-server/src/api.rs`
- 2-file cycle: `crates/rustico-sycl/src/gdp.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/gdp.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`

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

## Communities (351 total, 38 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.06
Nodes (21): attend_names(), AttentionState, AttentionWeights, CudaBackend, DeltaNetState, DeltaNetWeights, EngramState, EngramWeights (+13 more)

### Community 1 - "SyclBackend"
Cohesion: 0.06
Nodes (46): bytes_f32(), DeltaSnaps, DevMoe, Raw, W4Dpas, EngramSnaps, f32_bytes(), GEMM_MIN_TOKENS (+38 more)

### Community 2 - "mount"
Cohesion: 0.06
Nodes (99): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+91 more)

### Community 3 - "rustico-sycl/src/lib.rs"
Cohesion: 0.05
Nodes (56): Call, Ctx, CTX, device_backend(), device_memory(), devices(), FLUSH_EVENTS, FREES (+48 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.04
Nodes (85): GPU thermal throttling 1700 -> 900 MHz after ~45 s, PCIe H2D 6.3 GB/s (~25% of Gen4 x16), IOMMU DMA-FQ, rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), rustico_cpu::CpuBackend, CpuExperts AVX2 expert FFN kernels (Q8_K activations), CudaBackend (+77 more)

### Community 5 - "Scheduler<F>"
Cohesion: 0.10
Nodes (7): State, Forward, Reuse, Extend, Fresh, Rewind, Slot<S, C>

### Community 6 - "M12 Backend Vulkan e stack Intel"
Cohesion: 0.12
Nodes (34): Args, at(), base64(), base64_and_byte_table(), Block, blocks(), by_update(), byte_chars() (+26 more)

### Community 7 - "rustico-sycl/src/nemochonk.rs"
Cohesion: 0.08
Nodes (37): AfterLayer, Attention, bytes_of(), FeedForward, Gdp, Layer, LayerState, Attention (+29 more)

### Community 8 - "Device"
Cohesion: 0.04
Nodes (19): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), pinned_bytes(), PINNED_NOW (+11 more)

### Community 9 - "rsycl_rec"
Cohesion: 0.11
Nodes (35): rsycl_rec(), rsycl_indexer_scores(), rsycl_mqa_attend(), bf16, DnWyNormGateK, DnWyPreK, DnWyScanK, DpasI8PrefillK (+27 more)

### Community 10 - "reference/mod.rs"
Cohesion: 0.07
Nodes (27): QsaDims, select_positions(), enabled(), imrope_equals_neox_for_text_positions(), matvec_and_swiglu(), parallel_matvec_equals_serial(), PARALLEL_MIN, rms_norm() (+19 more)

### Community 11 - "DeviceBuf"
Cohesion: 0.10
Nodes (18): Rope, Stream, Kernels, add_assign_f32(), axpy_f32(), fill_f32(), get_rows(), grid_rows() (+10 more)

### Community 12 - "hashmap"
Cohesion: 0.20
Nodes (9): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+1 more)

### Community 13 - "grammar.rs"
Cohesion: 0.05
Nodes (40): Allowed, CACHE_MASKS, Constraint, DEAD, Frame, Grammar, GrammarError, Schema (+32 more)

### Community 14 - "GGUF Values"
Cohesion: 0.07
Nodes (50): Scheduler, a_grammar_keeps_the_generated_text_inside_it(), a_new_scheduler_takes_over_the_clients_of_the_old_one(), a_request_with_images_starts_fresh_and_leaves_no_state_behind(), block_drafting_needs_a_drafter(), block_drafts_keep_greedy_output_identical(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again() (+42 more)

### Community 15 - "rustico-cuda/src/backend.rs"
Cohesion: 0.15
Nodes (14): TensorInfo, NemoChonkConfig, budgets_that_do_not_fit_are_refused(), config(), experts_fill_what_is_left_and_are_never_counted_twice(), GIB, Options, options() (+6 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.15
Nodes (6): Result, VkAttnState, Other, VkBuf, VkDeltaState, VulkanBackend

### Community 17 - "scheduler.rs"
Cohesion: 0.04
Nodes (48): Active, CacheMetrics, Client, collect(), EmbedJob, Event, Error, Logprobs (+40 more)

### Community 18 - "rustico-server/src/lib.rs"
Cohesion: 0.08
Nodes (35): ApiError, AppState, auth(), cache_json(), cache_stats(), chat_completions(), completions(), config() (+27 more)

### Community 19 - "mmq.cu"
Cohesion: 0.09
Nodes (9): coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo, enumerate(), Inner, instance() (+1 more)

### Community 20 - "O9 decode >= 40 tok/s @ 64k"
Cohesion: 0.09
Nodes (25): Expert VRAM cache with LFU decay policy, GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant (+17 more)

### Community 21 - "GgmlType"
Cohesion: 0.05
Nodes (37): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+29 more)

### Community 22 - "WeightError"
Cohesion: 0.08
Nodes (13): batched_ops_equal_reference(), CpuBackend, fits(), shape(), DeltaNetState, Matrix<'a>, WeightError, Missing (+5 more)

### Community 23 - "Backend"
Cohesion: 0.06
Nodes (4): Backend, HcDims, MoeDims, HcMixWeights<'a>

### Community 24 - "router.rs"
Cohesion: 0.07
Nodes (15): AliasCfg, Candidate, error(), Health, Router, secs(), splitmix(), Target (+7 more)

### Community 25 - "tune.rs"
Cohesion: 0.09
Nodes (40): a_candidate_must_beat_the_noise_to_be_adopted(), Args, Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), chrono_stamp(), cmdline(), code_text() (+32 more)

### Community 26 - "GgufModel"
Cohesion: 0.10
Nodes (33): DeviceReport, Heatmap, DeltaNetViews, EngramViews, HcMixViews, MoeViews, MtpViews, QsaViews (+25 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.09
Nodes (23): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+15 more)

### Community 28 - "2026-12-17-f1-verify.md"
Cohesion: 0.14
Nodes (14): 2026-12-17 — F1 chiusa: esperti letti una volta per esperto, soglia del GEMM a 192, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, Modifiche, mmvq MV_SORTED expert slots grouped by expert, Obiettivo, Risultati, test sorted_expert_slots_match_matvec_ids_bit_for_bit (+6 more)

### Community 29 - "MemPool"
Cohesion: 0.15
Nodes (9): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+1 more)

### Community 30 - "tests/hw.rs"
Cohesion: 0.15
Nodes (21): main(), main(), main(), main(), pick(), random_q8_0(), Rng, small_f16() (+13 more)

### Community 31 - "rsycl.cpp"
Cohesion: 0.06
Nodes (63): rsycl_matvec_ids(), rsycl_ctx, gpus(), hcs_sigm(), hcs_silu(), mgraph, mmvq(), mmvq_any() (+55 more)

### Community 32 - "ADR-004-second-backend.it.md"
Cohesion: 0.07
Nodes (29): RUSTICO_NVRTC runtime kernel compilation fallback, Test and validation: golden vs llama.cpp, greedy speculative identical, Working rules: one checklist item at a time, correct before fast, measure, Backend trait (no CUDA types outside rustico-cuda), Golden validation: relative to llama.cpp CUDA vs CPU (D-017), rustico-backend crate, rustico-cpu crate, rustico-cuda crate (+21 more)

### Community 33 - "rustico-cuda/src/lib.rs"
Cohesion: 0.11
Nodes (16): MoeWeights, SharedExpertWeights, ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, kerr(), u32a(), VIT_MAX_TOKENS (+8 more)

### Community 34 - "rustico-quant/src/lib.rs"
Cohesion: 0.16
Nodes (26): block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs(), block_iq4_nl() (+18 more)

### Community 35 - "backend_ops.rs"
Cohesion: 0.18
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 36 - "reasoning.rs"
Cohesion: 0.08
Nodes (27): budget_from(), ChatDefaults, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), mistral_effort(), mistral_tags_and_efforts(), MISTRAL_THINK (+19 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.13
Nodes (32): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+24 more)

### Community 38 - "golden_blocks.rs"
Cohesion: 0.14
Nodes (42): route(), norm_gated(), combine(), gated_mean(), init(), init_repeats_and_combine_scales(), mix(), mix_with_zero_projections_is_half_the_normed_mean() (+34 more)

### Community 39 - "8. Piano di lavoro operativo (branch `feature/sycl-esimd-kernels`)"
Cohesion: 0.05
Nodes (40): 1. Che cos'è, 2. Numeri pubblicati sulla B60 (1 scheda) e confronto, 3.10 Serving, 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6), 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe, 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto, 3.4 Hyper-connections fuse, 3.5 lm_head a due stadi e scelta sul dispositivo (+32 more)

### Community 40 - "gpu.rs"
Cohesion: 0.11
Nodes (23): Args, run(), a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit(), device_memory() (+15 more)

### Community 41 - "plan.rs"
Cohesion: 0.18
Nodes (21): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), buffers(), dims(), GEMM_TILE (+13 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.11
Nodes (15): bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum(), Mt19937 (+7 more)

### Community 43 - "SyclDevice"
Cohesion: 0.14
Nodes (16): indexer_scores(), mqa_attend(), top_cells(), SyclDevice, DIM, floats(), HEADS, INDEX_DIM (+8 more)

### Community 44 - "M16 Dashboard v2: log, playground interattivo, ispezione richieste"
Cohesion: 0.07
Nodes (28): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench, ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences (+20 more)

### Community 45 - "respond"
Cohesion: 0.10
Nodes (16): Timings, Usage, emit_one(), Kind, Chat, Completion, Piece, Done (+8 more)

### Community 46 - "DeviceBuf"
Cohesion: 0.18
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 47 - "backend_ops.rs"
Cohesion: 0.11
Nodes (13): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), follow(), Guard, list(), Live (+5 more)

### Community 48 - "logs.rs"
Cohesion: 0.13
Nodes (15): global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer (+7 more)

### Community 49 - "GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)"
Cohesion: 0.08
Nodes (44): Weights read per token: 378 MB experts + 1914 MB VRAM, APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Experts read per decode token ~378 MB, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128) (+36 more)

### Community 50 - "hardware.rs"
Cohesion: 0.12
Nodes (26): an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, Hardware, Auto, Desktop (+18 more)

### Community 51 - "State"
Cohesion: 0.09
Nodes (3): ModelRunner<'_, 'm, B>, Checkpoint, State

### Community 52 - "scalar.rs"
Cohesion: 0.13
Nodes (38): argmax_before(), items(), rsycl_argmax_rows(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_conv_l2(), rsycl_dn_delta(), rsycl_dn_delta_norm_gate() (+30 more)

### Community 53 - "rsycl_ctx"
Cohesion: 0.05
Nodes (41): rsycl_ctx, dn_pf, dn_pf_cap, ev, exec, graph, keep_cols, keep_ready (+33 more)

### Community 54 - "blocks.cu"
Cohesion: 0.13
Nodes (21): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+13 more)

### Community 55 - "Harness golden (top-1 / KL vs llama.cpp, D-017)"
Cohesion: 0.28
Nodes (8): Per-row bit identity in multi-row kernels, Mandatory verifications per item (matvec tests, golden SYCL, clippy, speculative identity, bench), Harness golden (top-1 / KL vs llama.cpp, D-017), Greedy output identical with/without speculative, M2 Implementazione di riferimento su CPU, Prompt golden 04-chat (anno bisestile, reasoning low), D-017 golden criteria (top-1 ≥ CUDA−2pt and ≥90%, KL ≤ 2× CUDA), Harness golden dei logit

### Community 56 - "docs/bench/2026-12-11-speculative-ngram.md"
Cohesion: 0.10
Nodes (6): ConfigError, Done, Scheduler<F>, Work, Decode, Prefill

### Community 57 - "ModelControl"
Cohesion: 0.11
Nodes (13): a_failed_load_is_reported_not_retried(), a_fixed_model_cannot_be_unloaded_and_quit_wakes_the_supervisor(), a_request_waits_for_the_load_and_the_supervisor_sees_it(), Inner, ModelControl, ModelState, Loaded, Loading (+5 more)

### Community 58 - "kernels/experts.rs"
Cohesion: 0.06
Nodes (35): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, DN_TILE, ExpertError, Shape, Unsupported (+27 more)

### Community 59 - "Cmd"
Cohesion: 0.20
Nodes (22): implementation(), supported(), avx2_is_bit_identical_to_scalar(), avx512_is_bit_identical_to_scalar(), bit_identical(), block_bytes(), FF, host_bytes_and_calibration() (+14 more)

### Community 60 - "GraphError"
Cohesion: 0.12
Nodes (7): Target, GraphError, Backend, Usage, View, Model<'m, B>, Workspace

### Community 61 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 62 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 63 - "instant"
Cohesion: 0.16
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 64 - "RawCtx"
Cohesion: 0.10
Nodes (62): ATTEND_SPLIT_TOKENS, rsycl_argmax_rows(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_conv_l2(), rsycl_dn_delta(), rsycl_dn_delta_norm_gate(), rsycl_dn_delta_norm_gate_prefill() (+54 more)

### Community 65 - "2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)"
Cohesion: 0.07
Nodes (21): rms_norm_f32(), softmax_f32(), block_max(), block_sum(), warp_sum(), mmvq_impl(), mmvq_warp_rows(), vit_attention() (+13 more)

### Community 66 - "router_tests.rs"
Cohesion: 0.17
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 67 - "moe_dpas.cpp"
Cohesion: 0.08
Nodes (39): bf16, by_row_tier(), i8_group_accum(), launch_moe_dn(), launch_moe_gu(), MoeDpasDnK, MoeDpasGuK, MoeRoutePack (+31 more)

### Community 68 - "EngramParams"
Cohesion: 0.16
Nodes (16): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights, DeltaNetWeights<'a> (+8 more)

### Community 69 - "rustico"
Cohesion: 0.18
Nodes (11): resources, devices, reservations, command, deploy, image, ipc, ports (+3 more)

### Community 70 - "rustico-cuda/src/backend.rs"
Cohesion: 0.04
Nodes (39): ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, dn_chunk_cfg(), DN_CHUNK_MIN, EXPERT_MMVQ_MAX (+31 more)

### Community 71 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 72 - "convert_dflash.rs"
Cohesion: 0.08
Nodes (31): a_folder_converts_to_a_gguf_with_the_same_values(), Args, config(), convert(), DflashConfig, Dir, folder(), int() (+23 more)

### Community 73 - "rustico-vulkan/src/backend.rs"
Cohesion: 0.08
Nodes (22): EngramMark, gemm_ids_of(), GEMM_MIN_TILES, GEMM_MIN_TOKENS, gemm_of(), GpuMoe, ids_variant(), PipeCache (+14 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.06
Nodes (31): dn_conv(), dn_delta(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA) (+23 more)

### Community 75 - "2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance"
Cohesion: 0.11
Nodes (18): rsycl_topk_parts(), tk_before(), 2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance, Greedy identity, 2026-12-18 — F2: drafter DFlash 2 sulla B60 (SYCL), tok/s e accettazione, Cosa gira sul dispositivo, Dove va il tempo, prossimi passi, Identità greedy (+10 more)

### Community 76 - "logs.rs"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 77 - "dequantize"
Cohesion: 0.13
Nodes (15): TABLE, quantize(), bf16_to_f32(), dequantize(), is_supported(), QuantError, SizeMismatch, Unsupported (+7 more)

### Community 78 - "NemoChonk<'m>"
Cohesion: 0.15
Nodes (9): gdp_token(), GdpInputs, GdpWeights, LayerState, MIN_WEIGHT_SUM, NemoChonk, NemoChonk<'m>, QK_EPS (+1 more)

### Community 79 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.05
Nodes (75): Vision usage: describe and image_url data URLs, Trait Backend (CpuBackend / CudaBackend), M0 Setup, ricognizione e baseline, M15 Vision (Qwen4 mmproj, qwen3vl_merger), M16e Config, slot, hardware: throttling e sensori Intel xe, refresh regolabile, M1 GGUF loader, quantizzazioni, tokenizer, M2 Riferimento CPU (lento ma corretto), M3 Backend CUDA di base (+67 more)

### Community 80 - "2026-12-10-kv-64k.it.md"
Cohesion: 0.08
Nodes (26): flash_attention_matches test, Split-cell attention (flash-decoding) + qsa_attend_combine, golden_full test (full model), Laptop GPU thermal throttling, qsa_attend_part kernel, Quantized KV cache f16/q8_0 (block_q8_0), rustico bench (llama-bench style), backend_ops::sparse_attention_matches test (+18 more)

### Community 81 - "rustico-sycl/src/vision.rs"
Cohesion: 0.11
Nodes (21): PHASE_NS, Pooled, rsycl_vit_add(), rsycl_vit_attention(), rsycl_vit_convert(), rsycl_vit_gelu(), rsycl_vit_layernorm(), rsycl_vit_linear() (+13 more)

### Community 82 - "toolcalls.rs"
Cohesion: 0.14
Nodes (20): argument_text_without_parameter_blocks_passes_through(), arguments_to_json(), CALL1, CLOSE, CLOSEP, content(), inline_call_without_newlines(), malformed_json_arguments_pass_through() (+12 more)

### Community 83 - "Voci in ordine di priorità"
Cohesion: 0.08
Nodes (23): AGENTS.md, C0 — Misura di partenza e costo della verifica (prerequisito, nessun codice), C1 — Prefill: pezzi più grandi e anello di upload dimensionato in byte, C2 — Prefill: quota della CPU per gli esperti con pochi token, C3 — Decode: una parte degli esperti mancanti sul PCIe invece che sulla CPU, C4 — Verifica a più token economica (prerequisito di C5 e C6), C5 — MTP su CUDA rivalutato, con soglia di confidenza, C6 — DFlash2 sul dispositivo CUDA (+15 more)

### Community 84 - "expert-sim/src/main.rs"
Cohesion: 0.31
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 85 - "json"
Cohesion: 0.18
Nodes (10): main(), post(), VramPeak, complete(), main(), complete(), main(), main() (+2 more)

### Community 86 - "ChatTemplateError"
Cohesion: 0.15
Nodes (10): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, raise_exception_is_reported(), Raised (+2 more)

### Community 87 - "inspect.rs"
Cohesion: 0.13
Nodes (20): cache_type(), clip(), collapse(), collapse_and_ranges(), config(), fmt_dims(), GIB, md_cell() (+12 more)

### Community 88 - "D-043 Prefill SYCL con GEMM f32 a tile, non XMX joint_matrix"
Cohesion: 0.18
Nodes (13): 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought, SYCL decode 25 ms/token breakdown: small Q8_0 matvecs 6.4 ms, SYCL matvec uses all 32 lanes per block, Not measured / still open, RUSTICO_SYCL_PROFILE / RUSTICO_VK_PROFILE per-kernel profiling, Result, SYCL on B60: pp512 468, tg128 39.7 tok/s, Tiled GEMM plus moe_sort per-expert GEMM (+5 more)

### Community 89 - "rustico-gguf/src/lib.rs"
Cohesion: 0.13
Nodes (19): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+11 more)

### Community 90 - "disk.rs"
Cohesion: 0.08
Nodes (35): block(), BlockFile, Counters, damaged_or_foreign_files_are_misses(), decode(), DiskCache, DiskStats, encode() (+27 more)

### Community 91 - "dequant.h"
Cohesion: 0.14
Nodes (35): bitf(), block_bytes(), block_vals(), byteof(), f16(), grid4(), grid8(), half_to_float() (+27 more)

### Community 92 - "dflash_tests.rs"
Cohesion: 0.08
Nodes (25): B, conv(), D, EPS, F, GRP, H, heads_norm_rope() (+17 more)

### Community 93 - "quant.rs"
Cohesion: 0.08
Nodes (40): Blas, dequant(), dequant_view(), has_mmq(), has_mmvq(), is_supported(), matmul(), matmul_view() (+32 more)

### Community 94 - "golden_nemochonk.rs"
Cohesion: 0.11
Nodes (17): metadata(), Rng, toy(), VOCAB, argmax(), compare(), golden_dir(), kl() (+9 more)

### Community 95 - "threads.rs"
Cohesion: 0.14
Nodes (25): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+17 more)

### Community 96 - "random_weights"
Cohesion: 0.20
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 97 - "monitor.rs"
Cohesion: 0.18
Nodes (15): advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb(), raw_snapshot() (+7 more)

### Community 98 - "encode.rs"
Cohesion: 0.25
Nodes (15): block_q4_0(), block_q4_k(), block_q5_k(), block_q6_k(), block_q8_0(), BlockFn, can_quantize(), f16() (+7 more)

### Community 99 - "rustico-cli/src/vision.rs"
Cohesion: 0.12
Nodes (14): EmbedCache, EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageKey, ImageTower, img() (+6 more)

### Community 101 - "scalar.rs"
Cohesion: 0.12
Nodes (22): available(), dot_fn(), entry!, available(), detected(), dot_fn(), iq1_m_512(), entry! (+14 more)

### Community 102 - "bench_experts.rs"
Cohesion: 0.17
Nodes (13): Args, check_copy(), copies_that_leave_no_margin_are_refused(), copy_or(), et(), Layer, RAM_MARGIN, Raw (+5 more)

### Community 103 - "GgufFile"
Cohesion: 0.22
Nodes (8): GgufFile, EncoderError, Missing, Shape, Size, Type, load(), matches_llama_cpp_on_synthetic_images()

### Community 104 - "Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model"
Cohesion: 0.14
Nodes (15): CpuBackend, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-09 — Harness golden dei logit: riferimento CPU contro llama.cpp, Golden logits harness (top-1, KL vs llama.cpp), tests/golden/logits/prompts corpus (7 prompts, 491 tokens), tools/logit-dump, 2026-12-09 — Perplexity su wikitext-2: riferimento CPU contro llama.cpp, APP.md sec.10 criterion (+-1% PPL vs llama.cpp) (+7 more)

### Community 105 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.24
Nodes (5): Fragment, Text, Token, TokenId, Tokenizer

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.13
Nodes (23): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, parse_split_path(), split_err(), split_path(), split_u64(), bad_alignment_rejected() (+15 more)

### Community 107 - "SYCL decode profile on B60 (2026-12-17)"
Cohesion: 0.09
Nodes (35): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+27 more)

### Community 108 - "profile.rs"
Cohesion: 0.14
Nodes (20): ALL, Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB (+12 more)

### Community 109 - "Sampler Ref Build"
Cohesion: 0.14
Nodes (15): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text (+7 more)

### Community 110 - "run.rs"
Cohesion: 0.12
Nodes (9): build(), open(), report(), Args, generate(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, Utf8Stream (+1 more)

### Community 111 - "expert_trace.cpp"
Cohesion: 0.05
Nodes (22): main(), state, buf, dir, seen, want, write_tensor(), json (+14 more)

### Community 112 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 113 - "2026-12-10-mmvq.it.md"
Cohesion: 0.13
Nodes (17): VRAM expert cache, Router logits wait (host sync), 2026-12-10 — Primo run del modello intero con il MoE ibrido, Conclusioni, Dove va il tempo (run 3, contatori di `CudaBackend::moe_profile`, ~53 ms per token), --expert-stats persisted expert statistics, Hybrid MoE (GPU expert cache + CPU missed experts), 2026-12-10 — mmvq (attivazioni q8_1 + `dp4a`) ed esperti raggruppati (+9 more)

### Community 114 - "RouterConfig"
Cohesion: 0.14
Nodes (15): BlockDrafter, C0 - Baseline measurement and verification cost, C1 - Larger prefill chunks and byte-sized upload ring, C2 - Prefill CPU share for low-token experts, C3 - Decode PCIe share of missing experts, C4 - Cheap multi-token verification, C5 - MTP on CUDA with confidence threshold, C6 - DFlash2 drafter on CUDA (+7 more)

### Community 115 - "serve.rs"
Cohesion: 0.13
Nodes (22): apply_hardware(), apply_profile(), Args, device_memory(), disk_tag(), drop_file_cache(), engram_stats_file(), ENGRAM_STATS_ROWS (+14 more)

### Community 116 - "rsycl.cpp"
Cohesion: 0.05
Nodes (78): byte_of(), bytes_ne0(), dp4a(), g64hi(), g64lo(), GridPart, d, g (+70 more)

### Community 117 - "Matrix"
Cohesion: 0.13
Nodes (20): MtpDims, matmul(), HcMixWeights, Matrix, Layer, Mixer, Recurrent, Sparse (+12 more)

### Community 118 - "ngram.rs"
Cohesion: 0.30
Nodes (19): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), f32_matvec_matches_its_arithmetic_bit_for_bit(), fixture() (+11 more)

### Community 119 - "2026-12-11-speculative-ngram.it.md"
Cohesion: 0.13
Nodes (17): Disco (L2) e slot, stessa macchina, Disco (L2) e slot, stessa macchina, KV disk cache L2 (--kv-disk-cache, zstd), Base path not bit-for-bit deterministic (experts GPU/CPU, sum order), Prefix cache L1 (RAM, --prefix-cache-ram), Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`, test prefix_cache_serves_shared_blocks, test rewind_matches_fresh_sequence (+9 more)

### Community 120 - "SYCL decode: graph probe, shared q8_1 input, direct logits download"
Cohesion: 0.15
Nodes (19): SYCL device ordering: OpenCL vs Level Zero backends, 1. Graph of the decode step: measured, not adopted, 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download, 2. One q8_1 copy of a block's input, 3. Logits download, test a_kept_input_gives_the_same_bits, Checks, Logits download straight into caller slice (no per-token allocation) (+11 more)

### Community 121 - "Q6Part"
Cohesion: 0.11
Nodes (19): q6_k_dotp(), q6_k_pre(), Q6Part, bq8, d, sc, uo, v (+11 more)

### Community 122 - "advice.rs"
Cohesion: 0.21
Nodes (19): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+11 more)

### Community 123 - "rustico-cuda/tests/multi_seq.rs"
Cohesion: 0.20
Nodes (12): argmax(), check(), forward_multi_matches_single(), forward_multi_matches_single_cpu(), max_diff(), multi_case(), Logits, All (+4 more)

### Community 124 - "2026-12-09-cuda-backend.it.md"
Cohesion: 0.11
Nodes (16): 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU, Correttezza (stesso comando), CudaBackend, llama.cpp decode baseline 37.4 tok/s, Osservazioni, RTX 3060 Laptop 6 GB (sm_86), Tempo per op sui pesi reali, Velocità del modello troncato (4 layer + testa) (+8 more)

### Community 125 - "2026-12-10-cpu-avx512.it.md"
Cohesion: 0.09
Nodes (22): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, rustico-cpu kernels/avx512.rs, rustico bench-experts command, avx2/avx512_is_bit_identical_to_scalar tests, Runtime dispatch AVX-512 / AVX2 / scalar (RUSTICO_NO_AVX512) (+14 more)

### Community 126 - "docs/budget-decode.md"
Cohesion: 0.22
Nodes (12): GdpDims, gdp_scratch_len(), Device, floats(), matches_the_cpu_reference_for_any_split_of_the_tokens(), model_dims(), time_of_a_model_layer(), Token (+4 more)

### Community 127 - "Distribuzione accessi agli esperti e hit rate cache VRAM"
Cohesion: 0.14
Nodes (19): llama.cpp --n-cpu-moe (-ncmoe) layer-static expert placement, Concentrazione degli accessi (per layer, media sui 40 layer), Conclusioni, Corpus (116 774 token), Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09), Distribuzione accessi agli esperti e hit rate cache VRAM, tools/expert-sim (byte hit-rate simulator), tools/expert-trace (+11 more)

### Community 128 - "Q6Part"
Cohesion: 0.11
Nodes (18): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+10 more)

### Community 129 - "GgufWriter"
Cohesion: 0.15
Nodes (16): DEFAULT_ALIGNMENT, GgufWriter, PendingTensor, put_str(), put_value(), streamed_file_equals_the_buffered_one(), StreamWriter, StreamWriter<W> (+8 more)

### Community 130 - "TokenType"
Cohesion: 0.12
Nodes (14): Result, TokenizerError, Invalid, Missing, Unsupported, TokenType, Byte, Control (+6 more)

### Community 131 - "graph.rs"
Cohesion: 0.15
Nodes (12): AttentionMark, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse, LayerState, Recurrent, Sparse (+4 more)

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.25
Nodes (17): aligned16(), dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at() (+9 more)

### Community 133 - "docs/GUIDA.md"
Cohesion: 0.11
Nodes (22): AGENTS.md (agent instructions), APP.md (rustico specification), Docker multi-stage CUDA image, Online advice rules (7 rules, evidence thresholds), Install: make check/build, build.sh chooses CUDA/NVRTC/CPU, Common problems table, Docker: mount real folder, symlinks break in container, Chat template and reasoning controls (effort, budget, format) (+14 more)

### Community 134 - "preprocess.rs"
Cohesion: 0.19
Nodes (17): bicubic(), cfg(), clip8(), decode(), flat_image_stays_flat_and_normalizes(), png_roundtrip_decodes(), PRECISION_BITS, PreprocessError (+9 more)

### Community 135 - ".pass"
Cohesion: 0.23
Nodes (4): Context, DFlash<'a, D>, dot(), PassOut

### Community 136 - "Tokenizer"
Cohesion: 0.13
Nodes (12): Bigram, Bpe, EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES (+4 more)

### Community 137 - "docs/bench/2026-12-10-kv-64k.md"
Cohesion: 0.05
Nodes (49): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Open issue: prefill 3.1x slower than llama.cpp at 64k, Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style) (+41 more)

### Community 138 - "CachePolicy"
Cohesion: 0.17
Nodes (7): Admission, CachePolicy, evict_coldest_empties_the_lowest_scores_first(), Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.38
Nodes (17): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+9 more)

### Community 140 - "Budget del decode con le misure reali (2026-12-09)"
Cohesion: 0.22
Nodes (9): 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39), 2. Calibrazione su llama.cpp, 3. Proiezione per rustico @ 64k, 4. Conclusioni, 5. Aggiornamento: hit rate misurato (stesso giorno), 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M, Budget del decode con le misure reali (2026-12-09), Peso di ogni leva (IQ3_XXS, punto medio hit 30%, BW 16 → 24.8 ms, 40.3 tok/s) (+1 more)

### Community 141 - "tests/qsa.rs"
Cohesion: 0.17
Nodes (18): attend(), attention_matches_the_reference_and_a_token_alone_gives_the_same_bits(), floats(), HD, KPOOL, KVD, N_HEAD, N_KV (+10 more)

### Community 142 - "GgufWriter"
Cohesion: 0.05
Nodes (36): Value, Array, Bool, F32, F64, I16, I32, I64 (+28 more)

### Community 143 - "matvec.rs"
Cohesion: 0.22
Nodes (20): is_stub(), dpas_i8_bandwidth_b60(), lm_head_2stage_matches_cpu_top1_and_is_bit_identical_across_m(), lm_head_2stage_qwen4_bench_b60(), a_kept_input_gives_the_same_bits(), cases(), device_top_k_matches_the_host(), f16_bits() (+12 more)

### Community 144 - "result"
Cohesion: 0.13
Nodes (14): VkBackendError, Host, Vk, Result, spirv(), vk(), VkError, NoDevice (+6 more)

### Community 145 - "Qwen4-35B-A3B model (qwen4exp)"
Cohesion: 0.07
Nodes (29): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), Engram n-gram embedding table (20B params), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Gated DeltaNet linear attention (30 layers), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks) (+21 more)

### Community 146 - "Cmd"
Cohesion: 0.09
Nodes (21): Cli, Cmd, Bench, BenchExperts, ConvertDflash, ConvertNemochonk, Describe, Hw (+13 more)

### Community 147 - "2026-12-16-sycl-vulkan-opt.it.md"
Cohesion: 0.17
Nodes (13): Decision D-043: XMX joint_matrix rejected, RUSTICO_SYCL_PROFILE profiling, SYCL tiled GEMM (64x128, local memory, decode in groups of 8), GEMM_MIN_TOKENS 16 -> 192, GEMM_MIN_TOKENS 16 -> 192, 2026-12-17 — rustico against llama.cpp on the Arc Pro B60, 2026-12-17 — rustico contro llama.cpp sulla Arc Pro B60, KHR_coopmat / XMX cooperative matrices (+5 more)

### Community 148 - "2026-12-10-flash-attention.it.md"
Cohesion: 0.13
Nodes (14): ADR-003 chunked Gated DeltaNet, bench_block_ops_gpu, dn_delta_chunked_16_64 kernel, 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, CudaOptions::flash_attention (+6 more)

### Community 149 - "PROGRESS.md — Stato di avanzamento di rustico"
Cohesion: 0.03
Nodes (92): Tiered KV: VRAM / pinned RAM / disk, Prefix/KV cache tiers L0 VRAM, L1 RAM, L2 disk, K/V rows in mapped pinned RAM (--kv-offload), Cache tiers: expert cache, prefix L1/L2, Engram, slots, M13 GEMM a tile per prefill: pp512 25.8 -> 468 tok/s; joint_matrix XMX scartato (D-043), Intel Arc Pro B60 (BMG G21, Thunderbolt), B-Line (fork Apache-2.0 di Xenithium, C++20/SYCL/ESIMD), B-Line F0: roofline del decode e costo della verifica (+84 more)

### Community 150 - "warp_sum"
Cohesion: 0.35
Nodes (11): a_backend_device_matches_the_host_pass(), causal_rows_ignore_later_rows(), configs_the_arithmetic_does_not_cover_are_refused(), FakeTarget, features(), flat(), pass_matches_an_f64_reference(), Rng (+3 more)

### Community 151 - "golden_gpu.rs"
Cohesion: 0.28
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 152 - "BlockQ8K"
Cohesion: 0.15
Nodes (33): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+25 more)

### Community 153 - "ADR-001-stack.it.md"
Cohesion: 0.17
Nodes (13): ADR-001 — Stack: Rust + cudarc + kernel `.cu` propri, nessun framework ML nel percorso core, Alternative scartate, Conseguenze, Contesto, cudarc (CUDA driver bindings), Decisione, No ML framework (candle/burn/tch) in core path, Own GGUF parser on memmap2 (zero-copy) (+5 more)

### Community 154 - "DraftError"
Cohesion: 0.12
Nodes (14): top_k(), berr(), Bufs, DFlash, DFlash<'a, Host>, DraftDevice, ensure(), Host (+6 more)

### Community 155 - "embed.rs"
Cohesion: 0.22
Nodes (9): base64(), embeddings(), inputs(), INSTRUCT, JUDGE, loaded(), MAX_ITEMS, MODEL_LOAD_WAIT (+1 more)

### Community 156 - "Tokenizer"
Cohesion: 0.14
Nodes (13): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Forward::forward_batch, Model::forward_multi, forward_multi_matches_single test (+5 more)

### Community 157 - "moe_dpas.rs"
Cohesion: 0.12
Nodes (14): argmax_rows_matches_host_reference(), delta_net_lazy_replay_matches_sequential_bit_for_bit(), f32_bytes(), dpas_i8_matches_cpu_and_is_bit_identical_across_m(), rel_err(), f32_bytes(), hc_dpas_fused_is_bit_identical_across_n_and_matches_cpu(), run() (+6 more)

### Community 158 - "quantize.rs"
Cohesion: 0.10
Nodes (40): Args, Arr, bf16_rounds_to_nearest_even(), checkpoint(), data_is_big(), encode_tensor(), export_mmproj(), gptq_becomes_q4_0_exactly() (+32 more)

### Community 159 - "Budget del decode con le misure reali (2026-12-09)"
Cohesion: 0.13
Nodes (15): Budget di questo quant (IQ3_XXS GSQ-RCO), Confronto con UD-Q4_K_M (header letto da Hugging Face, 2026-12-09), Dump: Engram (split 2/2), Dump: file principale (split 1/2), Metadata, Metadata, Modello target: Qwen4-35B-A3B — dump GGUF, Scoperte rispetto ad APP.md §3 (+7 more)

### Community 160 - "stop.rs"
Cohesion: 0.29
Nodes (9): Args, check(), Hooks, measure(), MemInfo, run(), Tokens, tokens_are_in_range_and_reproducible() (+1 more)

### Community 161 - "Media"
Cohesion: 0.30
Nodes (9): State<B>, chunks_agree_with_the_whole(), image_tokens_and_text_after_them(), img(), Media, overlaps(), overlaps_slice_the_embeddings(), rope_positions() (+1 more)

### Community 162 - "dpas.cpp"
Cohesion: 0.19
Nodes (22): bf16, dense_i8_offset(), dispatch_bf16_ks(), dispatch_hc_down_ks(), dispatch_ks(), dispatch_m(), DpasBf16Kernel, DpasI8Kernel (+14 more)

### Community 163 - "rustico-server/src/vision.rs"
Cohesion: 0.11
Nodes (24): a_video_is_a_sequence_of_frames_with_their_times(), base64_decode(), base64_decodes_with_and_without_padding(), data_url(), EncodedImage, expand_pads(), expand_videos(), extract_images() (+16 more)

### Community 164 - "steps"
Cohesion: 0.12
Nodes (15): runs-on, steps, env, CMAKE_POLICY_VERSION_MINIMUM, jobs, cpu-only, name, on (+7 more)

### Community 165 - "Baseline llama.cpp Qwen4-35B-A3B (2026-12-09)"
Cohesion: 0.12
Nodes (17): Baseline di riferimento per rustico (quant IQ3_XXS, senza MTP), Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09), Comandi (prima passata), Configurazione, Baseline llama.cpp Qwen4-35B-A3B (2026-12-09), Esperti in VRAM (`-t 8`, contesto vuoto, tg128, `-r 3`), Baseline llama.cpp: >= 30 tok/s @ 64k (M4 exit criterion), Osservazioni (+9 more)

### Community 166 - "2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C1: pezzi di prefill più grandi su CUDA (RTX 3060 Laptop 6 GB), Controlli, Modifica, Non fatto, `rustico bench --pp N --tg 0 --depth 0 --batch B --ctx 8192|16384` (+4 more)

### Community 167 - "src/hw.rs"
Cohesion: 0.20
Nodes (16): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+8 more)

### Community 168 - "mtp_advance.rs"
Cohesion: 0.15
Nodes (4): Arena, mtp_advance_long_prompt_matches_token_by_token(), T2, T3

### Community 169 - "instant"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C1b: the expert cache lends VRAM to big prefill passes (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C1b: la cache esperti presta VRAM ai grandi passi di prefill (RTX 3060 Laptop 6 GB), Controlli, Il problema lasciato da C1, Modifica, Non fatto (+4 more)

### Community 170 - "steps"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C5: MTP with a confidence threshold on CUDA — no gain on 6 GB (RTX 3060 Laptop), Also in this step: golden CUDA, and a regression it led to, Change, Decision, Identity of the greedy text (AGENTS.md §6) — corrected on 2026-12-18 (`2026-12-18-calibration.md`), 2026-12-18 — C5: MTP con soglia di confidenza su CUDA — nessun guadagno sui 6 GB (RTX 3060 Laptop), Anche in questo passo: golden CUDA, e una regressione che ne è nata, Decisione (+4 more)

### Community 171 - "ModelConfig"
Cohesion: 0.13
Nodes (30): Out, prefetch(), activations(), activations_quantize_like_the_reference(), add_block(), block(), BLOCK, BLOCK_BYTES (+22 more)

### Community 172 - "golden_vk.rs"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C0: CUDA baseline and verify-pass cost (RTX 3060 Laptop 6 GB), Baseline (runs 2 and 3, tok/s), 2026-12-18 — C0: baseline CUDA e costo del passo di verifica (RTX 3060 Laptop 6 GB), Baseline (run 2 e 3, tok/s), Lettura, Non fatto / prossimo, Passo di verifica, testo vero, ms per passata (run 2 / run 3), Not done / next (+2 more)

### Community 173 - "ADR-005 — Stack Intel (piano futuro)"
Cohesion: 0.25
Nodes (8): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Contesto, Decisione proposta, Fasce hardware, Opzioni di stack, Rischi

### Community 174 - "2026-12-17-f1-verify.md"
Cohesion: 0.18
Nodes (12): Per-expert MoE prefill experiment (discarded), moe_sort counting sort of expert slots, 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192, Changes, Checks, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, mmvq MV_SORTED expert slots grouped by expert (+4 more)

### Community 175 - "Tokenizer"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C2: the CPU computes the uncached experts few prompt tokens use (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C2: la CPU calcola gli esperti non in cache usati da pochi token del prompt (RTX 3060 Laptop 6 GB), Controlli, Modifica, Non fatto, Risultati (pp tok/s, due ripetizioni) (+2 more)

### Community 176 - "act_dump.cpp"
Cohesion: 0.10
Nodes (22): Prefix, a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED (+14 more)

### Community 177 - "2026-12-11-cpu-experts-q4km.it.md"
Cohesion: 0.17
Nodes (9): AVX2 CPU expert kernels (IQ4_XS, Q4_K, Q5_K, Q6_K), test avx2_is_bit_identical_to_scalar, bench-experts (18.3 GB/s ~72% RAM bandwidth), Kernel CPU degli esperti per UD-Q4_K_M (M14b), Qwen4-35B-A3B-UD-Q4_K_M model, Kernel CPU degli esperti per UD-Q4_K_M (M14b), Contesto a ~196k con UD-Q4_K_M, Contesto a ~196k con UD-Q4_K_M (+1 more)

### Community 178 - "QuantType"
Cohesion: 0.11
Nodes (17): QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S, Iq2Xs (+9 more)

### Community 179 - "chat.rs"
Cohesion: 0.23
Nodes (8): float_repr_like_python(), generation_tags_become_noops(), NAME, py_float_repr(), RAISED_PREFIX, strip_generation_tags(), tojson(), write_py_json()

### Community 180 - "2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C3: parte degli esperti mancanti sul PCIe nel decode — risultato negativo (RTX 3060 Laptop 6 GB), Cosa è stato provato, Decisione, Perché (non misurato a parte), Risultati (decode tok/s), Results (decode tok/s) (+2 more)

### Community 181 - "qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — Start-up CPU calibration: what it decides, how it moves, and what it does to A/B runs (RTX 3060 Laptop 6 GB), Change and rules, Does the decision it takes matter?, How the measure moves, 2026-12-18 — Calibrazione CPU all'avvio: cosa decide, come si muove e cosa fa alle prove A/B (RTX 3060 Laptop 6 GB), Come si muove la misura, Cosa fa alle misure, La decisione che prende conta? (+2 more)

### Community 182 - "HostBuffer"
Cohesion: 0.15
Nodes (9): HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range(), sum(), sum_avx2() (+1 more)

### Community 183 - "docs/tecnica.html"
Cohesion: 0.07
Nodes (33): Web dashboard and playground, Expert placement: routed experts in RAM, hot in VRAM cache, Decode flow: GPU cached experts + CPU cold experts in parallel, Long context objective 64k in VRAM, O1 hybrid MoE offloading, Paged and quantized KV cache (f16/q8_0/q4_0), Prefill expert streaming with double buffering, Router to upstream engines (llama.cpp, vLLM, Ollama) (+25 more)

### Community 185 - "Intel Arc Pro B60 (BMG G21, 24 GB)"
Cohesion: 0.11
Nodes (16): Banda dei pesi (subgroup fissato a 32), Correttezza, Intel Arc Pro B60 (BMG G21, 24 GB), Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan shader matvec_q8_0.comp (32-lane subgroup, subgroupAdd), Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11 (+8 more)

### Community 186 - "rustico-cuda/tests/multi_seq.rs"
Cohesion: 0.11
Nodes (15): open(), archs(), compile(), find_nvcc(), inline_includes(), main(), find_icpx(), gcc_install_dir() (+7 more)

### Community 187 - "DraftError"
Cohesion: 0.18
Nodes (6): ctx_of(), ModelRunner, BlockDrafter, Draft, DraftContext, DraftTarget

### Community 188 - "TokenType"
Cohesion: 0.04
Nodes (82): Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), SYCL/oneAPI backend (rustico-sycl, icpx + FFI), Stop the slower Intel path if < 70% of the other, ESIMD + DPAS (XMX) decode kernels, Fused hyper-connections (combine + RMSNorm), MoE block in 4 launches, rows packed per expert, Step graph on Level Zero (record_step_graph), Two-stage lm_head with on-device pick (+74 more)

### Community 189 - "ThreadPool"
Cohesion: 0.17
Nodes (8): Job, part(), parts_cover_the_range(), pin_to(), runs_every_thread_once_per_job(), Shared, ThreadPool, worker()

### Community 190 - "2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)"
Cohesion: 0.20
Nodes (8): 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C7: avvio a caldo della cache esperti da un profilo — nessun guadagno robusto (RTX 3060 Laptop 6 GB), Cosa è cambiato, Decisione, Misura, Measure, What changed

### Community 191 - "2026-12-10-mmq.it.md"
Cohesion: 0.14
Nodes (11): Dequant + cuBLAS SGEMM matmul path, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, bench_quant_products micro-benchmark, Micro-benchmark (`bench_quant_products`, RTX 3060 Laptop), kernels/mmq.cu (q8_1 activations, mma.sync s8), mmq_grouped_* grouped expert kernels, mmq_matches_q8_1 test (+3 more)

### Community 192 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.18
Nodes (11): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte) (+3 more)

### Community 193 - "Buffer"
Cohesion: 0.17
Nodes (3): Buffer, VkDevice, Pipeline

### Community 194 - "rsycl.h"
Cohesion: 0.13
Nodes (15): rsycl_gdp(), silu(), softplus(), rsycl_nc_add(), rsycl_nc_layer_norm(), rsycl_nc_relu_sqr(), rsycl_nc_stream_init(), rsycl_nc_stream_read() (+7 more)

### Community 195 - "iq_buffer.rs"
Cohesion: 0.09
Nodes (18): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+10 more)

### Community 196 - "2026-12-10-scheduler.it.md"
Cohesion: 0.18
Nodes (9): 2026-12-10 — Scheduler e server: decode con più sequenze, 2026-12-10 — Scheduler e server: decode con più sequenze, rustico serve OpenAI endpoints (completions, SSE streaming, stop, cancel), Multi-sequence decode (--parallel, interleaved steps), prefill_gpu_min_tokens calibration fix (time_decode warm-up, threshold >= 2), `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl), `rustico run` (128 token) (+1 more)

### Community 197 - "Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.18
Nodes (19): D-049: batching changed text on SYCL (rows sent to GEMM), fixed, Decode roofline: 2.286 GB weights/token, 213 GB/s (47% of peak), ~200 tok/s ceiling, DFlash2 drafter acceptance (2.6-5.4 tokens/step), Decode roofline and verify cost on the B60 (F0 of the B-Line plan), GEMM_MIN_TOKENS = 16 (tiled f32 GEMM threshold), Roofline del decode e costo della verifica sulla B60 (F0 B-Line), multi_seq bit-for-bit identity, docs/piano-b-line.md (B-Line plan, item F0) (+11 more)

### Community 198 - "Q40Part"
Cohesion: 0.17
Nodes (11): q4_0_dotp(), 2026-12-19 — AutoRound W4A16 checkpoint as a GGUF (X1): Q4_0 experts, +1.6% perplexity, Decisions (DQ-X1, DQ-X2), 2026-12-19 — Checkpoint AutoRound W4A16 come GGUF (X1): esperti Q4_0, perplexity +1,6%, Che cosa c'è, Decisioni (DQ-X1, DQ-X2), Qualità (`tests/model_compare.rs`: wikitext-2, 8 chunk da 512, 2040 token valutati, matvec intera, stessa tokenizzazione), Velocità (decode, `bench --pp 0 --tg 256`, alternato, 3 prove) (+3 more)

### Community 199 - "docs/bench/2026-12-10-cpu-experts.md"
Cohesion: 0.21
Nodes (20): Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure), Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-17 — SYCL ahead-of-time compilation for the B60, SYCL ahead-of-time compilation for the B60, 2026-12-17 — Compilazione SYCL in anticipo (AOT) per la B60, Compilazione SYCL AOT per la B60, librsycl.so, RUSTICO_SYCL_TARGETS env var (+12 more)

### Community 200 - "Q8Part"
Cohesion: 0.16
Nodes (12): mmvq_shape(), vec_dot_q8_0(), Cosa è cambiato, What changed, 2026-12-19 — Fused hyper-connection step (X3, first item): bit-identical, +0.5%, Correctness, 2026-12-19 — Passo HC fuso (X3, prima voce): identico al bit, +0,5%, Correttezza (+4 more)

### Community 201 - "tests/nemochonk.rs"
Cohesion: 0.09
Nodes (20): is_nemochonk(), load(), LoadOptions, MAX_CHUNK, refuse(), RESERVE, Runner, SyclError (+12 more)

### Community 202 - "instant"
Cohesion: 0.14
Nodes (10): argmax(), BATCH, CTX, score(), two_models_on_wikitext(), f16_bits(), f16_to_f32(), main() (+2 more)

### Community 203 - "2026-12-09-memory-plan.it.md"
Cohesion: 0.13
Nodes (12): golden_gpu test, 2026-12-09 — `rustico-cuda`: memory pool e trasferimenti, cuMemAllocAsync stream-ordered allocation, OutOfBudget error, rustico VRAM memory pool, 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`), Memory planner (inspect --vram-budget), Osservazioni (+4 more)

### Community 204 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.22
Nodes (8): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, test gpu_matches_cpu, GPU vision encoder (cuBLAS f32 SGEMM + vision.cu, mmproj BF16), Tempi, Tempi

### Community 205 - "SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)"
Cohesion: 0.20
Nodes (22): SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s), IQ grids in local memory (tried, dropped), Matvec esperti SYCL a prodotti interi per i tipi IQ, test matvec_ids_matches_the_reference_for_every_type, rsycl_mmvq_ids (IDS form of mmvq, called by rsycl_matvec_ids), vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m (ported from rustico-cuda mmvq.cu), 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s, A fix: the q8_1 quantization on the device (+14 more)

### Community 206 - "Qwen4 Jinja Chat Template (golden fixture)"
Cohesion: 0.08
Nodes (28): chat_template_fixture_is_the_model_template(), check_attributes(), check_encoding(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), tekken_matches_llama_cpp() (+20 more)

### Community 207 - "path"
Cohesion: 0.20
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 208 - "docs/budget-decode.md"
Cohesion: 0.22
Nodes (8): Re-evaluating D-013 with real UD-Q4_K_M header, Decode time model t = G + ctx + sync + W·(1−hit)/BW_cpu, Decode bound by RAM bandwidth (~15 GB/s effective), Decode Speed Levers (expert cache, sparse attention, CPU kernels, hugepages), O9 Target (>= 40 tok/s decode @ 64k), F0 Roofline and verify cost curve, Objective O9: 40 tok/s @ 64k with MTP, VRAM expert cache (LFU with decay)

### Community 209 - "CudaBackend Benchmark (truncated model full-GPU)"
Cohesion: 0.10
Nodes (22): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+14 more)

### Community 210 - "vision.cpp"
Cohesion: 0.34
Nodes (12): items(), rsycl_vit_add(), rsycl_vit_attention(), rsycl_vit_convert(), rsycl_vit_gelu(), rsycl_vit_layernorm(), rsycl_vit_linear(), rsycl_vit_linear_xmx() (+4 more)

### Community 211 - "nemochonk/config.rs"
Cohesion: 0.14
Nodes (13): Ffn, Dense, Moe, None, GATING_SIGMOID, HOUSEHOLDER, Mixer, Attention (+5 more)

### Community 212 - "VramPeak"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 213 - "Misure hardware macchina di riferimento"
Cohesion: 0.18
Nodes (12): Banda RAM in lettura (buffer 4 GiB, migliore di 5), D-002: cold experts computed on CPU (confirmed), Misure hardware macchina di riferimento, GPU (trasferimenti 2048 MiB, migliore di 12), Intel i7-11800H (AVX2 + AVX-512), Impatto sulle stime (APP.md §10), Configurazione DIMM asimmetrica (Intel Flex Memory), Misure hardware — macchina di riferimento (+4 more)

### Community 214 - "2026-12-10-long-context.it.md"
Cohesion: 0.18
Nodes (9): 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), scripts/needle.py needle-in-a-haystack, `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`, rustico serve, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560` (+1 more)

### Community 216 - "src/mqa.rs"
Cohesion: 0.43
Nodes (4): need(), rsycl_indexer_scores(), rsycl_mqa_attend(), SyclDevice

### Community 217 - "Plan"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 218 - "mxfp4_experts.rs"
Cohesion: 0.36
Nodes (6): activations(), costs_of_a_layer_split_between_device_and_host(), experts_match_the_cpu_kernels(), floats(), mxfp4(), upload()

### Community 219 - "environment"
Cohesion: 0.17
Nodes (17): NVIDIA_DRIVER_CAPABILITIES, NVIDIA_VISIBLE_DEVICES, ONEAPI_DEVICE_SELECTOR, RUSTICO_API_KEY, RUSTICO_CHAT_TEMPLATE, RUSTICO_CHAT_TEMPLATE_KWARGS, RUSTICO_CPU_SPIN_US, RUSTICO_MMPROJ (+9 more)

### Community 220 - "Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60"
Cohesion: 0.15
Nodes (11): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, ADR-005 Intel path threshold, Correttezza, Lettura, rustico SYCL backend (rustico-sycl), test sycl_is_deterministic (+3 more)

### Community 221 - "VisionConfig"
Cohesion: 0.33
Nodes (11): attention(), dot(), gelu(), InputPrep, interpolated_positions(), layer_norm(), linear(), par_chunks() (+3 more)

### Community 222 - "docs/adr/ADR-005-intel-stack.md"
Cohesion: 0.13
Nodes (16): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Contesto, Decisione proposta, Fasce hardware, Hardware tiers: iGPU, discrete Arc, data center (+8 more)

### Community 223 - "rustico-sycl/tests/multi_seq.rs"
Cohesion: 0.61
Nodes (7): argmax(), diffs(), forward_multi_matches_single(), lone(), M, max_diff(), together()

### Community 224 - "docs/bench/expert-access.md"
Cohesion: 0.15
Nodes (14): Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, Byte Hit Rate metric, Byte hit rate metric (CPU time proportional to bytes), tools/expert-sim, tools/expert-trace, tools/expert-trace and tools/expert-sim, LRU Policy, LFU-decay vs LRU vs static policies (+6 more)

### Community 225 - "docs/bench/hw.md"
Cohesion: 0.15
Nodes (15): cudarc 0.19, CUDA Memory Pool & Transfers Benchmark, rustico-cuda Memory Pool (stream-ordered cuMemAllocAsync), OutOfBudget error, Asymmetric DIMMs (Intel flex memory): some zones 29 GB/s, Asymmetric DIMM (Intel Flex Memory) single-channel RAM, PCIe 6.3 GB/s Bottleneck (~25% of Gen4 x16), RAM ~19-20 GB/s, saturates at 1-2 threads (single channel) (+7 more)

### Community 226 - "2026-12-10-decode-sync.it.md"
Cohesion: 0.14
Nodes (12): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), hostio::Readback, Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`) (+4 more)

### Community 227 - "src/mxfp4.rs"
Cohesion: 0.43
Nodes (3): mxfp4_scratch_bytes(), rsycl_mxfp4_experts(), SyclDevice

### Community 228 - "golden_full.rs"
Cohesion: 0.19
Nodes (6): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats

### Community 229 - "golden_sycl.rs"
Cohesion: 0.28
Nodes (13): argmax(), check(), integer_matvec_keeps_the_perplexity(), LAYERS, layers(), model(), run(), SERIAL (+5 more)

### Community 230 - "src/dflash.rs"
Cohesion: 0.23
Nodes (8): ARCH, DFlashConfig, DFlashLayerViews, DFlashViews, load(), LoadError, Config, View

### Community 231 - "Parser"
Cohesion: 0.33
Nodes (9): partial_suffix(), byte_by_byte_pushes_give_one_call_and_no_content(), Event, Call, Content, merge(), mistral_calls_across_chunks(), Parser (+1 more)

### Community 232 - "ModelConfig"
Cohesion: 0.15
Nodes (17): ConfigError, Invalid, Missing, Tensor, UnsupportedArch, EngramConfig, HyperConnConfig, IndexerConfig (+9 more)

### Community 233 - "Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 234 - "Expert placement: routed experts in RAM, hot in VRAM cache"
Cohesion: 0.33
Nodes (6): 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s, Correttezza, Cosa è cambiato, Dove va il tempo ora (20.2 ms per token), Risultato, Speculative decoding: stesso output, bit per bit

### Community 235 - "Golden logits CPU reference vs llama.cpp"
Cohesion: 0.33
Nodes (6): Golden logits CPU reference vs llama.cpp, Perplexity wikitext-2 vs llama.cpp, Quant quality vs UD-Q8_K_XL, CPU reference graph run, 04-chat golden prompt, Golden logits harness

### Community 236 - "2026-12-19 — Greedy verification without downloading the logits (X2): +28% with n-gram speculation"
Cohesion: 0.14
Nodes (12): 2026-12-19 — Greedy verification without downloading the logits (X2): +28% with n-gram speculation, Change, Dense matvec at several rows: no gain worth keeping, 2026-12-19 — Verifica greedy senza scaricare i logit (X2): +28% con speculazione n-gram, Bozze MTP (`mtp_draft`, `min_p = 0`), Decode greedy semplice (un token per passo), Matvec densa a più righe: nessun guadagno da tenere, Modifica (+4 more)

### Community 237 - "jobs"
Cohesion: 0.18
Nodes (11): runs-on, container, runs-on, DEB_LIBC_MIN, jobs, cpu, cuda, sycl (+3 more)

### Community 238 - "PreprocessedImage"
Cohesion: 0.40
Nodes (4): LLAMACPP_BUILD, LLAMACPP_SRC, RUSTICO_NEMOCHONK_REF, real.sh script

### Community 239 - "docs/bench/2026-12-10-cpu-experts.md"
Cohesion: 0.18
Nodes (12): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, AVX2 kernels bit-identical to scalar, AVX-512 VNNI + VBMI lever, rustico bench-experts command, calibrate_threads, CPU expert kernels are compute-bound (~50% RAM bandwidth), Hugepages and software prefetch: no measurable effect (+4 more)

### Community 240 - "ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`"
Cohesion: 0.20
Nodes (8): ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`, Consequences, Context, Decisions, ADR-007 — Tool calling: la sintassi nativa del modello diventa `tool_calls` OpenAI, Conseguenze, Contesto, Decisioni

### Community 241 - "2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s"
Cohesion: 0.21
Nodes (8): 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s, Checks, Device time per call, 2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s, Modello, Tempo del dispositivo per chiamata, Verifiche, Model

### Community 243 - "2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization), Estimate for a B60 quantization (not built), 2026-12-18 — Quali tipi di quantizzazione sono veloci sulla B60 (per una quantizzazione dedicata), I due modelli che abbiamo, decode per kernel (64 token, timestamp del dispositivo), Le altre varianti del repository ISTA-DASLab GSQ-RCO (tipi letti dai suoi file `tensor-allocation`; nulla scaricato), Matvec per tipo (micro-benchmark `matvec_bandwidth`, denso, Level Zero), Stima per una quantizzazione per la B60 (non costruita), Matvec per type (micro-benchmark `matvec_bandwidth`, dense, Level Zero) (+2 more)

### Community 244 - "lm_head.cpp"
Cohesion: 0.08
Nodes (29): bf16, launch_repack_w4(), launch_rescore_argmax(), launch_rescore_cands(), launch_w4_tilemax(), LmHeadW4DraftArgmaxK, LmHeadW4DraftArgmaxReduceK, LmHeadW4DraftCandsK (+21 more)

### Community 245 - "2026-12-11-tune-coding-quick.it.md"
Cohesion: 0.40
Nodes (3): 2026-12-11 — `rustico tune --profile coding --quick`, 2026-12-11 — `rustico tune --profile coding --quick`, rustico tune --profile coding --quick

### Community 246 - "2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.29
Nodes (7): 1. Decode roofline (OpenCL, depth 0, 64 tokens), 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan), 2. Cost of verifying k tokens, 3. Client-side speed, Checks, Profile of an 8-token pass (OpenCL, 4 passes), Tools added

### Community 247 - "2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity"
Cohesion: 0.14
Nodes (12): 2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity, Command, Cost on the CPU reference (not the target of F2), 2026-12-17 — F2: drafter DFlash 2 sul riferimento CPU, accettazione e identità del greedy, Comando, Cosa gira, Costo sul riferimento CPU (non è l'obiettivo di F2), Risultati (+4 more)

### Community 248 - "golden_dequant.rs"
Cohesion: 0.24
Nodes (7): check(), Fixture, load(), golden!, q4_K(), q5_K(), q6_K()

### Community 249 - "2. Dettaglio micro-benchmark e profiling per fase"
Cohesion: 0.20
Nodes (9): 1. Progressione cumulativa (`scripts/stream_bench.py --runs 2`, `--ctx 8192`, greedy), 2. Dettaglio micro-benchmark e profiling per fase, 3. Rivalutazione SYCL Command Graphs su Level Zero (S2.5 / D-045), 4. Identità bit-per-bit verificata, Benchmark SYCL Fase 2 (S2.3 + S2.4 + S2.1 + S2.2) — Intel Arc Pro B60, S2.1 — DeltaNet fuso + `BF16 → DpasI8` + `moe_route_pack` 64T/token, S2.2 — QSA fuso (`kvi` + `rsycl_qsa_prep` + dense skip-indexer `len ≤ top_k`), S2.3 — HC fuso 3 lanci + `moe_route_pack` parallelo (+1 more)

### Community 250 - "2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)"
Cohesion: 0.29
Nodes (7): 1. Roofline del decode (OpenCL, profondità 0, 64 token), 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line), 2. Costo della verifica di k token, 3. Velocità vista dal client, Profilo di un passo da 8 token (OpenCL, 4 passi), Strumenti aggiunti, Verifiche

### Community 251 - "CudaBackend Benchmark (truncated model full-GPU)"
Cohesion: 0.21
Nodes (7): ConfigError, Invalid, Parse, LocalCfg, RouterConfig, serve_standalone(), Settings

### Community 252 - "ggml_round.rs"
Cohesion: 0.35
Nodes (9): bf16(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid(), q8_blocks_of_tiny_values_are_zero() (+1 more)

### Community 253 - "prefill.rs"
Cohesion: 0.44
Nodes (11): dn_delta_prefill_matches_reference(), dpas_i8_prefill_matches_decode_across_shapes(), f32_bytes(), f32_to_f16_bits(), gen_f32(), gpu(), hc_prefill_matches_decode(), make_q4_0_g128_blocks() (+3 more)

### Community 254 - "2026-12-18 — F3, first round: where the decode time goes, and four ideas that do not pay"
Cohesion: 0.20
Nodes (8): 2026-12-18 — F3, first round: where the decode time goes, and four ideas that do not pay, Conclusion, Decode profile (k = 1, 64 tokens, device timestamps), Ideas measured, 2026-12-18 — F3, primo giro: dove va il tempo del decode, e quattro idee che non rendono, Conclusione, Idee misurate, Profilo del decode (k = 1, 64 token, timestamp del dispositivo)

### Community 255 - "llamacpp"
Cohesion: 0.20
Nodes (9): command, image, profiles, restart, volumes, services, llamacpp, volumes (+1 more)

### Community 256 - "rustico-intel"
Cohesion: 0.20
Nodes (10): command, devices, group_add, image, ipc, ports, profiles, restart (+2 more)

### Community 257 - "reference/dflash.rs"
Cohesion: 0.16
Nodes (8): BATCH, file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 258 - "services"
Cohesion: 0.22
Nodes (8): volumes, name, volumes, services, llamacpp, rustico, volumes, rustico-models

### Community 260 - "qsa_select"
Cohesion: 0.07
Nodes (39): block_scan(), kvc_copy(), kvc_plan(), qsa_attend_combine(), qsa_scores(), qsa_select(), qsa_tile_blocks(), sel_key() (+31 more)

### Community 261 - "Measured rustico CUDA state (decode, prefill, verify cost)"
Cohesion: 0.67
Nodes (3): Qwen4-35B-A3B IQ3_XXS model (with Engram n-gram shard), RTX 3060 Laptop 6 GB / RTX 3060 12 GB (seldon), Measured rustico CUDA state (decode, prefill, verify cost)

### Community 262 - "q8_pair"
Cohesion: 0.41
Nodes (11): apply_signs(), dot_scaled(), iq2_s_512(), iq2_xs_512(), iq2_xxs_512(), iq3_s_512(), iq3_xxs_512(), ksigns4() (+3 more)

### Community 263 - "2026-12-16-decode-workspace.it.md"
Cohesion: 0.17
Nodes (11): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Decision D-041: no pre-allocated decode workspaces, Decode scratch pool cost (~1100 allocs/token, 126 ns each, 0.4%), test pool_cost (+3 more)

### Community 265 - "steps"
Cohesion: 0.36
Nodes (9): steps, steps, GH_TOKEN, steps, env, name, run, uses (+1 more)

### Community 289 - "Workspace"
Cohesion: 0.13
Nodes (7): ModelRunner<'a, 'm, B>, Layer, Mixer, Recurrent, Sparse, Model, Mtp

### Community 291 - "EngramParams"
Cohesion: 0.09
Nodes (19): EngramParams, hash_rows(), merge_top_k(), merged_parts_give_the_row_top_k(), WEIGHT_SUM_MIN, conv_step(), dilated_conv_reads_every_ngram_size_steps(), EngramState (+11 more)

### Community 292 - "ref"
Cohesion: 0.25
Nodes (8): ref, on, push, workflow_dispatch, tags, default, description, inputs

### Community 293 - "render_ref.cpp"
Cohesion: 0.33
Nodes (5): Attenzione sparsa sulla scheda (`cpp/mqa.cpp`), Esperti MXFP4 sulla scheda (`cpp/mxfp4.cpp`, dp4a), Livello GDP sulla scheda (`cpp/gdp.cpp`), NemoChonk su Arc Pro B60: scambi scheda–CPU ed esperti MXFP4 (2026-12-22), Scambio a metà livello

### Community 294 - "args"
Cohesion: 0.24
Nodes (10): CUDA_ARCHS, CUDA_VERSION, ONEAPI_TAG, SYCL_AOT, SYCL_TARGETS, args, context, dockerfile (+2 more)

### Community 295 - "x-rustico-common"
Cohesion: 0.22
Nodes (9): ulimits, ulimits, memlock, x-rustico-common, ipc, ports, restart, ulimits (+1 more)

### Community 296 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.04
Nodes (83): Unreleased changes (Vulkan, reasoning, vision, profiles, tune), D-022 DeltaNet recurrence deferred chunked form, Gated DeltaNet chunked WY form (dn_delta_chunked), Backend trait audit (no CUDA types; hidden warp=32/mma assumptions), ROCm/HIP deferred, Vulkan as second backend, Vulkan spike: Q8_0 matvec in WGSL on Intel UHD, D-013 GSQ-RCO-IQ3_XXS chosen for speed (+75 more)

### Community 298 - "Qwen4-35B-A3B model (qwen4exp)"
Cohesion: 0.11
Nodes (13): split_qwen35(), split_tekken_num3(), split_covers_input(), Flags, .DEFINED, .LETTER, .MARK, .NUMBER (+5 more)

### Community 299 - "with"
Cohesion: 0.29
Nodes (7): with, fetch-depth, merge-multiple, name, path, pattern, ref

### Community 300 - "rustico-moe/src/lib.rs"
Cohesion: 0.24
Nodes (10): budgets_parse_auto_as_no_limit(), parse_budget(), parse_size(), PlanError, BudgetTooSmall, ExpertCacheTooLarge, RamBudgetTooSmall, sizes_parse() (+2 more)

### Community 301 - "x-rustico-env"
Cohesion: 0.22
Nodes (9): x-rustico-env, RUSTICO_API_KEY, RUSTICO_CHAT_TEMPLATE, RUSTICO_CHAT_TEMPLATE_KWARGS, RUSTICO_CPU_SPIN_US, RUSTICO_MMPROJ, RUSTICO_REASONING, RUSTICO_REASONING_EFFORT (+1 more)

### Community 302 - "package-release.sh"
Cohesion: 0.43
Nodes (4): build(), need(), package-release.sh script, stage_tree()

### Community 303 - "NemoChonk sulla Arc Pro B60: primo forward completo (2026-12-22)"
Cohesion: 0.50
Nodes (3): Correttezza contro llama.cpp (71cc0a444), 13 token, NemoChonk sulla Arc Pro B60: primo forward completo (2026-12-22), Velocità (decode greedy di 32 token dopo il prompt di 13)

### Community 304 - "Xenithium on the Arc Pro B60: reference for plan X0 (2026-12-19)"
Cohesion: 0.25
Nodes (7): Decode, one stream (benchmark mix = weighted mean of the categories), Not measured, Same client, same card, same prompts (closes X0), Setup, Time per module (`XEN_DEC_PROFILE`, GPU stamps, ms per step; not for speed numbers), What it says for rustico (B60, same card), Xenithium on the Arc Pro B60: reference for plan X0 (2026-12-19)

### Community 305 - "Xenithium sulla Arc Pro B60: riferimento per la voce X0 del piano (2026-12-19)"
Cohesion: 0.25
Nodes (7): Che cosa dice per rustico (B60, stessa scheda), Decode, un flusso (mix di benchmark = media pesata delle categorie), Impostazione, Non misurato, Stesso client, stessa scheda, stessi prompt (chiude X0), Tempo per modulo (`XEN_DEC_PROFILE`, marche GPU, ms a passo; non per numeri di velocità), Xenithium sulla Arc Pro B60: riferimento per la voce X0 del piano (2026-12-19)

### Community 306 - "StDir"
Cohesion: 0.27
Nodes (3): decode(), StDir, StTensor

### Community 308 - "release.yml"
Cohesion: 0.33
Nodes (5): env, CUDA_ARCHS, name, permissions, contents

### Community 309 - "CudaError"
Cohesion: 0.15
Nodes (13): CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, launch_err(), bench_pool_alloc() (+5 more)

### Community 310 - "SpecCosts"
Cohesion: 0.25
Nodes (5): DraftSource, Block, Mtp, Ngram, SpecCosts

### Community 311 - "VisionConfig"
Cohesion: 0.21
Nodes (8): main(), VisionConfig, Block, VisionEncoder, PreprocessedImage, Preprocessor, pixel(), synthetic()

### Community 312 - "normalize_tool_arguments"
Cohesion: 0.25
Nodes (7): delta_call(), leaves_non_object_and_unparseable_arguments(), messages_without_tool_calls_are_untouched(), normalize_tool_arguments(), normalizes_string_arguments_to_objects(), tool_calls(), tool_calls_json_shape()

### Community 313 - "Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video)"
Cohesion: 0.22
Nodes (8): Ordine e uscita, Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video), Stato di partenza verificato, Stato finale (2026-12-19), V1 — Encoder SYCL (priorità 1), V2 — Piano di memoria, V3 — Cache delle immagini, V4 — URL e video

### Community 314 - "golden.rs"
Cohesion: 0.22
Nodes (8): 1. Obiettivo e vincoli, 2. Cosa c'è nel GGUF, 3. Memoria, 4. Grafo (da `nemochonk.cpp`), 5. Tokenizer, 6. Fasi, 7. Rischi, Piano — porting di NemoChonk Nano 95B A7B (`nemochonk`) sulla Arc Pro B60

### Community 315 - "golden_vk.rs"
Cohesion: 0.44
Nodes (8): argmax(), check(), LAYERS, model(), run(), sparse_selection_on_vulkan_matches_cpu(), truncated(), truncated_model_on_vulkan_matches_cpu()

### Community 316 - "rustico-cuda/src/hwbench.rs"
Cohesion: 0.39
Nodes (6): hw(), best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport

### Community 317 - "release"
Cohesion: 0.50
Nodes (4): release, if, needs, runs-on

### Community 318 - "src/gdp.rs"
Cohesion: 0.43
Nodes (5): Buffers, Dims, GdpBuffers, rsycl_gdp(), SyclDevice

### Community 319 - "ConfigError"
Cohesion: 0.39
Nodes (6): ConfigError, Deepstack, Key, NotMmproj, Projector, reads_the_qwen4_mmproj()

### Community 320 - "Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60"
Cohesion: 0.25
Nodes (7): 1. Micro-benchmark kernel ESIMD XMX/DPAS su B60, 2. `rustico bench` (`AutoRound-Q4_0`, `--sycl 0`, `--pp 512 --tg 128 --verify 1,2,3,4,8`), 3. `scripts/stream_bench.py --runs 2` (client end-to-end, `--ctx 8192`, greedy), 4. Identità bit-per-bit verificata, Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60, `dpas_i8` (`12288 × 2048`, `Q5_K` → `RepackI8` VNNI, `tests/dpas.rs`), `moe_dpas` (`256 esperti, top-8, H=2048, I=512, SI=512`, `W4G128` + shared `RepackI8`, `tests/moe_dpas.rs`)

### Community 321 - "SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms"
Cohesion: 0.57
Nodes (8): SYCL Q6_K integer-dot matvec: output 2.40 -> 1.14 ms, IGC __builtin_IB_dp4a_ss (dot_acc is not lowered to dp4a), Matvec Q6_K SYCL a prodotti interi, matvec_bandwidth micro-benchmark test (RUSTICO_MV_BENCH), mmvq integer-dot matvec (q8_1 activations + dp4a), quantize_q8_1 (activation quantization to q8_1 blocks), RUSTICO_SYCL_NO_MMVQ / SyclDevice::set_integer_matvec(false) float fallback, vec_dot_q6_k (port of ggml vec_dot_q6_K_q8_1)

### Community 323 - "ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`"
Cohesion: 0.33
Nodes (7): hc_combine(), ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`, Alternative scartate, Conseguenze, Contesto, Decisione, Note di implementazione (2026-12-09)

### Community 324 - "gemm.cpp"
Cohesion: 0.62
Nodes (5): gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort()

### Community 325 - "ADR-004 — Secondo backend: Vulkan prima, ROCm dopo"
Cohesion: 0.29
Nodes (6): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike

### Community 326 - "basic.cu"
Cohesion: 0.33
Nodes (5): moe_combine(), 1. Wall time (`rustico bench --verify 1,2,3,4 --verify-reps 16`, `Logits::All` + full D2H), 2. Breakdown GPU puro (`RUSTICO_PROFILE_TG=1 RUSTICO_SYCL_PROFILE=1`, `device ms / 8` per pass), 3. Baseline server live (`develop` @ `737fecb`, `--sycl 0 --ctx 8192`), Baseline SYCL Speculazione v3 (`V0`) — Profilo `verify k=1..4` su Intel Arc Pro B60 (2026-12-20)

### Community 329 - "2026-12-19-vision-sycl.md"
Cohesion: 0.33
Nodes (4): f16 on the matrix engine (`RUSTICO_VIT_XMX=1`): not faster, off by default, f16 sul matrix engine (`RUSTICO_VIT_XMX=1`): non più veloce, spento di default, Torre di vision sulla Arc Pro B60 (SYCL, piano V1), 2026-12-19, Vision tower on the Arc Pro B60 (SYCL, plan V1), 2026-12-19

### Community 330 - "LocalKind"
Cohesion: 0.33
Nodes (6): LocalKind, Chat, Completion, Embeddings, None, Rerank

### Community 331 - "Cfg"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 332 - "Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)"
Cohesion: 0.40
Nodes (4): 1. Decode e curva di verifica (`Qwen4-35B-A3B-B60-Q4_K`), 2. Server live (`scripts/stream_bench.py --runs 2`, `Qwen4-35B-A3B-AutoRound-Q4_0`, `--sycl 2`), 3. Diagnosi quantitativa (perché serve Fase 1), Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)

### Community 333 - "THIRD_PARTY.md - Codice e dati di terze parti"
Cohesion: 0.16
Nodes (20): DFlash 2 block drafter (8-token block per pass), D-051 DFlash2 on CPU: 2.84 tokens per step, greedy identical, DQ-1 / D-046 drafter converter to GGUF, F2 DFlash2 drafter (convert, feature tap, chain then tree), THIRD_PARTY.md - Codice e dati di terze parti, B-Line / Xenithium (Apache-2.0), rustico convert-dflash (safetensors → GGUF dflash2), CUDA mmvq.cu port of ggml mul_mat_vec_q (+12 more)

### Community 334 - "CHANGELOG"
Cohesion: 0.05
Nodes (42): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog (+34 more)

### Community 335 - "2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K)"
Cohesion: 0.33
Nodes (6): 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione, Cosa è stato fatto, con la misura che lo ha giustificato, Dove va il tempo ora (decode SYCL, 25 ms/token), Non misurato / ancora aperto, Provato e scartato, Risultato

### Community 336 - "ngram_build.rs"
Cohesion: 0.53
Nodes (4): Args, files_of(), run(), tokenizer_tag()

### Community 337 - "2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s, Modello, Tempo del dispositivo per chiamata, Una correzione: la quantizzazione q8_1 sul dispositivo, Verifiche

### Community 340 - "ngram_build.rs"
Cohesion: 0.33
Nodes (5): 2. Micro-benchmark kernel prefill (`tests/prefill.rs` su B60), 3. Progressione end-to-end `rustico bench` (`AutoRound-Q4_0`, `--sycl 0`, `--ctx 4096`), 4. Breakdown per-kernel `pp 512` (`--batch 512`, `RUSTICO_SYCL_PROFILE=1`), 5. Validazione finale end-to-end (`stream_bench.py --runs 2`, `--ctx 8192`, greedy, S3.2), Benchmark SYCL Fase 3 (S3.1 — Prefill XMX/DPAS) — Intel Arc Pro B60

### Community 341 - "2026-12-11-vulkan-model-b60.it.md"
Cohesion: 0.20
Nodes (9): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), golden_vk test (4-layer truncated model vs CpuBackend), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11, RUSTICO_VK_PROFILE / RUSTICO_VK_STATS profiling, Vulkan tiled GEMM gemm_<type> (64x64, fused dequant) (+1 more)

### Community 342 - "2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s"
Cohesion: 0.18
Nodes (10): 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s, Accuracy, Checks, Device time per call, 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s, Modello, Precisione, Tempo del dispositivo per chiamata (+2 more)

### Community 343 - "ADR-004 — Secondo backend: Vulkan prima, ROCm dopo"
Cohesion: 0.33
Nodes (6): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, Spike

### Community 344 - "Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11"
Cohesion: 0.33
Nodes (5): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11

### Community 345 - "scripts/build.sh"
Cohesion: 0.70
Nodes (4): fail(), ok(), build.sh script, warn()

### Community 347 - "golden_sampler.rs"
Cohesion: 1.00
Nodes (3): logits(), p1(), sampler_matches_llama_cpp()

### Community 348 - "State"
Cohesion: 0.50
Nodes (4): State, Args, Name, Scan

### Community 349 - "golden_sampler.rs"
Cohesion: 0.50
Nodes (3): LLAMACPP_BUILD, LLAMACPP_SRC, build.sh script

### Community 350 - "LayerState"
Cohesion: 0.50
Nodes (3): Kernel degli esperti, NemoChonk: kernel CPU degli esperti MXFP4 e piano di memoria (2026-12-22), Piano di memoria

## Knowledge Gaps
- **645 isolated node(s):** `Hw`, `Bench`, `BenchExperts`, `Tokenize`, `Run` (+640 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 2276 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **38 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `M13 Backend SYCL per Intel Xe2` connect `TokenType` to `MILESTONES.md - Piano di sviluppo`, `SYCL decode profile on B60 (2026-12-17)`, `THIRD_PARTY.md - Codice e dati di terze parti`, `PROGRESS.md - stato di avanzamento rustico`, `docs/budget-decode.md`, `PROGRESS.md — Stato di avanzamento di rustico`, `D-043 Prefill SYCL con GEMM f32 a tile, non XMX joint_matrix`, `2026-12-17-f1-verify.md`, `docs/adr/ADR-005-intel-stack.md`?**
  _High betweenness centrality (0.130) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `DeviceBuf` (e.g. with `read_f32()` and `upload_f32()`) actually correct?**
  _`DeviceBuf` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Hw`, `Bench`, `BenchExperts` to the rest of the system?**
  _645 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.05512820512820513 - nodes in this community are weakly interconnected._
- **Why does `GgmlType` connect `GgmlType` to `CudaBackend`, `GgufWriter`, `M12 Backend Vulkan e stack Intel`, `rustico-sycl/src/nemochonk.rs`, `reference/mod.rs`, `hashmap`, `rustico-cuda/src/backend.rs`, `WeightError`, `GgufModel`, `quantize.rs`, `rustico-quant/src/lib.rs`, `plan.rs`, `kernels/experts.rs`, `Cmd`, `rustico-cuda/src/backend.rs`, `rustico-vulkan/src/backend.rs`, `dequantize`, `inspect.rs`, `rustico-gguf/src/lib.rs`, `quant.rs`, `VisionConfig`, `encode.rs`, `scalar.rs`, `bench_experts.rs`, `GgufFile`, `Matrix`, `ngram.rs`, `golden_dequant.rs`, `ggml_round.rs`?**
  _High betweenness centrality (0.089) - this node is a cross-community bridge._
- **Should `SyclBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.05595447771304701 - nodes in this community are weakly interconnected._
- **Why does `MILESTONES.md - Piano di sviluppo` connect `MILESTONES.md - Piano di sviluppo` to `docs/GUIDA.md`, `docs/bench/2026-12-10-kv-64k.md`, `M16 Dashboard v2: log, playground interattivo, ispezione richieste`, `PROGRESS.md - stato di avanzamento rustico`, `Harness golden (top-1 / KL vs llama.cpp, D-017)`, `ADR-001-stack.it.md`, `TokenType`?**
  _High betweenness centrality (0.055) - this node is a cross-community bridge._