# Graph Report - rustico  (2026-12-22)

## Corpus Check
- 526 files · ~928,070 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 134 file(s) not represented in the graph (top: .comp 69, .bin 43, .glsl 8)

## Summary
- 8488 nodes · 20273 edges · 357 communities (315 shown, 42 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 1262 edges (avg confidence: 0.83)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `1e3db389`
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
- Checkpoint
- Device
- rsycl_rec
- Fake
- rustico-cuda/src/backend.rs
- Buf
- grammar.rs
- GGUF Values
- TensorInfo
- scheduler.rs
- scheduler.rs
- rustico-server/src/lib.rs
- VkDevice
- PROGRESS.md - stato di avanzamento rustico
- GgmlType
- WeightError
- Backend
- router.rs
- tune.rs
- GgufModel
- rustico-sycl/src/lib.rs
- 2026-12-17-f1-verify.md
- MemPool
- Rng
- rustico-vulkan/src/nemochonk.rs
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
- quant.rs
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
- is_stub
- Scheduler<F>
- ModelControl
- kernels/experts.rs
- Cmd
- GraphError
- Guida pratica a rustico
- Guida pratica a rustico
- SYCL split-K matvec on B60 (2026-12-17)
- RawCtx
- 2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)
- router_tests.rs
- moe_dpas.cpp
- GUIDA.it.md
- rustico
- src/experts.rs
- mmq.cu
- convert_dflash.rs
- golden_sycl.rs
- Backend trait (no CUDA types outside rustico-cuda)
- 2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance
- logs.rs
- DeltaNetDims
- NemoChonk<'m>
- MILESTONES.md - Piano di sviluppo
- 2026-12-10-kv-64k.it.md
- rustico-sycl/src/vision.rs
- toolcalls.rs
- Voci in ordine di priorità
- expert-sim/src/main.rs
- json
- ChatTemplateError
- inspect.rs
- Q6Part
- rustico-gguf/src/lib.rs
- rustico-nemochonk/src/lib.rs
- dequant.h
- dflash_tests.rs
- arc
- golden_nemochonk.rs
- threads.rs
- paged.rs
- monitor.rs
- SyclDevice
- rustico-cli/src/vision.rs
- bail
- Buf
- bench_experts.rs
- GgufFile
- Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model
- rustico-tokenizer/src/lib.rs
- GgufHeader
- is_stub
- profile.rs
- Sampler Ref Build
- rustico-sycl/src/nemochonk.rs
- ctx.h
- nemochonk.cu
- 2026-12-10-mmvq.it.md
- RouterConfig
- serve.rs
- rsycl.cpp
- Plan
- ngram.rs
- 2026-12-11-speculative-ngram.it.md
- Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni
- rsycl.cpp
- advice.rs
- CudaNemo
- Matrix<'a>
- 2026-12-10-cpu-avx512.it.md
- docs/budget-decode.md
- Distribuzione accessi agli esperti e hit rate cache VRAM
- run.rs
- M12 Backend Vulkan e stack Intel
- TokenType
- Checkpoint
- rustico-server/src/lib.rs
- 2026-12-10-kv-64k.it.md
- preprocess.rs
- 2026-12-09-cuda-backend.it.md
- Tokenizer
- docs/bench/2026-12-10-kv-64k.md
- CachePolicy
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- 3. Da dove viene la velocità di B-Line
- embed.rs
- GgufWriter
- tests/mqa.rs
- rustico-vulkan/src/nemochonk.rs
- docs/bench/2026-12-11-speculative-ngram.md
- Cmd
- 2026-12-16-sycl-vulkan-opt.it.md
- .pass
- instant
- disk.rs
- warp_sum
- BlockQ8K
- VkError
- reference/dflash.rs
- Type
- Tokenizer
- moe_dpas.rs
- quantize.rs
- nemochonk/config.rs
- stop.rs
- Media
- dpas.cpp
- rustico-server/src/vision.rs
- steps
- Baseline llama.cpp Qwen4-35B-A3B (2026-12-09)
- 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)
- rustico-cli/src/nemochonk.rs
- mtp_advance.rs
- instant
- steps
- ModelConfig
- golden_vk.rs
- NemoDevice
- src/hw.rs
- Tokenizer
- act_dump.cpp
- 2026-12-11-cpu-experts-q4km.it.md
- QuantType
- 2. Dettaglio micro-benchmark e profiling per fase
- 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)
- qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)
- golden_gpu.rs
- Drafter DFlash 2 (dflash.rs, passata f32 CPU)
- vision.cpp
- Intel Arc Pro B60 (BMG G21, 24 GB)
- FakeTarget
- encode.rs
- M13 Backend SYCL per Intel Xe2
- ThreadPool
- 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)
- 2026-12-10-mmq.it.md
- Speculative decoding con drafter n-gram (M7, prima parte)
- chat.rs
- rsycl.h
- iq_buffer.rs
- 2026-12-10-scheduler.it.md
- Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- Q40Part
- Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model
- Q8Part
- Parser
- First whole-model run with hybrid MoE
- GgufHeader
- 2026-12-16 — Decode workspace: what the pool costs per token
- SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)
- golden.rs
- mmvq q8_1 + dp4a matvec bench
- rustico-cuda/tests/nemochonk.rs
- Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60
- context
- docs/bench/hw.md
- VramPeak
- Misure hardware macchina di riferimento
- 2026-12-10-long-context.it.md
- 2026-12-18-c8-cuda-graphs.md
- src/gdp.rs
- 2026-12-16-sycl-model-b60.it.md
- Splitter
- environment
- ValueType
- VisionConfig
- docs/GUIDA.md
- rustico-sycl/tests/multi_seq.rs
- docs/bench/2026-12-10-cpu-experts.md
- GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)
- 2026-12-10-decode-sync.it.md
- sys
- path
- rustico-vulkan/tests/nemochonk.rs
- Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1)
- CudaBackend Benchmark (truncated model full-GPU)
- ModelConfig
- Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL
- CHANGELOG
- Golden logits CPU reference vs llama.cpp
- 2026-12-19 — Greedy verification without downloading the logits (X2): +28% with n-gram speculation
- jobs
- PreprocessedImage
- docs/bench/expert-access.md
- ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`
- .from_gguf
- 2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization)
- lm_head.cpp
- 2026-12-11-tune-coding-quick.it.md
- 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- 2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity
- 2026-12-11-vulkan-model-b60.it.md
- NemoChonk: revisione delle prestazioni — 2026-12-22
- 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)
- Router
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
- ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`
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
- Model
- mmvq
- 2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K)
- ref
- render_ref.cpp
- args
- x-rustico-common
- Cfg
- LocalKind
- Qwen4-35B-A3B model (qwen4exp)
- with
- budget-decode.it.md
- x-rustico-env
- package-release.sh
- NemoChonk sulla Arc Pro B60: primo forward completo (2026-12-22)
- Xenithium on the Arc Pro B60: reference for plan X0 (2026-12-19)
- Xenithium sulla Arc Pro B60: riferimento per la voce X0 del piano (2026-12-19)
- nemo.cpp
- Fake
- release.yml
- CudaError
- ADR-001-stack.it.md
- synthetic
- dequantize
- Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video)
- golden.rs
- 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download
- 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente
- release
- 2026-12-11-speculative-ngram.it.md
- ConfigError
- Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60
- Benchmark SYCL Fase 3 (S3.1 — Prefill XMX/DPAS) — Intel Arc Pro B60
- 2026-12-19-xmx-probe.md
- 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale
- NemoChonk su Vulkan — 2026-12-22
- 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s
- vulkan-spike/src/main.rs
- 2026-12-19-expert-cache-size-3060.md
- xmx-probe/README.md
- 2026-12-19-vision-sycl.md
- State
- 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s
- Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)
- THIRD_PARTY.md - Codice e dati di terze parti
- ADR-004 Second backend: Vulkan first, ROCm later
- 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s
- Hybrid MoE offloading (experts in RAM, hot experts in VRAM)
- NemoChonk su B60: prestazioni (F5), 2026-12-22
- .from_model
- .max_batch
- docs/budget-decode.md
- graph.rs
- 2026-12-10-deltanet-chunked.it.md
- 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s
- Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11
- 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192
- golden_sampler.rs
- LayerState
- ngram_build.rs
- 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione
- 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s
- NemoError
- NemoChonk su CUDA — 2026-12-22
- State<B>
- golden_sampler.rs

## God Nodes (most connected - your core abstractions)
1. `DeviceBuf` - 168 edges
2. `GgmlType` - 165 edges
3. `PROGRESS.md - stato di avanzamento rustico` - 154 edges
4. `WeightError` - 113 edges
5. `CudaBackend` - 112 edges
6. `chk()` - 111 edges
7. `RawCtx` - 108 edges
8. `DeviceBuf` - 107 edges
9. `SyclBackend` - 90 edges
10. `GgufModel` - 82 edges

## Surprising Connections (you probably didn't know these)
- `Changes` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-verify.md → crates/rustico-sycl/cpp/rsycl.cpp
- `Modifiche` --references--> `mmvq()`  [INFERRED]
  docs/bench/2026-12-17-f1-verify.it.md → crates/rustico-sycl/cpp/rsycl.cpp
- `F1 — Verifica multi-riga economica (sblocca lo speculative)` --references--> `mmvq()`  [INFERRED]
  docs/piano-b-line.md → crates/rustico-sycl/cpp/rsycl.cpp
- `Stato misurato (commit `1bf5107`, OpenCL `--sycl 0`)` --references--> `qsa_select()`  [INFERRED]
  docs/piano-prestazioni-b60.md → crates/rustico-cuda/kernels/blocks.cu
- `1. Progressione cumulativa (`scripts/stream_bench.py --runs 2`, `--ctx 8192`, greedy)` --references--> `rsycl_qsa_prep()`  [INFERRED]
  docs/bench/2026-12-20-sycl-fase2.md → crates/rustico-sycl/cpp/blocks.cpp

## Import Cycles
- 1-file cycle: `crates/rustico-nemochonk/src/lib.rs -> crates/rustico-nemochonk/src/lib.rs`
- 1-file cycle: `crates/rustico-cpu/src/kernels/mxfp4.rs -> crates/rustico-cpu/src/kernels/mxfp4.rs`
- 1-file cycle: `crates/rustico-cpu/src/kernels/experts.rs -> crates/rustico-cpu/src/kernels/experts.rs`
- 1-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/backend.rs`
- 1-file cycle: `crates/rustico-sycl/tests/gdp.rs -> crates/rustico-sycl/tests/gdp.rs`
- 1-file cycle: `crates/rustico-cli/src/gpu.rs -> crates/rustico-cli/src/gpu.rs`
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-backend/src/host.rs -> crates/rustico-backend/src/host.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-sycl/src/gdp.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/gdp.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/vision.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/mxfp4.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-gguf/src/lib.rs -> crates/rustico-gguf/src/split.rs -> crates/rustico-gguf/src/lib.rs`
- 2-file cycle: `crates/rustico-vision/src/encoder.rs -> crates/rustico-vision/src/lib.rs -> crates/rustico-vision/src/encoder.rs`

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

## Communities (357 total, 42 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.05
Nodes (26): attend_names(), AttentionState, AttentionWeights, CudaBackend, DeltaNetState, DeltaNetWeights, EngramState, EngramWeights (+18 more)

### Community 1 - "SyclBackend"
Cohesion: 0.06
Nodes (45): bytes_f32(), DeltaSnaps, DevMoe, Raw, W4Dpas, EngramSnaps, f32_bytes(), GEMM_MIN_TOKENS (+37 more)

### Community 2 - "mount"
Cohesion: 0.06
Nodes (99): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+91 more)

### Community 3 - "rustico-sycl/src/lib.rs"
Cohesion: 0.05
Nodes (59): Call, Ctx, CTX, device_backend(), device_memory(), devices(), FLUSH_EVENTS, FREES (+51 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.05
Nodes (71): rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_tokenizer::chat::ChatTemplate (minijinja), rustico_cpu::CpuBackend, CpuExperts AVX2 expert FFN kernels (Q8_K activations), rustico_cpu::reference (grafo f32 di riferimento), CudaBackend, rustico-cuda build.rs (nvcc fatbin, NVRTC fallback) (+63 more)

### Community 5 - "Scheduler<F>"
Cohesion: 0.07
Nodes (15): State, DraftSource, Block, Mtp, Ngram, Forward, Reuse, Extend (+7 more)

### Community 6 - "M12 Backend Vulkan e stack Intel"
Cohesion: 0.12
Nodes (34): Args, at(), base64(), base64_and_byte_table(), Block, blocks(), by_update(), byte_chars() (+26 more)

### Community 8 - "Device"
Cohesion: 0.04
Nodes (18): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), pinned_bytes(), PINNED_NOW (+10 more)

### Community 9 - "rsycl_rec"
Cohesion: 0.11
Nodes (35): rsycl_rec(), rsycl_indexer_scores(), rsycl_mqa_attend(), bf16, DnWyNormGateK, DnWyPreK, DnWyScanK, DpasI8PrefillK (+27 more)

### Community 10 - "Fake"
Cohesion: 0.13
Nodes (4): Fake, FakeError, FakeState, next_cyclic()

### Community 11 - "rustico-cuda/src/backend.rs"
Cohesion: 0.07
Nodes (24): ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, dn_chunk_cfg(), DN_CHUNK_MIN, EXPERT_MMVQ_MAX (+16 more)

### Community 12 - "Buf"
Cohesion: 0.22
Nodes (5): bytes_of(), NemoChonk<'m, D>, read_floats(), Route, State

### Community 13 - "grammar.rs"
Cohesion: 0.05
Nodes (40): Allowed, CACHE_MASKS, Constraint, DEAD, Frame, Grammar, GrammarError, Schema (+32 more)

### Community 14 - "GGUF Values"
Cohesion: 0.14
Nodes (45): a_grammar_keeps_the_generated_text_inside_it(), a_new_scheduler_takes_over_the_clients_of_the_old_one(), a_request_with_images_starts_fresh_and_leaves_no_state_behind(), block_drafting_needs_a_drafter(), block_drafts_keep_greedy_output_identical(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again(), decode_tokens_share_a_pass() (+37 more)

### Community 15 - "TensorInfo"
Cohesion: 0.17
Nodes (13): NemoChonkConfig, budgets_that_do_not_fit_are_refused(), config(), experts_fill_what_is_left_and_are_never_counted_twice(), GIB, Options, options(), Split (+5 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.07
Nodes (27): gemm_ids_of(), gemm_of(), GpuMoe, ids_variant(), PipeCache, Result, shader_of(), STAGE_BYTES (+19 more)

### Community 17 - "scheduler.rs"
Cohesion: 0.04
Nodes (51): Active, CacheMetrics, Client, collect(), EmbedJob, Event, Error, Logprobs (+43 more)

### Community 18 - "rustico-server/src/lib.rs"
Cohesion: 0.09
Nodes (29): ApiError, AppState, auth(), cache_json(), cache_stats(), chat_completions(), completions(), config() (+21 more)

### Community 19 - "VkDevice"
Cohesion: 0.08
Nodes (9): coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo, enumerate(), Inner, instance() (+1 more)

### Community 20 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.03
Nodes (135): GPU thermal throttling 1700 -> 900 MHz after ~45 s, Trait Backend (CpuBackend / CudaBackend), Gated DeltaNet chunked per prefill (D-022), M5 Paged KV cache con CUDA VMM (D-034), M0 Setup, ricognizione e baseline, M1 GGUF loader, quantizzazioni, tokenizer, M2 Riferimento CPU (lento ma corretto), M3 Backend CUDA di base (+127 more)

### Community 21 - "GgmlType"
Cohesion: 0.04
Nodes (41): available(), dot_fn(), TYPES, GgmlType, BF16, F16, F32, F64 (+33 more)

### Community 22 - "WeightError"
Cohesion: 0.05
Nodes (50): EngramParams, MtpDims, hash_rows(), batched_ops_equal_reference(), CpuBackend, fits(), shape(), view() (+42 more)

### Community 23 - "Backend"
Cohesion: 0.04
Nodes (9): Backend, HcDims, MoeDims, QsaDims, merge_top_k(), merged_parts_give_the_row_top_k(), WEIGHT_SUM_MIN, HcMixWeights<'a> (+1 more)

### Community 24 - "router.rs"
Cohesion: 0.10
Nodes (13): AliasCfg, Candidate, error(), Health, splitmix(), Target, Local, Remote (+5 more)

### Community 25 - "tune.rs"
Cohesion: 0.07
Nodes (46): ALL, Profile, Agent, Batch, Chat, Coding, a_candidate_must_beat_the_noise_to_be_adopted(), Args (+38 more)

### Community 26 - "GgufModel"
Cohesion: 0.06
Nodes (61): AttentionMark, DeviceReport, EngramMark, Heatmap, DeltaNetViews, EngramViews, HcMixViews, MoeViews (+53 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.09
Nodes (23): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+15 more)

### Community 28 - "2026-12-17-f1-verify.md"
Cohesion: 0.12
Nodes (19): Per-expert MoE prefill experiment (discarded), moe_sort counting sort of expert slots, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, 2026-12-17 — F1 chiusa: esperti letti una volta per esperto, soglia del GEMM a 192, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, Modifiche (+11 more)

### Community 29 - "MemPool"
Cohesion: 0.07
Nodes (13): LARGE_ROUND, MemPool, PoolStats, reuse_limit(), size_class(), size_classes(), SMALL_MAX, SMALL_ROUND (+5 more)

### Community 30 - "Rng"
Cohesion: 0.13
Nodes (25): activations(), costs_of_a_layer_split_between_device_and_host(), experts_match_the_cpu_kernels(), floats(), mxfp4(), upload(), main(), main() (+17 more)

### Community 31 - "rustico-vulkan/src/nemochonk.rs"
Cohesion: 0.24
Nodes (6): check(), groups_of(), NemoBuf, Result, VulkanNemo, words()

### Community 32 - "ADR-004-second-backend.it.md"
Cohesion: 0.05
Nodes (36): Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, End-of-session PROGRESS.md update (mandatory), Project documents: APP, MILESTONES, PROGRESS, ADR, bench, RUSTICO_NVRTC runtime kernel compilation fallback, Test and validation: golden vs llama.cpp, greedy speculative identical (+28 more)

### Community 33 - "rustico-cuda/src/lib.rs"
Cohesion: 0.11
Nodes (14): ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, kerr(), u32a(), VIT_MAX_TOKENS, VitDType, BF16 (+6 more)

### Community 34 - "rustico-quant/src/lib.rs"
Cohesion: 0.16
Nodes (26): block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s(), block_iq3_xxs(), block_iq4_nl() (+18 more)

### Community 35 - "backend_ops.rs"
Cohesion: 0.17
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 36 - "reasoning.rs"
Cohesion: 0.10
Nodes (19): budget_from(), ChatDefaults, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), mistral_effort(), mistral_tags_and_efforts(), MISTRAL_THINK (+11 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.13
Nodes (32): a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off(), call(), chat_body() (+24 more)

### Community 38 - "golden_blocks.rs"
Cohesion: 0.08
Nodes (53): route(), select_positions(), gated_mean(), mix(), norm_streams(), imrope_equals_neox_for_text_positions(), PARALLEL_MIN, rms_norm() (+45 more)

### Community 39 - "8. Piano di lavoro operativo (branch `feature/sycl-esimd-kernels`)"
Cohesion: 0.08
Nodes (26): 1. Dove sta la differenza (stato misurato di rustico contro Xenithium), 2. Che cosa fa Xenithium su questo modello (novità rispetto a `analisi-b-line.md`), 3. Decisioni da prendere (da registrare in PROGRESS.md prima di scrivere codice), 4. Fasi, 5. Ordine, dipendenze e rischi, 6. Prima voce da eseguire, 7.1 Dove sta il lavoro, 7.2 Fatto in questa sessione (misurato, con nota in `docs/bench/`) (+18 more)

### Community 40 - "gpu.rs"
Cohesion: 0.10
Nodes (20): Args, BATCH, run(), a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit() (+12 more)

### Community 41 - "plan.rs"
Cohesion: 0.12
Nodes (32): Dims, ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), budgets_parse_auto_as_no_limit(), buffers() (+24 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.11
Nodes (16): Prompts, bias_and_penalties_follow_llama_cpp(), by_logit(), Cand, clock_seed(), draw_follows_distribution_and_seed(), filters_keep_expected_sets(), greedy_takes_first_maximum() (+8 more)

### Community 43 - "quant.rs"
Cohesion: 0.07
Nodes (54): Rope, Stream, Kernels, add_assign_f32(), argmax_rows(), axpy_f32(), fill_f32(), get_rows() (+46 more)

### Community 44 - "M16 Dashboard v2: log, playground interattivo, ispezione richieste"
Cohesion: 0.08
Nodes (29): ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences, Decisions, ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste, Conseguenze, Decisioni, inflight::Registry and request capture/cancel, Stderr capture into log ring buffer (/api/logs) (+21 more)

### Community 45 - "respond"
Cohesion: 0.09
Nodes (21): Timings, Usage, emit_one(), Kind, Chat, Completion, Piece, Done (+13 more)

### Community 46 - "DeviceBuf"
Cohesion: 0.18
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 47 - "backend_ops.rs"
Cohesion: 0.12
Nodes (13): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), follow(), Guard, list(), Live (+5 more)

### Community 48 - "logs.rs"
Cohesion: 0.14
Nodes (15): global(), GLOBAL, Inner, install(), level_of(), levels_and_filters(), Line, LogBuffer (+7 more)

### Community 49 - "GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)"
Cohesion: 0.18
Nodes (19): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Hyper-connections (4 branches, low-rank 256, residual stream 4x2048), Attention indexer (MQA 4/1, dim 128, top-k 2048), MTP layer included as blk.40 (nextn_predict_layers=1), qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048), Multi-section RoPE [11,11,10,0], 64 dims, theta 1e7 (+11 more)

### Community 50 - "hardware.rs"
Cohesion: 0.14
Nodes (22): an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, max_removes_the_budgets_and_grows_everything(), plan() (+14 more)

### Community 52 - "scalar.rs"
Cohesion: 0.12
Nodes (41): argmax_before(), items(), rsycl_argmax_rows(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_conv_l2(), rsycl_dn_delta(), rsycl_dn_delta_norm_gate() (+33 more)

### Community 53 - "rsycl_ctx"
Cohesion: 0.05
Nodes (41): rsycl_ctx, dn_pf, dn_pf_cap, ev, exec, graph, keep_cols, keep_ready (+33 more)

### Community 54 - "blocks.cu"
Cohesion: 0.13
Nodes (21): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+13 more)

### Community 55 - "is_stub"
Cohesion: 0.25
Nodes (16): first_experts(), most_used_experts(), residents_go_where_the_uses_are(), is_stub(), argmax(), env(), expert_usage_and_call_cost(), key() (+8 more)

### Community 56 - "Scheduler<F>"
Cohesion: 0.13
Nodes (4): ConfigError, Done, Scheduler<F>, SchedulerConfig

### Community 57 - "ModelControl"
Cohesion: 0.10
Nodes (13): a_failed_load_is_reported_not_retried(), a_fixed_model_cannot_be_unloaded_and_quit_wakes_the_supervisor(), a_request_waits_for_the_load_and_the_supervisor_sees_it(), Inner, ModelControl, ModelState, Loaded, Loading (+5 more)

### Community 58 - "kernels/experts.rs"
Cohesion: 0.08
Nodes (27): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, DN_TILE, ExpertError, Shape, Unsupported (+19 more)

### Community 59 - "Cmd"
Cohesion: 0.15
Nodes (27): dot_fn(), dot_multi_fn(), DotFn, DotMultiFn, implementation(), matvec_rows(), supported(), dot_fn() (+19 more)

### Community 60 - "GraphError"
Cohesion: 0.14
Nodes (6): GraphError, Backend, Usage, View, Model<'m, B>, Workspace

### Community 61 - "Guida pratica a rustico"
Cohesion: 0.04
Nodes (46): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+38 more)

### Community 62 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 63 - "SYCL split-K matvec on B60 (2026-12-17)"
Cohesion: 0.20
Nodes (16): 2026-12-17 — SYCL split-K matvec on the B60: decode 39.6 → 47.2 tok/s, Speculative decoding bit-for-bit: one-token and multi-token matvec share decoder lane_sum_nt<1>, Correctness, Device busy time 24.3 -> 20.2 ms/token (wall 25.2 -> 21.2), SYCL split-K matvec on B60 (2026-12-17), Regressione Q8_0 8192x256 non diviso: 16.4 -> 19.8 us, Result, Speculative decoding: same output, bit for bit (+8 more)

### Community 64 - "RawCtx"
Cohesion: 0.10
Nodes (62): ATTEND_SPLIT_TOKENS, rsycl_argmax_rows(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_conv_l2(), rsycl_dn_delta(), rsycl_dn_delta_norm_gate(), rsycl_dn_delta_norm_gate_prefill() (+54 more)

### Community 65 - "2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)"
Cohesion: 0.12
Nodes (6): softmax_f32(), block_max(), block_sum(), nc_mqa_softmax(), vit_attention(), vit_layernorm()

### Community 66 - "router_tests.rs"
Cohesion: 0.17
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 67 - "moe_dpas.cpp"
Cohesion: 0.07
Nodes (40): moe_combine(), bf16, by_row_tier(), i8_group_accum(), launch_moe_dn(), launch_moe_gu(), MoeDpasDnK, MoeDpasGuK (+32 more)

### Community 68 - "GUIDA.it.md"
Cohesion: 0.06
Nodes (38): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Known: speculative decoding no speedup (D-040) (+30 more)

### Community 69 - "rustico"
Cohesion: 0.18
Nodes (11): resources, devices, reservations, command, deploy, image, ipc, ports (+3 more)

### Community 70 - "src/experts.rs"
Cohesion: 0.09
Nodes (21): Routed, Host, Vram, COPY_THREADS, CudaOptions, ExpertCache, ExpertPlacement, Hybrid (+13 more)

### Community 71 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 72 - "convert_dflash.rs"
Cohesion: 0.19
Nodes (23): a_folder_converts_to_a_gguf_with_the_same_values(), Args, config(), convert(), DflashConfig, Dir, folder(), int() (+15 more)

### Community 73 - "golden_sycl.rs"
Cohesion: 0.09
Nodes (24): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats, argmax(), check() (+16 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.07
Nodes (28): dn_delta(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative (+20 more)

### Community 75 - "2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance"
Cohesion: 0.11
Nodes (18): rsycl_topk_parts(), tk_before(), 2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance, Greedy identity, 2026-12-18 — F2: drafter DFlash 2 sulla B60 (SYCL), tok/s e accettazione, Cosa gira sul dispositivo, Dove va il tempo, prossimi passi, Identità greedy (+10 more)

### Community 76 - "logs.rs"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 77 - "DeltaNetDims"
Cohesion: 0.16
Nodes (16): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights<'a>, dims() (+8 more)

### Community 78 - "NemoChonk<'m>"
Cohesion: 0.13
Nodes (11): gdp_token(), GdpInputs, GdpWeights, indexer_scores(), LayerState, MIN_WEIGHT_SUM, mqa_attend(), NemoChonk (+3 more)

### Community 79 - "MILESTONES.md - Piano di sviluppo"
Cohesion: 0.05
Nodes (63): D-022 DeltaNet recurrence deferred chunked form, Gated DeltaNet chunked WY form (dn_delta_chunked), Online advice rules (/api/advice), Usage profiles (--profile chat|coding|agent|batch), UD-Q4_K_M quant, Known limits, MILESTONES.md - Piano di sviluppo, M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti (+55 more)

### Community 80 - "2026-12-10-kv-64k.it.md"
Cohesion: 0.07
Nodes (27): RTX 3060 Laptop 6 GB (sm_86), 2026-12-09 — Kernel CUDA di base (M3), rms_norm CUDA kernel, RoPE CUDA kernel, SwiGLU CUDA kernel, 2026-12-09 — `rustico-cuda`: memory pool e trasferimenti, cuMemAllocAsync stream-ordered allocation, OutOfBudget error (+19 more)

### Community 81 - "rustico-sycl/src/vision.rs"
Cohesion: 0.11
Nodes (21): PHASE_NS, Pooled, rsycl_vit_add(), rsycl_vit_attention(), rsycl_vit_convert(), rsycl_vit_gelu(), rsycl_vit_layernorm(), rsycl_vit_linear() (+13 more)

### Community 82 - "toolcalls.rs"
Cohesion: 0.10
Nodes (27): argument_text_without_parameter_blocks_passes_through(), arguments_to_json(), CALL1, CLOSE, CLOSEP, content(), delta_call(), inline_call_without_newlines() (+19 more)

### Community 83 - "Voci in ordine di priorità"
Cohesion: 0.08
Nodes (23): AGENTS.md, C0 — Misura di partenza e costo della verifica (prerequisito, nessun codice), C1 — Prefill: pezzi più grandi e anello di upload dimensionato in byte, C2 — Prefill: quota della CPU per gli esperti con pochi token, C3 — Decode: una parte degli esperti mancanti sul PCIe invece che sulla CPU, C4 — Verifica a più token economica (prerequisito di C5 e C6), C5 — MTP su CUDA rivalutato, con soglia di confidenza, C6 — DFlash2 sul dispositivo CUDA (+15 more)

### Community 84 - "expert-sim/src/main.rs"
Cohesion: 0.38
Nodes (12): bench_basic_kernels(), check(), data(), f32_to_f16_bits(), get_rows_matches_reference(), Gpu, gpu(), rel_err() (+4 more)

### Community 85 - "json"
Cohesion: 0.18
Nodes (10): main(), post(), VramPeak, complete(), main(), complete(), main(), main() (+2 more)

### Community 86 - "ChatTemplateError"
Cohesion: 0.11
Nodes (10): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, raise_exception_is_reported(), Raised (+2 more)

### Community 87 - "inspect.rs"
Cohesion: 0.14
Nodes (19): cache_type(), clip(), collapse(), collapse_and_ranges(), fmt_dims(), GIB, md_cell(), MIB (+11 more)

### Community 88 - "Q6Part"
Cohesion: 0.11
Nodes (19): q6_k_dotp(), q6_k_pre(), Q6Part, bq8, d, sc, uo, v (+11 more)

### Community 89 - "rustico-gguf/src/lib.rs"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 90 - "rustico-nemochonk/src/lib.rs"
Cohesion: 0.17
Nodes (20): AfterLayer, Attention, FeedForward, Gdp, Layer, Loader, MIN_WEIGHT_SUM, MixerWeights (+12 more)

### Community 91 - "dequant.h"
Cohesion: 0.14
Nodes (35): bitf(), block_bytes(), block_vals(), byteof(), f16(), grid4(), grid8(), half_to_float() (+27 more)

### Community 92 - "dflash_tests.rs"
Cohesion: 0.08
Nodes (25): top_k(), B, conv(), D, EPS, F, GRP, H (+17 more)

### Community 93 - "arc"
Cohesion: 0.10
Nodes (17): hw(), best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport, Image, Fatbin (+9 more)

### Community 94 - "golden_nemochonk.rs"
Cohesion: 0.11
Nodes (18): set_threads(), metadata(), Rng, toy(), VOCAB, argmax(), compare(), golden_dir() (+10 more)

### Community 95 - "threads.rs"
Cohesion: 0.12
Nodes (29): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+21 more)

### Community 96 - "paged.rs"
Cohesion: 0.20
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 97 - "monitor.rs"
Cohesion: 0.15
Nodes (16): RequestRecord, advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb() (+8 more)

### Community 98 - "SyclDevice"
Cohesion: 0.17
Nodes (18): attend(), attention_matches_the_reference_and_a_token_alone_gives_the_same_bits(), floats(), HD, KPOOL, KVD, N_HEAD, N_KV (+10 more)

### Community 99 - "rustico-cli/src/vision.rs"
Cohesion: 0.12
Nodes (14): EmbedCache, EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageKey, ImageTower, img() (+6 more)

### Community 101 - "Buf"
Cohesion: 0.29
Nodes (5): LayerState, Attention, Gdp, Loader<'_, 'm, D>, Tensor

### Community 102 - "bench_experts.rs"
Cohesion: 0.18
Nodes (13): Args, check_copy(), copies_that_leave_no_margin_are_refused(), copy_or(), et(), Layer, RAM_MARGIN, Raw (+5 more)

### Community 103 - "GgufFile"
Cohesion: 0.21
Nodes (7): GgufFile, EncoderError, Missing, Shape, Size, Type, load()

### Community 104 - "Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model"
Cohesion: 0.13
Nodes (16): CpuBackend, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-09 — Harness golden dei logit: riferimento CPU contro llama.cpp, Golden logits harness (top-1, KL vs llama.cpp), tests/golden/logits/prompts corpus (7 prompts, 491 tokens), tools/logit-dump, 2026-12-09 — Perplexity su wikitext-2: riferimento CPU contro llama.cpp, APP.md sec.10 criterion (+-1% PPL vs llama.cpp) (+8 more)

### Community 105 - "rustico-tokenizer/src/lib.rs"
Cohesion: 0.25
Nodes (4): Bpe, Symbol, TokenId, Tokenizer

### Community 106 - "GgufHeader"
Cohesion: 0.13
Nodes (23): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, parse_split_path(), split_err(), split_path(), split_u64(), bad_alignment_rejected() (+15 more)

### Community 107 - "is_stub"
Cohesion: 0.15
Nodes (22): a_kept_input_gives_the_same_bits(), cases(), device_top_k_matches_the_host(), f16_bits(), integer_dot(), matvec_bandwidth(), matvec_ids_matches_the_reference_for_every_type(), matvec_matches_the_reference_for_every_type() (+14 more)

### Community 108 - "profile.rs"
Cohesion: 0.24
Nodes (14): Change, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB, plan() (+6 more)

### Community 109 - "Sampler Ref Build"
Cohesion: 0.12
Nodes (15): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text (+7 more)

### Community 110 - "rustico-sycl/src/nemochonk.rs"
Cohesion: 0.10
Nodes (12): NemoChonkSycl, ptr(), ptr_mut(), quant(), rsycl_nc_add(), rsycl_nc_layer_norm(), rsycl_nc_relu_sqr(), rsycl_nc_stream_init() (+4 more)

### Community 111 - "ctx.h"
Cohesion: 0.05
Nodes (22): main(), state, buf, dir, seen, want, write_tensor(), json (+14 more)

### Community 112 - "nemochonk.cu"
Cohesion: 0.16
Nodes (25): warp_sum(), dot4(), e2m1(), f16_round(), half_scale(), ldw(), nc_add(), nc_gdp_conv() (+17 more)

### Community 113 - "2026-12-10-mmvq.it.md"
Cohesion: 0.10
Nodes (23): CudaBackend, 2026-12-09 — matvec quantizzato e matmul (dequant + SGEMM) su CUDA, Osservazioni, kernels/quant.cu matvec_* kernels, VRAM expert cache, hostio::Readback, Router logits wait (host sync), 2026-12-10 — Primo run del modello intero con il MoE ibrido (+15 more)

### Community 114 - "RouterConfig"
Cohesion: 0.15
Nodes (13): BlockDrafter, C0 - Baseline measurement and verification cost, C1 - Larger prefill chunks and byte-sized upload ring, C4 - Cheap multi-token verification, C5 - MTP on CUDA with confidence threshold, C6 - DFlash2 drafter on CUDA, C8 - CUDA graphs for decode and verify windows (D-035), CPU expert pool (rustico_cpu::kernels::experts) (+5 more)

### Community 115 - "serve.rs"
Cohesion: 0.11
Nodes (29): Hardware, Auto, Desktop, Laptop, Max, Workstation, apply_hardware(), apply_profile() (+21 more)

### Community 116 - "rsycl.cpp"
Cohesion: 0.05
Nodes (78): byte_of(), bytes_ne0(), dp4a(), g64hi(), g64lo(), GridPart, d, g (+70 more)

### Community 117 - "Plan"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 118 - "ngram.rs"
Cohesion: 0.30
Nodes (19): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), f32_matvec_matches_its_arithmetic_bit_for_bit(), fixture() (+11 more)

### Community 119 - "2026-12-11-speculative-ngram.it.md"
Cohesion: 0.22
Nodes (9): Disco (L2) e slot, stessa macchina, Disco (L2) e slot, stessa macchina, KV disk cache L2 (--kv-disk-cache, zstd), Prefix cache L1 (RAM, --prefix-cache-ram), Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`, test prefix_cache_serves_shared_blocks, test rewind_matches_fresh_sequence, Slot save/restore (--slot-save-path) (+1 more)

### Community 120 - "Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni"
Cohesion: 0.23
Nodes (14): SYCL device ordering: OpenCL vs Level Zero backends, 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni, Costi di lancio e trasferimento (micro-benchmark, B60 via Thunderbolt 3), Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni, Profilo del decode con i timestamp del dispositivo, Prossimi passi (stime, da misurare), Risultato, rsycl_upload_async: upload asincroni via anello pinned da 8 MiB (+6 more)

### Community 121 - "rsycl.cpp"
Cohesion: 0.06
Nodes (62): rsycl_ctx, gpus(), hcs_sigm(), hcs_silu(), mgraph, mmvq(), mmvq_any(), mmvq_dispatch() (+54 more)

### Community 122 - "advice.rs"
Cohesion: 0.21
Nodes (19): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+11 more)

### Community 123 - "CudaNemo"
Cohesion: 0.18
Nodes (3): check(), CudaNemo, NemoBuf

### Community 124 - "Matrix<'a>"
Cohesion: 0.19
Nodes (7): config(), enabled(), Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial(), threads(), Missing

### Community 125 - "2026-12-10-cpu-avx512.it.md"
Cohesion: 0.19
Nodes (11): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, rustico-cpu kernels/avx512.rs, rustico bench-experts command, avx2/avx512_is_bit_identical_to_scalar tests, Runtime dispatch AVX-512 / AVX2 / scalar (RUSTICO_NO_AVX512), Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori) (+3 more)

### Community 126 - "docs/budget-decode.md"
Cohesion: 0.21
Nodes (13): GdpDims, gdp_scratch_len(), GdpBuffers, Device, floats(), matches_the_cpu_reference_for_any_split_of_the_tokens(), model_dims(), time_of_a_model_layer() (+5 more)

### Community 127 - "Distribuzione accessi agli esperti e hit rate cache VRAM"
Cohesion: 0.14
Nodes (19): llama.cpp --n-cpu-moe (-ncmoe) layer-static expert placement, Concentrazione degli accessi (per layer, media sui 40 layer), Conclusioni, Corpus (116 774 token), Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09), Distribuzione accessi agli esperti e hit rate cache VRAM, tools/expert-sim (byte hit-rate simulator), tools/expert-trace (+11 more)

### Community 128 - "run.rs"
Cohesion: 0.22
Nodes (10): Args, drive(), generate(), prepare(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, run(), run_nemochonk() (+2 more)

### Community 129 - "M12 Backend Vulkan e stack Intel"
Cohesion: 0.05
Nodes (41): ADR-004 — Secondo backend: Vulkan prima, ROCm dopo, Audit del trait `Backend`, Conseguenze, Contesto, Decisione, ROCm/HIP deferred, Spike, Vulkan as second backend (+33 more)

### Community 130 - "TokenType"
Cohesion: 0.16
Nodes (11): Fragment, Text, Token, TokenType, Byte, Control, Normal, Undefined (+3 more)

### Community 131 - "Checkpoint"
Cohesion: 0.19
Nodes (6): R, Checkpoint, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.23
Nodes (17): aligned16(), dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at() (+9 more)

### Community 133 - "2026-12-10-kv-64k.it.md"
Cohesion: 0.13
Nodes (16): Memory planner (inspect --vram-budget), Split-cell attention (flash-decoding) + qsa_attend_combine, golden_full test (full model), Laptop GPU thermal throttling, qsa_attend_part kernel, backend_ops::sparse_attention_matches test, 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB, Come funziona (+8 more)

### Community 134 - "preprocess.rs"
Cohesion: 0.19
Nodes (17): bicubic(), cfg(), clip8(), decode(), flat_image_stays_flat_and_normalizes(), png_roundtrip_decodes(), PRECISION_BITS, PreprocessError (+9 more)

### Community 135 - "2026-12-09-cuda-backend.it.md"
Cohesion: 0.11
Nodes (12): 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU, Correttezza (stesso comando), golden_gpu test, llama.cpp decode baseline 37.4 tok/s, Osservazioni, Tempo per op sui pesi reali, Velocità del modello troncato (4 layer + testa), 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`) (+4 more)

### Community 136 - "Tokenizer"
Cohesion: 0.13
Nodes (12): Bigram, EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer (+4 more)

### Community 137 - "docs/bench/2026-12-10-kv-64k.md"
Cohesion: 0.07
Nodes (33): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Open issue: prefill 3.1x slower than llama.cpp at 64k, Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style) (+25 more)

### Community 138 - "CachePolicy"
Cohesion: 0.12
Nodes (8): Admission, CachePolicy, CacheStats, evict_coldest_empties_the_lowest_scores_first(), Layer, lfu_with_decay_admits_and_evicts(), STATS_MAGIC, stats_round_trip_and_warm_order()

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.39
Nodes (18): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+10 more)

### Community 140 - "3. Da dove viene la velocità di B-Line"
Cohesion: 0.12
Nodes (16): 1. Che cos'è, 2. Numeri pubblicati sulla B60 (1 scheda) e confronto, 3.10 Serving, 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6), 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe, 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto, 3.4 Hyper-connections fuse, 3.5 lm_head a due stadi e scelta sul dispositivo (+8 more)

### Community 141 - "embed.rs"
Cohesion: 0.21
Nodes (10): base64(), embeddings(), inputs(), INSTRUCT, JUDGE, loaded(), MAX_ITEMS, MODEL_LOAD_WAIT (+2 more)

### Community 142 - "GgufWriter"
Cohesion: 0.15
Nodes (16): DEFAULT_ALIGNMENT, GgufWriter, PendingTensor, put_str(), put_value(), streamed_file_equals_the_buffered_one(), StreamWriter, StreamWriter<W> (+8 more)

### Community 143 - "tests/mqa.rs"
Cohesion: 0.16
Nodes (13): top_cells(), DIM, floats(), HEADS, INDEX_DIM, INDEX_HEADS, Layer, matches_the_cpu_reference() (+5 more)

### Community 144 - "rustico-vulkan/src/nemochonk.rs"
Cohesion: 0.11
Nodes (10): MARGIN, NemoChonkCuda, GEMM_MIN_TILES, GEMM_MIN_TOKENS, matvec_shader(), MAX_UPDATE, NemoChonkVk, Pipes (+2 more)

### Community 145 - "docs/bench/2026-12-11-speculative-ngram.md"
Cohesion: 0.13
Nodes (16): Gated DeltaNet linear attention (30 layers), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks), MTP multi-token prediction layer, N-gram speculative (lookup) decoding, Qwen4-35B-A3B model (qwen4exp), Qwen Sparse Attention with indexer (10 layers, 2048 token budget), Speculative verify and rollback (KV truncation, recurrent states) (+8 more)

### Community 146 - "Cmd"
Cohesion: 0.09
Nodes (21): Cli, Cmd, Bench, BenchExperts, ConvertDflash, ConvertNemochonk, Describe, Hw (+13 more)

### Community 147 - "2026-12-16-sycl-vulkan-opt.it.md"
Cohesion: 0.17
Nodes (14): Vulkan tiled GEMM gemm_<type> (64x64, fused dequant), Decision D-043: XMX joint_matrix rejected, RUSTICO_SYCL_PROFILE profiling, SYCL tiled GEMM (64x128, local memory, decode in groups of 8), GEMM_MIN_TOKENS 16 -> 192, GEMM_MIN_TOKENS 16 -> 192, 2026-12-17 — rustico against llama.cpp on the Arc Pro B60, 2026-12-17 — rustico contro llama.cpp sulla Arc Pro B60 (+6 more)

### Community 148 - ".pass"
Cohesion: 0.24
Nodes (3): Context, ctx_of(), DFlash<'a, D>

### Community 149 - "instant"
Cohesion: 0.14
Nodes (9): HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range(), sum(), sum_avx2() (+1 more)

### Community 150 - "disk.rs"
Cohesion: 0.06
Nodes (49): archs(), compile(), find_nvcc(), inline_includes(), main(), block(), BlockFile, Counters (+41 more)

### Community 151 - "warp_sum"
Cohesion: 0.17
Nodes (11): rms_norm_f32(), 2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB), Decode A/B (`bench --pp 512 --tg 128 --depth 0,4096 --cpu-threads 6 --prefill-gpu-min-tokens 64`), 2026-12-18 — Kernel densi lenti del decode: decode +17–24%, stessi bit (RTX 3060 Laptop 6 GB), A/B del decode (`bench --pp 512 --tg 128 --depth 0,4096 --cpu-threads 6 --prefill-gpu-min-tokens 64`), Micro-benchmark (`bench_quant_products`, 1 token, µs), Secondo giro: cosa resta, e tre tentativi che non hanno reso, Stessi bit (+3 more)

### Community 152 - "BlockQ8K"
Cohesion: 0.08
Nodes (64): apply_signs(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2(), iq2_xxs_avx2(), iq3_s_avx2() (+56 more)

### Community 153 - "VkError"
Cohesion: 0.10
Nodes (15): VkBackendError, Host, Vk, Result, spirv(), vk(), VkError, NoDevice (+7 more)

### Community 154 - "reference/dflash.rs"
Cohesion: 0.12
Nodes (16): berr(), Bufs, DFlash, DFlash<'a, Host>, dot(), DraftDevice, ensure(), Host (+8 more)

### Community 155 - "Type"
Cohesion: 0.11
Nodes (18): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+10 more)

### Community 156 - "Tokenizer"
Cohesion: 0.14
Nodes (13): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Forward::forward_batch, Model::forward_multi, forward_multi_matches_single test (+5 more)

### Community 157 - "moe_dpas.rs"
Cohesion: 0.10
Nodes (17): argmax_rows_matches_host_reference(), delta_net_lazy_replay_matches_sequential_bit_for_bit(), f32_bytes(), dpas_i8_bandwidth_b60(), dpas_i8_matches_cpu_and_is_bit_identical_across_m(), rel_err(), f32_bytes(), hc_dpas_fused_is_bit_identical_across_n_and_matches_cpu() (+9 more)

### Community 158 - "quantize.rs"
Cohesion: 0.08
Nodes (43): Args, Arr, bf16_rounds_to_nearest_even(), checkpoint(), data_is_big(), encode_tensor(), export_mmproj(), gptq_becomes_q4_0_exactly() (+35 more)

### Community 159 - "nemochonk/config.rs"
Cohesion: 0.14
Nodes (13): Ffn, Dense, Moe, None, GATING_SIGMOID, HOUSEHOLDER, Mixer, Attention (+5 more)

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

### Community 167 - "rustico-cli/src/nemochonk.rs"
Cohesion: 0.16
Nodes (17): decode_usage(), encode_usage(), is_nemochonk(), load(), LoadOptions, MAX_CHUNK, read_ahead(), refuse() (+9 more)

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
Cohesion: 0.09
Nodes (40): ExpertTensor, Out, Pair, activations(), activations_quantize_like_the_reference(), add_block(), block(), BLOCK (+32 more)

### Community 172 - "golden_vk.rs"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C0: CUDA baseline and verify-pass cost (RTX 3060 Laptop 6 GB), Baseline (runs 2 and 3, tok/s), 2026-12-18 — C0: baseline CUDA e costo del passo di verifica (RTX 3060 Laptop 6 GB), Baseline (run 2 e 3, tok/s), Lettura, Non fatto / prossimo, Passo di verifica, testo vero, ms per passata (run 2 / run 3), Not done / next (+2 more)

### Community 174 - "src/hw.rs"
Cohesion: 0.06
Nodes (33): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, table() (+25 more)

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
Cohesion: 0.10
Nodes (18): gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S (+10 more)

### Community 179 - "2. Dettaglio micro-benchmark e profiling per fase"
Cohesion: 0.20
Nodes (9): 1. Progressione cumulativa (`scripts/stream_bench.py --runs 2`, `--ctx 8192`, greedy), 2. Dettaglio micro-benchmark e profiling per fase, 3. Rivalutazione SYCL Command Graphs su Level Zero (S2.5 / D-045), 4. Identità bit-per-bit verificata, Benchmark SYCL Fase 2 (S2.3 + S2.4 + S2.1 + S2.2) — Intel Arc Pro B60, S2.1 — DeltaNet fuso + `BF16 → DpasI8` + `moe_route_pack` 64T/token, S2.2 — QSA fuso (`kvi` + `rsycl_qsa_prep` + dense skip-indexer `len ≤ top_k`), S2.3 — HC fuso 3 lanci + `moe_route_pack` parallelo (+1 more)

### Community 180 - "2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C3: parte degli esperti mancanti sul PCIe nel decode — risultato negativo (RTX 3060 Laptop 6 GB), Cosa è stato provato, Decisione, Perché (non misurato a parte), Risultati (decode tok/s), Results (decode tok/s) (+2 more)

### Community 181 - "qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — Start-up CPU calibration: what it decides, how it moves, and what it does to A/B runs (RTX 3060 Laptop 6 GB), Change and rules, Does the decision it takes matter?, How the measure moves, 2026-12-18 — Calibrazione CPU all'avvio: cosa decide, come si muove e cosa fa alle prove A/B (RTX 3060 Laptop 6 GB), Come si muove la misura, Cosa fa alle misure, La decisione che prende conta? (+2 more)

### Community 182 - "golden_gpu.rs"
Cohesion: 0.28
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 183 - "Drafter DFlash 2 (dflash.rs, passata f32 CPU)"
Cohesion: 0.07
Nodes (30): Intel Arc Pro B60 (BMG G21, Thunderbolt), B-Line (fork Apache-2.0 di Xenithium, C++20/SYCL/ESIMD), B-Line F0: roofline del decode e costo della verifica, B-Line F1: verifica multi-token economica, B-Line F2: drafter DFlash 2 (feature tap, catena), Trait BlockDrafter (rustico-spec), rustico convert-dflash (safetensors -> GGUF), D-031 Scheduler a slot con un forward per sequenza (+22 more)

### Community 184 - "vision.cpp"
Cohesion: 0.34
Nodes (12): items(), rsycl_vit_add(), rsycl_vit_attention(), rsycl_vit_convert(), rsycl_vit_gelu(), rsycl_vit_layernorm(), rsycl_vit_linear(), rsycl_vit_linear_xmx() (+4 more)

### Community 185 - "Intel Arc Pro B60 (BMG G21, 24 GB)"
Cohesion: 0.14
Nodes (13): Banda dei pesi (subgroup fissato a 32), Correttezza, Intel Arc Pro B60 (BMG G21, 24 GB), Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan shader matvec_q8_0.comp (32-lane subgroup, subgroupAdd), Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11 (+5 more)

### Community 186 - "FakeTarget"
Cohesion: 0.35
Nodes (11): a_backend_device_matches_the_host_pass(), causal_rows_ignore_later_rows(), configs_the_arithmetic_does_not_cover_are_refused(), FakeTarget, features(), flat(), pass_matches_an_f64_reference(), Rng (+3 more)

### Community 187 - "encode.rs"
Cohesion: 0.25
Nodes (15): block_q4_0(), block_q4_k(), block_q5_k(), block_q6_k(), block_q8_0(), BlockFn, can_quantize(), f16() (+7 more)

### Community 188 - "M13 Backend SYCL per Intel Xe2"
Cohesion: 0.04
Nodes (92): ADR-005 — Stack Intel (piano futuro), Aggiornamento 2026-12-11: B60 collegata, prime misure, Aggiornamento: hardware disponibile, Contesto, Decisione proposta, Fasce hardware, Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), Opzioni di stack (+84 more)

### Community 189 - "ThreadPool"
Cohesion: 0.14
Nodes (11): a_panic_beside_waits_for_the_workers(), Job, part(), parts_cover_the_range(), pin_to(), pin_to_cpu(), runs_every_thread_once_per_job(), Shared (+3 more)

### Community 190 - "2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)"
Cohesion: 0.20
Nodes (8): 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C7: avvio a caldo della cache esperti da un profilo — nessun guadagno robusto (RTX 3060 Laptop 6 GB), Cosa è cambiato, Decisione, Misura, Measure, What changed

### Community 191 - "2026-12-10-mmq.it.md"
Cohesion: 0.14
Nodes (11): Dequant + cuBLAS SGEMM matmul path, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, 2026-12-10 — Prefill a prodotti interi (MMQ) ed esperti raggruppati, bench_quant_products micro-benchmark, Micro-benchmark (`bench_quant_products`, RTX 3060 Laptop), kernels/mmq.cu (q8_1 activations, mma.sync s8), mmq_grouped_* grouped expert kernels, mmq_matches_q8_1 test (+3 more)

### Community 192 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.18
Nodes (11): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte) (+3 more)

### Community 193 - "chat.rs"
Cohesion: 0.26
Nodes (8): float_repr_like_python(), generation_tags_become_noops(), NAME, py_float_repr(), RAISED_PREFIX, strip_generation_tags(), tojson(), write_py_json()

### Community 194 - "rsycl.h"
Cohesion: 0.13
Nodes (13): rsycl_gdp(), silu(), softplus(), gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort() (+5 more)

### Community 195 - "iq_buffer.rs"
Cohesion: 0.10
Nodes (18): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+10 more)

### Community 196 - "2026-12-10-scheduler.it.md"
Cohesion: 0.18
Nodes (9): 2026-12-10 — Scheduler e server: decode con più sequenze, 2026-12-10 — Scheduler e server: decode con più sequenze, rustico serve OpenAI endpoints (completions, SSE streaming, stop, cancel), Multi-sequence decode (--parallel, interleaved steps), prefill_gpu_min_tokens calibration fix (time_decode warm-up, threshold >= 2), `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl), `rustico run` (128 token) (+1 more)

### Community 197 - "Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.35
Nodes (12): D-049: batching changed text on SYCL (rows sent to GEMM), fixed, Decode roofline: 2.286 GB weights/token, 213 GB/s (47% of peak), ~200 tok/s ceiling, DFlash2 drafter acceptance (2.6-5.4 tokens/step), Decode roofline and verify cost on the B60 (F0 of the B-Line plan), GEMM_MIN_TOKENS = 16 (tiled f32 GEMM threshold), Roofline del decode e costo della verifica sulla B60 (F0 B-Line), multi_seq bit-for-bit identity, docs/piano-b-line.md (B-Line plan, item F0) (+4 more)

### Community 198 - "Q40Part"
Cohesion: 0.17
Nodes (11): q4_0_dotp(), 2026-12-19 — AutoRound W4A16 checkpoint as a GGUF (X1): Q4_0 experts, +1.6% perplexity, Decisions (DQ-X1, DQ-X2), 2026-12-19 — Checkpoint AutoRound W4A16 come GGUF (X1): esperti Q4_0, perplexity +1,6%, Che cosa c'è, Decisioni (DQ-X1, DQ-X2), Qualità (`tests/model_compare.rs`: wikitext-2, 8 chunk da 512, 2040 token valutati, matvec intera, stessa tokenizzazione), Velocità (decode, `bench --pp 0 --tg 256`, alternato, 3 prove) (+3 more)

### Community 199 - "Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model"
Cohesion: 0.20
Nodes (19): Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure), Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-17 — SYCL ahead-of-time compilation for the B60, SYCL ahead-of-time compilation for the B60, 2026-12-17 — Compilazione SYCL in anticipo (AOT) per la B60, Compilazione SYCL AOT per la B60, librsycl.so, RUSTICO_SYCL_TARGETS env var (+11 more)

### Community 200 - "Q8Part"
Cohesion: 0.16
Nodes (12): mmvq_shape(), vec_dot_q8_0(), Cosa è cambiato, What changed, 2026-12-19 — Fused hyper-connection step (X3, first item): bit-identical, +0.5%, Correctness, 2026-12-19 — Passo HC fuso (X3, prima voce): identico al bit, +0,5%, Correttezza (+4 more)

### Community 201 - "Parser"
Cohesion: 0.33
Nodes (9): partial_suffix(), byte_by_byte_pushes_give_one_call_and_no_content(), Event, Call, Content, merge(), mistral_calls_across_chunks(), Parser (+1 more)

### Community 202 - "First whole-model run with hybrid MoE"
Cohesion: 0.20
Nodes (12): Expert Cache (VRAM), VRAM Memory Plan (rustico inspect --vram-budget), plan_matches_measured_vram test, AVX-512 VNNI CPU kernels, AVX2 Q8_K Expert Kernels, Decode synchronization analysis, Hybrid MoE First Full-Model Run, Persisted Expert Statistics Warm-up (--expert-stats) (+4 more)

### Community 203 - "GgufHeader"
Cohesion: 0.11
Nodes (6): GgufHeader, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, TensorInfo

### Community 204 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.22
Nodes (8): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, test gpu_matches_cpu, GPU vision encoder (cuBLAS f32 SGEMM + vision.cu, mmproj BF16), Tempi, Tempi

### Community 205 - "SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s)"
Cohesion: 0.17
Nodes (31): SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s), IQ grids in local memory (tried, dropped), Matvec esperti SYCL a prodotti interi per i tipi IQ, test matvec_ids_matches_the_reference_for_every_type, rsycl_mmvq_ids (IDS form of mmvq, called by rsycl_matvec_ids), vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m (ported from rustico-cuda mmvq.cu), SYCL Q4_K/Q5_K/IQ4_XS integer-dot matvec (59.4 -> 65.3 tok/s), 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s (+23 more)

### Community 206 - "golden.rs"
Cohesion: 0.08
Nodes (28): chat_template_fixture_is_the_model_template(), check_attributes(), check_encoding(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), tekken_matches_llama_cpp() (+20 more)

### Community 207 - "mmvq q8_1 + dp4a matvec bench"
Cohesion: 0.22
Nodes (10): CudaBackend truncated 4-layer model bench, Basic CUDA kernels (M3) bench, CUDA Basic Kernels Benchmark, Kernel Fusion (hyper-connections + RMSNorm + residual), CUDA quantized matvec/matmul bench, Grouped expert kernels (mmvq_grouped, swiglu_q8_1), mmvq q8_1 + dp4a matvec bench, Multi-sequence batch, priorities, queue limit (+2 more)

### Community 208 - "rustico-cuda/tests/nemochonk.rs"
Cohesion: 0.24
Nodes (10): argmax(), device(), env(), key(), kl(), load(), long_context_matches_llama_cpp(), released_model_matches_llama_cpp() (+2 more)

### Community 209 - "Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60"
Cohesion: 0.15
Nodes (13): Decisioni (prese il 2026-12-17), F0 — Misura comune e tetti (prerequisito, piccolo) — fatto 2026-12-17, F1 — Verifica multi-riga economica (sblocca lo speculative), F2 — Drafter a blocchi DFlash2 (la leva più grande, ×1,8–2,6 attesi), F3 — Kernel di decode per Xe2 (ESIMD + DPAS, fusioni), F4 — Campionamento e lm_head sul dispositivo, F5 — Grafo del passo su Level Zero (rivedere D-045), F6 — Prefill con XMX (obiettivo ≥ 3.000 tok/s) (+5 more)

### Community 210 - "context"
Cohesion: 0.13
Nodes (9): build(), open(), report(), ModelRunner, SchedulerStats, BlockDrafter, Draft, DraftContext (+1 more)

### Community 211 - "docs/bench/hw.md"
Cohesion: 0.06
Nodes (35): GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant, Hardware tiers: iGPU, discrete Arc, data center (+27 more)

### Community 212 - "VramPeak"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 213 - "Misure hardware macchina di riferimento"
Cohesion: 0.18
Nodes (12): Banda RAM in lettura (buffer 4 GiB, migliore di 5), D-002: cold experts computed on CPU (confirmed), Misure hardware macchina di riferimento, GPU (trasferimenti 2048 MiB, migliore di 12), Intel i7-11800H (AVX2 + AVX-512), Impatto sulle stime (APP.md §10), Configurazione DIMM asimmetrica (Intel Flex Memory), Misure hardware — macchina di riferimento (+4 more)

### Community 214 - "2026-12-10-long-context.it.md"
Cohesion: 0.17
Nodes (10): rustico bench (llama-bench style), 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), scripts/needle.py needle-in-a-haystack, `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`, rustico serve, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`) (+2 more)

### Community 216 - "src/gdp.rs"
Cohesion: 0.13
Nodes (12): Buffers, Dims, GdpBuffers, rsycl_gdp(), SyclDevice, need(), rsycl_indexer_scores(), rsycl_mqa_attend() (+4 more)

### Community 217 - "2026-12-16-sycl-model-b60.it.md"
Cohesion: 0.15
Nodes (11): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, ADR-005 Intel path threshold, Correttezza, Lettura, rustico SYCL backend (rustico-sycl), test sycl_is_deterministic (+3 more)

### Community 218 - "Splitter"
Cohesion: 0.25
Nodes (8): Part, Content, Reasoning, Splitter, State, Content, Reasoning, Start

### Community 219 - "environment"
Cohesion: 0.17
Nodes (17): NVIDIA_DRIVER_CAPABILITIES, NVIDIA_VISIBLE_DEVICES, ONEAPI_DEVICE_SELECTOR, RUSTICO_API_KEY, RUSTICO_CHAT_TEMPLATE, RUSTICO_CHAT_TEMPLATE_KWARGS, RUSTICO_CPU_SPIN_US, RUSTICO_MMPROJ (+9 more)

### Community 220 - "ValueType"
Cohesion: 0.05
Nodes (36): Value, Array, Bool, F32, F64, I16, I32, I64 (+28 more)

### Community 221 - "VisionConfig"
Cohesion: 0.24
Nodes (15): attention(), Block, dot(), gelu(), InputPrep, interpolated_positions(), layer_norm(), linear() (+7 more)

### Community 222 - "docs/GUIDA.md"
Cohesion: 0.03
Nodes (81): AGENTS.md (agent instructions), Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, APP.md (rustico specification), Web dashboard and playground, Docker multi-stage CUDA image, Engram n-gram embedding table (20B params), Expert VRAM cache with LFU decay policy, Expert placement: routed experts in RAM, hot in VRAM cache (+73 more)

### Community 223 - "rustico-sycl/tests/multi_seq.rs"
Cohesion: 0.61
Nodes (7): argmax(), diffs(), forward_multi_matches_single(), lone(), M, max_diff(), together()

### Community 224 - "docs/bench/2026-12-10-cpu-experts.md"
Cohesion: 0.18
Nodes (12): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, AVX2 kernels bit-identical to scalar, AVX-512 VNNI + VBMI lever, rustico bench-experts command, calibrate_threads, CPU expert kernels are compute-bound (~50% RAM bandwidth), Hugepages and software prefetch: no measurable effect (+4 more)

### Community 225 - "GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits)"
Cohesion: 0.22
Nodes (13): Finding: layer layout from recurrent_layers metadata, docs/bench/hw.md RAM bandwidth measurement, Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), Expert quant types per layer (IQ1_M..IQ3_S, Q4_K at MTP), GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits), GSQ-RCO-IQ3_XXS quant (experts IQ1_M..IQ3_S, imatrix), imatrix calibration (632 entries, 1000 chunks), token_embd.weight (2048x248320 BF16) (+5 more)

### Community 226 - "2026-12-10-decode-sync.it.md"
Cohesion: 0.15
Nodes (11): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`), hostio::UploadRing (pinned ring) (+3 more)

### Community 228 - "path"
Cohesion: 0.22
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 229 - "rustico-vulkan/tests/nemochonk.rs"
Cohesion: 0.38
Nodes (10): argmax(), device(), env(), key(), kl(), load(), long_context_matches_llama_cpp(), released_model_matches_llama_cpp() (+2 more)

### Community 230 - "Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1)"
Cohesion: 0.28
Nodes (9): Decision D-004 (Engram on NVMe), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), GGUF split files (split.no/split.count/split.tensors.count), rustico-gguf parser, rustico inspect command, per_layer_token_embd.weight (128x160003584 Q8_0, 21.76 GB), Engram/PLE projection tensors at blk.1 (ple_key, ple_value, ple_conv1d, ple_norm_*), Split 2/2 tensor table (Engram) (+1 more)

### Community 231 - "CudaBackend Benchmark (truncated model full-GPU)"
Cohesion: 0.22
Nodes (10): CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention), CUDA Quantized Matvec & Matmul Benchmark, matvec_* Quantized Kernels (quant.cu, warp per row, x in shared memory), ggml mmvq path (q8_1 activations + dp4a) (+2 more)

### Community 232 - "ModelConfig"
Cohesion: 0.13
Nodes (18): open(), ConfigError, Invalid, Missing, Tensor, UnsupportedArch, EngramConfig, HyperConnConfig (+10 more)

### Community 233 - "Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL"
Cohesion: 0.15
Nodes (13): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+5 more)

### Community 234 - "CHANGELOG"
Cohesion: 0.22
Nodes (9): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [Non rilasciato], Noto, Release 0.1.0 (2026-12-11), Unreleased: chat template/reasoning, vision, profiles, tune (+1 more)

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

### Community 239 - "docs/bench/expert-access.md"
Cohesion: 0.28
Nodes (8): Byte Hit Rate metric, Byte hit rate metric (CPU time proportional to bytes), tools/expert-sim, tools/expert-trace, LRU Policy, LFU-decay vs LRU vs static policies, Bottleneck shifts to GPU fixed weights (~6 ms) and 40 syncs/token, Hit rate measured 78-84% raises ceiling to 68-83 tok/s

### Community 240 - "ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`"
Cohesion: 0.20
Nodes (8): ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`, Consequences, Context, Decisions, ADR-007 — Tool calling: la sintassi nativa del modello diventa `tool_calls` OpenAI, Conseguenze, Contesto, Decisioni

### Community 241 - ".from_gguf"
Cohesion: 0.25
Nodes (6): Result, TokenizerError, Invalid, Missing, Unsupported, byte_to_char_table()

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

### Community 248 - "2026-12-11-vulkan-model-b60.it.md"
Cohesion: 0.13
Nodes (13): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), golden_vk test (4-layer truncated model vs CpuBackend), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero) (+5 more)

### Community 249 - "NemoChonk: revisione delle prestazioni — 2026-12-22"
Cohesion: 0.25
Nodes (7): Accodamento durante gli esperti su CPU, Correttezza dopo le modifiche, Da rivalutare, Dove andava il tempo, Modello vero, NemoChonk: revisione delle prestazioni — 2026-12-22, Residenti scelti su tutti gli strati

### Community 250 - "2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)"
Cohesion: 0.29
Nodes (7): 1. Roofline del decode (OpenCL, profondità 0, 64 token), 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line), 2. Costo della verifica di k token, 3. Velocità vista dal client, Profilo di un passo da 8 token (OpenCL, 4 passi), Strumenti aggiunti, Verifiche

### Community 251 - "Router"
Cohesion: 0.10
Nodes (9): ConfigError, Invalid, Parse, LocalCfg, Router, RouterConfig, secs(), serve_standalone() (+1 more)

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
Cohesion: 0.26
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 258 - "services"
Cohesion: 0.22
Nodes (8): volumes, name, volumes, services, llamacpp, rustico, volumes, rustico-models

### Community 260 - "qsa_select"
Cohesion: 0.07
Nodes (43): block_scan(), kvc_copy(), kvc_plan(), qsa_attend_combine(), qsa_scores(), qsa_select(), qsa_tile_blocks(), sel_key() (+35 more)

### Community 261 - "Measured rustico CUDA state (decode, prefill, verify cost)"
Cohesion: 0.67
Nodes (3): Qwen4-35B-A3B IQ3_XXS model (with Engram n-gram shard), RTX 3060 Laptop 6 GB / RTX 3060 12 GB (seldon), Measured rustico CUDA state (decode, prefill, verify cost)

### Community 262 - "ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`"
Cohesion: 0.33
Nodes (7): hc_combine(), ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`, Alternative scartate, Conseguenze, Contesto, Decisione, Note di implementazione (2026-12-09)

### Community 263 - "2026-12-16-decode-workspace.it.md"
Cohesion: 0.17
Nodes (11): 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token, Allocazioni di scratch nel decode, Baseline di oggi, Decision D-041: no pre-allocated decode workspaces, Decode scratch pool cost (~1100 allocs/token, 126 ns each, 0.4%), test pool_cost (+3 more)

### Community 265 - "steps"
Cohesion: 0.36
Nodes (9): steps, steps, GH_TOKEN, steps, env, name, run, uses (+1 more)

### Community 289 - "Model"
Cohesion: 0.12
Nodes (8): ModelRunner<'a, 'm, B>, Target, Layer, Mixer, Recurrent, Sparse, Model, Mtp

### Community 291 - "2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K)"
Cohesion: 0.29
Nodes (7): 2026-12-10 — Kernel CPU degli esperti (AVX2, Q8_K), Conclusioni, Decode con tutti gli esperti mancati (`rustico bench-experts`), Esperti in cache (stessi 8 esperti, layer 20 IQ3_S; misura il calcolo, non la RAM), Kernel su un thread, righe in cache (`cargo test -p rustico-cpu --release --lib kernel_throughput -- --ignored --nocapture`), Pagine: mmap del GGUF, copia con THP, copia con pagine da 4 KiB (run alternati), Thread (pinnati, un core fisico ciascuno, mmap)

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

### Community 296 - "Cfg"
Cohesion: 0.29
Nodes (7): Cfg, min_keep, min_p, seed, temp, top_k, top_p

### Community 297 - "LocalKind"
Cohesion: 0.33
Nodes (6): LocalKind, Chat, Completion, Embeddings, None, Rerank

### Community 298 - "Qwen4-35B-A3B model (qwen4exp)"
Cohesion: 0.12
Nodes (11): split_tekken_num3(), Flags, .DEFINED, .LETTER, .MARK, .NUMBER, .WHITESPACE, letter_case() (+3 more)

### Community 299 - "with"
Cohesion: 0.29
Nodes (7): with, fetch-depth, merge-multiple, name, path, pattern, ref

### Community 300 - "budget-decode.it.md"
Cohesion: 0.10
Nodes (22): 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39), 2. Calibrazione su llama.cpp, 3. Proiezione per rustico @ 64k, 4. Conclusioni, 5. Aggiornamento: hit rate misurato (stesso giorno), 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M, Budget del decode con le misure reali (2026-12-09), D-013 GSQ-RCO-IQ3_XXS chosen for speed (+14 more)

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

### Community 306 - "nemo.cpp"
Cohesion: 0.53
Nodes (7): rsycl_nc_add(), rsycl_nc_layer_norm(), rsycl_nc_relu_sqr(), rsycl_nc_stream_init(), rsycl_nc_stream_read(), rsycl_nc_stream_write(), run()

### Community 308 - "release.yml"
Cohesion: 0.33
Nodes (5): env, CUDA_ARCHS, name, permissions, contents

### Community 309 - "CudaError"
Cohesion: 0.13
Nodes (14): CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, driver(), launch_err() (+6 more)

### Community 310 - "ADR-001-stack.it.md"
Cohesion: 0.15
Nodes (15): ADR-001 — Stack: Rust + cudarc + kernel `.cu` propri, nessun framework ML nel percorso core, Alternative scartate, Conseguenze, Contesto, cudarc (CUDA driver bindings), Decisione, No ML framework (candle/burn/tch) in core path, Own GGUF parser on memmap2 (zero-copy) (+7 more)

### Community 311 - "synthetic"
Cohesion: 0.60
Nodes (3): main(), pixel(), synthetic()

### Community 312 - "dequantize"
Cohesion: 0.12
Nodes (21): quantize(), bf16_to_f32(), dequantize(), is_supported(), QuantError, SizeMismatch, Unsupported, bf16() (+13 more)

### Community 313 - "Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video)"
Cohesion: 0.22
Nodes (8): Ordine e uscita, Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video), Stato di partenza verificato, Stato finale (2026-12-19), V1 — Encoder SYCL (priorità 1), V2 — Piano di memoria, V3 — Cache delle immagini, V4 — URL e video

### Community 314 - "golden.rs"
Cohesion: 0.20
Nodes (9): 1. Obiettivo e vincoli, 2. Cosa c'è nel GGUF, 3. Memoria, 4. Grafo (da `nemochonk.cpp`), 5. Tokenizer, 6. Fasi, 7. Rischi, Estensione del 2026-12-22: CUDA e Vulkan (+1 more)

### Community 315 - "2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download"
Cohesion: 0.33
Nodes (6): 1. Graph of the decode step: measured, not adopted, 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download, 2. One q8_1 copy of a block's input, 3. Logits download, Checks, Model

### Community 316 - "2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente"
Cohesion: 0.33
Nodes (6): 1. Grafo del passo di decode: misurato, non adottato, 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente, 2. Una sola copia q8_1 dell'input di un blocco, 3. Copia dei logit, Modello, Verifiche

### Community 317 - "release"
Cohesion: 0.50
Nodes (4): release, if, needs, runs-on

### Community 318 - "2026-12-11-speculative-ngram.it.md"
Cohesion: 0.31
Nodes (8): Base path not bit-for-bit deterministic (experts GPU/CPU, sum order), Decision D-040: MTP cannot give speedup with CPU expert split, hc_concat backend op (CPU+CUDA), MTP drafter (serve --spec mtp, Model::load_mtp, mtp_advance, blk.40), n-gram drafter (--spec ngram), Speculative rollback (DeltaNet state copy + KV/Engram rewind), SpecCosts online cost model, test speculative_greedy_output_equals_sequential

### Community 319 - "ConfigError"
Cohesion: 0.22
Nodes (8): ConfigError, Deepstack, Key, NotMmproj, Projector, reads_the_qwen4_mmproj(), VisionConfig, Preprocessor

### Community 320 - "Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60"
Cohesion: 0.25
Nodes (7): 1. Micro-benchmark kernel ESIMD XMX/DPAS su B60, 2. `rustico bench` (`AutoRound-Q4_0`, `--sycl 0`, `--pp 512 --tg 128 --verify 1,2,3,4,8`), 3. `scripts/stream_bench.py --runs 2` (client end-to-end, `--ctx 8192`, greedy), 4. Identità bit-per-bit verificata, Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60, `dpas_i8` (`12288 × 2048`, `Q5_K` → `RepackI8` VNNI, `tests/dpas.rs`), `moe_dpas` (`256 esperti, top-8, H=2048, I=512, SI=512`, `W4G128` + shared `RepackI8`, `tests/moe_dpas.rs`)

### Community 321 - "Benchmark SYCL Fase 3 (S3.1 — Prefill XMX/DPAS) — Intel Arc Pro B60"
Cohesion: 0.33
Nodes (5): 2. Micro-benchmark kernel prefill (`tests/prefill.rs` su B60), 3. Progressione end-to-end `rustico bench` (`AutoRound-Q4_0`, `--sycl 0`, `--ctx 4096`), 4. Breakdown per-kernel `pp 512` (`--batch 512`, `RUSTICO_SYCL_PROFILE=1`), 5. Validazione finale end-to-end (`stream_bench.py --runs 2`, `--ctx 8192`, greedy, S3.2), Benchmark SYCL Fase 3 (S3.1 — Prefill XMX/DPAS) — Intel Arc Pro B60

### Community 323 - "2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale"
Cohesion: 0.40
Nodes (4): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, Kernel su un thread, righe in cache (`kernel_throughput`, righe da 2048 valori)

### Community 324 - "NemoChonk su Vulkan — 2026-12-22"
Cohesion: 0.33
Nodes (5): Caricamento (B60, SYCL, page cache del modello svuotata), Correttezza, NemoChonk su Vulkan — 2026-12-22, Prestazioni, B60 (stesso test, 256 token di prompt, passata calda), RTX 3060 6 GB

### Community 325 - "2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s, A fix: the q8_1 quantization on the device, Checks, Device time per call, Model

### Community 326 - "vulkan-spike/src/main.rs"
Cohesion: 0.36
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 329 - "2026-12-19-vision-sycl.md"
Cohesion: 0.33
Nodes (4): f16 on the matrix engine (`RUSTICO_VIT_XMX=1`): not faster, off by default, f16 sul matrix engine (`RUSTICO_VIT_XMX=1`): non più veloce, spento di default, Torre di vision sulla Arc Pro B60 (SYCL, piano V1), 2026-12-19, Vision tower on the Arc Pro B60 (SYCL, plan V1), 2026-12-19

### Community 330 - "State"
Cohesion: 0.50
Nodes (4): State, Args, Name, Scan

### Community 331 - "2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s, Accuracy, Checks, Device time per call, Model

### Community 332 - "Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)"
Cohesion: 0.40
Nodes (4): 1. Decode e curva di verifica (`Qwen4-35B-A3B-B60-Q4_K`), 2. Server live (`scripts/stream_bench.py --runs 2`, `Qwen4-35B-A3B-AutoRound-Q4_0`, `--sycl 2`), 3. Diagnosi quantitativa (perché serve Fase 1), Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)

### Community 333 - "THIRD_PARTY.md - Codice e dati di terze parti"
Cohesion: 0.10
Nodes (32): DFlash 2 block drafter (8-token block per pass), ESIMD + DPAS (XMX) decode kernels, Fused hyper-connections (combine + RMSNorm), MoE block in 4 launches, rows packed per expert, Two-stage lm_head with on-device pick, D-050 F1: 8-token step 2.46x a decode, D-051 DFlash2 on CPU: 2.84 tokens per step, greedy identical, DQ-1 / D-046 drafter converter to GGUF (+24 more)

### Community 334 - "ADR-004 Second backend: Vulkan first, ROCm later"
Cohesion: 0.13
Nodes (15): ADR-003 Chunked Gated DeltaNet for prefill, dn_delta_chunked_16_64 kernel, ADR-004 Second backend: Vulkan first, ROCm later, Backend trait audit, ROCm/HIP option, Vulkan spike (wgpu WGSL Q8_0 matvec), qsa_flash sparse attention prefill on tensor cores, q4_0 KV and paged KV (+7 more)

### Community 335 - "2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s, Modello, Precisione, Tempo del dispositivo per chiamata, Verifiche

### Community 336 - "Hybrid MoE offloading (experts in RAM, hot experts in VRAM)"
Cohesion: 0.25
Nodes (8): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), llama.cpp / ggml (reference implementation), Prefill expert streaming to GPU with double buffering, rustico LLM inference engine, rustico-moe crate

### Community 337 - "NemoChonk su B60: prestazioni (F5), 2026-12-22"
Cohesion: 0.22
Nodes (8): Avvio a freddo, Contesto lungo (oltre i 2048 token dell'indexer), Costo di una chiamata con più token, Esperti residenti scelti in base all'uso, Esperti sulla CPU (kernel MXFP4 a quattro righe, AVX-512), Lettura del prompt: CPU e scheda insieme, MTP: decisione (F5f), NemoChonk su B60: prestazioni (F5), 2026-12-22

### Community 342 - "docs/budget-decode.md"
Cohesion: 0.29
Nodes (6): Re-evaluating D-013 with real UD-Q4_K_M header, Decode Speed Levers (expert cache, sparse attention, CPU kernels, hugepages), O9 Target (>= 40 tok/s decode @ 64k), Weights read per token: 378 MB experts + 1914 MB VRAM, Experts read per decode token ~378 MB, Memory budget by tensor role (routed experts 11.70 GiB)

### Community 343 - "graph.rs"
Cohesion: 0.19
Nodes (6): LayerState, Recurrent, Sparse, MtpState, MtpWs, Taps

### Community 344 - "2026-12-10-deltanet-chunked.it.md"
Cohesion: 0.32
Nodes (6): dn_conv(), 2026-12-10 — Gated DeltaNet a blocchi (ADR-003), 2026-12-10 — Gated DeltaNet a blocchi (ADR-003), ADR-003 chunked Gated DeltaNet, bench_block_ops_gpu, dn_delta_chunked_16_64 kernel

### Community 345 - "2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s"
Cohesion: 0.50
Nodes (4): 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s, Checks, Device time per call, Model

### Community 346 - "Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11"
Cohesion: 0.50
Nodes (3): Correttezza, Ottimizzazione: letture a 32 bit (stessa sessione), Vulkan su Arc Pro B60 — matvec per tipo e kernel base (M12) — 2026-12-11

### Community 348 - "2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192"
Cohesion: 0.40
Nodes (5): 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192, Changes, Checks, Results, Target

### Community 349 - "golden_sampler.rs"
Cohesion: 0.50
Nodes (3): LLAMACPP_BUILD, LLAMACPP_SRC, build.sh script

### Community 350 - "LayerState"
Cohesion: 0.50
Nodes (3): Kernel degli esperti, NemoChonk: kernel CPU degli esperti MXFP4 e piano di memoria (2026-12-22), Piano di memoria

### Community 351 - "ngram_build.rs"
Cohesion: 0.53
Nodes (4): Args, files_of(), run(), tokenizer_tag()

### Community 354 - "2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione"
Cohesion: 0.33
Nodes (6): 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione, Cosa è stato fatto, con la misura che lo ha giustificato, Dove va il tempo ora (decode SYCL, 25 ms/token), Non misurato / ancora aperto, Provato e scartato, Risultato

### Community 355 - "2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s"
Cohesion: 0.33
Nodes (6): 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s, Correttezza, Cosa è cambiato, Dove va il tempo ora (20.2 ms per token), Risultato, Speculative decoding: stesso output, bit per bit

### Community 356 - "NemoError"
Cohesion: 0.67
Nodes (3): NemoError, Shape, Vk

### Community 357 - "NemoChonk su CUDA — 2026-12-22"
Cohesion: 0.50
Nodes (3): Correttezza, NemoChonk su CUDA — 2026-12-22, Prestazioni

### Community 363 - "golden_sampler.rs"
Cohesion: 1.00
Nodes (3): logits(), p1(), sampler_matches_llama_cpp()

## Knowledge Gaps
- **648 isolated node(s):** `BLOCK_BYTES`, `TABLE`, `OFFSET`, `Gdp`, `Attention` (+643 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 2327 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **42 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GgmlType` connect `GgmlType` to `CudaBackend`, `M12 Backend Vulkan e stack Intel`, `rustico-cuda/src/backend.rs`, `GgufWriter`, `rustico-vulkan/src/nemochonk.rs`, `scheduler.rs`, `WeightError`, `BlockQ8K`, `GgufModel`, `MemPool`, `quantize.rs`, `rustico-vulkan/src/nemochonk.rs`, `rustico-quant/src/lib.rs`, `golden_blocks.rs`, `plan.rs`, `ModelConfig`, `quant.rs`, `NemoDevice`, `src/hw.rs`, `dequantize`, `kernels/experts.rs`, `Cmd`, `encode.rs`, `src/experts.rs`, `GgufHeader`, `inspect.rs`, `rustico-nemochonk/src/lib.rs`, `VisionConfig`, `bench_experts.rs`, `GgufFile`, `rustico-sycl/src/nemochonk.rs`, `ggml_round.rs`, `ngram.rs`, `CudaNemo`, `Matrix<'a>`, `docs/budget-decode.md`?**
  _High betweenness centrality (0.120) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `DeviceBuf` (e.g. with `read_f32()` and `upload_f32()`) actually correct?**
  _`DeviceBuf` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `BLOCK_BYTES`, `TABLE`, `OFFSET` to the rest of the system?**
  _648 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.052521008403361345 - nodes in this community are weakly interconnected._
- **Why does `M13 Backend SYCL per Intel Xe2` connect `M13 Backend SYCL per Intel Xe2` to `M12 Backend Vulkan e stack Intel`, `budget-decode.it.md`, `THIRD_PARTY.md - Codice e dati di terze parti`, `M16 Dashboard v2: log, playground interattivo, ispezione richieste`, `MILESTONES.md - Piano di sviluppo`, `PROGRESS.md - stato di avanzamento rustico`, `SYCL split-K matvec on B60 (2026-12-17)`?**
  _High betweenness centrality (0.115) - this node is a cross-community bridge._
- **Should `SyclBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.05742296918767507 - nodes in this community are weakly interconnected._
- **Why does `DeviceBuf` connect `DeviceBuf` to `RawCtx`, `SyclBackend`, `SyclDevice`, `rustico-sycl/src/lib.rs`, `is_stub`, `rustico-sycl/src/nemochonk.rs`, `tests/mqa.rs`, `rustico-sycl/src/vision.rs`, `QuantType`, `Rng`, `src/gdp.rs`, `prefill.rs`, `docs/budget-decode.md`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._