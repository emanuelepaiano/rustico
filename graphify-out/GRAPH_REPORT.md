# Graph Report - rustico  (2026-12-23)

## Corpus Check
- 538 files · ~951,596 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 137 file(s) not represented in the graph (top: .comp 71, .bin 43, .glsl 8)

## Summary
- 8802 nodes · 21121 edges · 372 communities (332 shown, 40 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 1335 edges (avg confidence: 0.83)
- Token cost: 614,234 input · 0 output

## Graph Freshness
- Built from commit: `f22eb28e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CudaBackend
- SyclBackend
- mount
- rustico-sycl/src/lib.rs
- Milestones & Bench Docs
- QsaDims
- M12 Backend Vulkan e stack Intel
- docs/GUIDA.md
- Device
- rsycl_rec
- DeviceBuf
- rustico-cuda/src/backend.rs
- Buf
- grammar.rs
- GGUF Values
- rustico
- scheduler.rs
- scheduler.rs
- rustico-server/src/lib.rs
- rustico-vulkan/src/device.rs
- rustico-vulkan/src/backend.rs
- GgmlType
- WeightError
- Backend
- router.rs
- tune.rs
- GgufModel
- rustico-sycl/src/lib.rs
- 2026-12-17-f1-verify.md
- pathbuf
- Rng
- rustico-vulkan/src/nemochonk.rs
- ADR-004-second-backend.it.md
- rustico-cuda/src/lib.rs
- rustico-quant/src/lib.rs
- backend_ops.rs
- reasoning.rs
- preprocess.rs
- Fake
- rustico-vulkan/src/nemochonk.rs
- gpu.rs
- plan.rs
- Scheduler Tests
- quant.rs
- src/hw.rs
- respond
- DeviceBuf
- backend_ops.rs
- logs.rs
- Split 1/2 tensor table (911 tensors)
- hardware.rs
- State
- scalar.rs
- rsycl_ctx
- blocks.cu
- is_stub
- Forward
- ModelControl
- kernels/experts.rs
- Cmd
- GraphError
- Guida pratica a rustico
- Guida pratica a rustico
- Piano prestazioni decode SYCL B60
- RawCtx
- 2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)
- router_tests.rs
- moe_dpas.cpp
- HostBuffer
- rustico
- rustico-cuda/tests/multi_seq.rs
- mmq.cu
- convert_dflash.rs
- GgufHeader
- Backend trait (no CUDA types outside rustico-cuda)
- golden_blocks.rs
- logs.rs
- DeltaNetDims
- EngramParams
- PROGRESS.md - stato di avanzamento rustico
- 2026-12-10-kv-64k.it.md
- rustico-sycl/src/vision.rs
- toolcalls.rs
- Voci in ordine di priorità
- expert-sim/src/main.rs
- json
- ChatTemplateError
- reference/nemochonk.rs
- Q6Part
- Result
- Tokenizer
- dequant.h
- dflash_tests.rs
- Result
- golden_nemochonk.rs
- threads.rs
- paged.rs
- monitor.rs
- SyclDevice
- rustico-cli/src/vision.rs
- chatopts.rs
- M16 Dashboard v2: log, playground interattivo, ispezione richieste
- Cmd
- src/engram.rs
- Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model
- rustico-nemochonk/src/lib.rs
- rustico-gguf/src/tests.rs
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
- ModelConfig
- ngram.rs
- 2026-12-11-speculative-ngram.it.md
- SYCL decode: graph probe, shared q8_1 input, direct logits download
- 2026-12-17-f1-verify.md
- advice.rs
- CudaNemo
- long_prefill.rs
- 2026-12-10-cpu-avx512.it.md
- docs/budget-decode.md
- Distribuzione accessi agli esperti e hit rate cache VRAM
- rustico-vulkan/tests/nemochonk.rs
- super
- 2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)
- M13 Backend SYCL per Intel Xe2
- rustico-server/src/lib.rs
- golden_full.rs
- preprocess.rs
- Session log (most recent on top)
- Tokenizer
- docs/bench/2026-12-10-kv-64k.md
- CachePolicy
- 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)
- 3. Da dove viene la velocità di B-Line
- arc
- arc
- tests/mqa.rs
- budget-decode.it.md
- docs/bench/2026-12-11-speculative-ngram.md
- Result
- 2026-12-16-sycl-vulkan-opt.it.md
- State
- inspect.rs
- disk.rs
- resident.rs
- BlockQ8K
- Buffer
- reference/dflash.rs
- Type
- Tokenizer
- moe_dpas.rs
- quantize.rs
- HcDims
- stop.rs
- Media
- dpas.cpp
- rustico-server/src/vision.rs
- steps
- golden.rs
- 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)
- rustico-cli/src/nemochonk.rs
- Arena
- instant
- steps
- ModelConfig
- golden_vk.rs
- NemoDevice
- expert-sim/src/main.rs
- Tokenizer
- act_dump.cpp
- 2026-12-11-cpu-experts-q4km.it.md
- QuantType
- NemoChonkConfig
- 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)
- qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)
- golden_gpu.rs
- golden_vk.rs
- vision.cpp
- Intel Arc Pro B60 (BMG G21, 24 GB)
- Modello target: Qwen4-35B-A3B — dump GGUF
- bench_experts.rs
- Piano prestazioni B60
- ThreadPool
- 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)
- 2026-12-09-cuda-backend.it.md
- Speculative decoding con drafter n-gram (M7, prima parte)
- 2026-12-10-kv-q4-paged.it.md
- rsycl.h
- iq_buffer.rs
- 2026-12-10-scheduler.it.md
- Decode roofline and verify cost on the B60 (F0 of the B-Line plan)
- Q40Part
- SYCL ahead-of-time compilation for the B60
- mmvq_shape
- Parser
- ValueType
- StDir
- 2026-12-16 — Decode workspace: what the pool costs per token
- .new
- golden.rs
- GUIDA.it.md
- rustico-cuda/tests/nemochonk.rs
- qsa_scores
- LayerState
- THIRD_PARTY.md - Codice e dati di terze parti
- VramPeak
- Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure)
- 2026-12-10-long-context.it.md
- 2026-12-18-c8-cuda-graphs.md
- src/mqa.rs
- .engram
- Answer
- environment
- ValueType
- VisionConfig
- src/dflash.rs
- VkDevice
- Harness golden (top-1 / KL vs llama.cpp, D-017)
- call
- Qwen4-35B-A3B model (qwen4exp)
- sys
- path
- Plan
- golden_sycl.rs
- 4. Fasi
- encode.rs
- Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL
- rustico-tokenizer/src/tests.rs
- Golden logits CPU reference vs llama.cpp
- 2026-12-19 — Greedy verification without downloading the logits (X2): +28% with n-gram speculation
- jobs
- PreprocessedImage
- 2026-12-09-memory-plan.it.md
- ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`
- docs/bench/2026-12-16-sycl-vulkan-opt.md
- 2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization)
- lm_head.cpp
- 2026-12-11-tune-coding-quick.it.md
- Baseline llama.cpp Qwen4-35B-A3B (2026-12-09)
- 2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity
- docs/bench/baseline-llamacpp.md
- NemoChonk: revisione delle prestazioni — 2026-12-22
- src/gdp.rs
- gemm.cpp
- CHANGELOG
- prefill.rs
- 2026-12-18 — F3, first round: where the decode time goes, and four ideas that do not pay
- llamacpp
- rustico-intel
- rustico-cuda/src/hwbench.rs
- services
- build.sh script
- vulkan-spike/src/main.rs
- Measured rustico CUDA state (decode, prefill, verify cost)
- Iq1mPart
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
- 2026-12-17-f1-iq4xs.it.md
- ref
- render_ref.cpp
- args
- x-rustico-common
- 2026-12-11-speculative-ngram.it.md
- Trace
- Qwen4-35B-A3B model (qwen4exp)
- with
- 2026-12-10-deltanet-chunked.it.md
- x-rustico-env
- package-release.sh
- NemoChonk sulla Arc Pro B60: primo forward completo (2026-12-22)
- Xenithium on the Arc Pro B60: reference for plan X0 (2026-12-19)
- Xenithium sulla Arc Pro B60: riferimento per la voce X0 del piano (2026-12-19)
- .from_gguf
- Fake
- release.yml
- CudaError
- ADR-004-second-backend.it.md
- synthetic
- src/mxfp4.rs
- Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video)
- golden.rs
- docs/bench/hw.md
- quote.rs
- release
- 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s
- ConfigError
- Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60
- Benchmark SYCL Fase 3 (S3.1 — Prefill XMX/DPAS) — Intel Arc Pro B60
- 2026-12-19-xmx-probe.md
- Weights read per token: 378 MB experts + 1914 MB VRAM
- NemoChonk su Vulkan — 2026-12-22
- 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente
- LayerState
- 2026-12-19-expert-cache-size-3060.md
- xmx-probe/README.md
- 2026-12-19-vision-sycl.md
- GSQ-RCO-IQ3_XXS quant (experts IQ1_M..IQ3_S, imatrix)
- Value
- Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)
- Reuse
- .partition_special
- CUDA: meno attese della GPU in decode — 2026-12-23
- 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192
- NemoChonk su B60: prestazioni (F5), 2026-12-22
- 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s
- 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s
- EncoderError
- ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`
- moe_dpas.rs
- Work
- mxfp4_experts.rs
- 2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s
- golden_sampler.rs
- LayerState
- snapshots.rs
- NemoChonk: speculazione n-gram — 2026-12-22
- 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione
- NemoChonk: esperti che non stanno tutti in RAM — 2026-12-23
- stop.rs
- NemoChonk su CUDA — 2026-12-22
- 2026-12-16-sycl-model-b60.it.md
- 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)
- Choice
- Matvec split-K SYCL sulla B60: decode 39.6 -> 47.2 tok/s
- Righe Engram in anticipo su Vulkan, e cosa cambia su CUDA da 12 GB in su (2026-12-23)
- 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s
- .drain
- Qwen4 su RTX 3060 12 GB — 2026-12-23
- Bozze lunghe dal testo della richiesta, e speculazione su Vulkan — 2026-12-23
- 2026-12-11-vulkan-model-b60.it.md
- Split 1/2 tensor table (911 tensors)
- LocalKind
- ConfigError
- State
- 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement
- 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s

## God Nodes (most connected - your core abstractions)
1. `DeviceBuf` - 171 edges
2. `GgmlType` - 168 edges
3. `PROGRESS.md - stato di avanzamento rustico` - 154 edges
4. `CudaBackend` - 135 edges
5. `DeviceBuf` - 121 edges
6. `WeightError` - 113 edges
7. `chk()` - 113 edges
8. `RawCtx` - 111 edges
9. `SyclBackend` - 95 edges
10. `GgufModel` - 88 edges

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
- 1-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/lib.rs`
- 1-file cycle: `crates/rustico-nemochonk/src/lib.rs -> crates/rustico-nemochonk/src/lib.rs`
- 1-file cycle: `crates/rustico-sycl/tests/gdp.rs -> crates/rustico-sycl/tests/gdp.rs`
- 1-file cycle: `crates/rustico-cpu/src/kernels/experts.rs -> crates/rustico-cpu/src/kernels/experts.rs`
- 1-file cycle: `crates/rustico-backend/src/host.rs -> crates/rustico-backend/src/host.rs`
- 1-file cycle: `crates/rustico-cli/src/bench.rs -> crates/rustico-cli/src/bench.rs`
- 1-file cycle: `crates/rustico-cpu/src/kernels/mxfp4.rs -> crates/rustico-cpu/src/kernels/mxfp4.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/pool.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/quant.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/vision.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/paged.rs -> crates/rustico-cuda/src/lib.rs`
- 2-file cycle: `crates/rustico-cuda/src/backend.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/backend.rs`
- 2-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/vision.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/mxfp4.rs -> crates/rustico-sycl/src/lib.rs`
- 2-file cycle: `crates/rustico-sycl/src/backend.rs -> crates/rustico-sycl/src/lib.rs -> crates/rustico-sycl/src/backend.rs`
- 2-file cycle: `crates/rustico-cuda/src/device.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/device.rs`
- 2-file cycle: `crates/rustico-cuda/src/experts.rs -> crates/rustico-cuda/src/lib.rs -> crates/rustico-cuda/src/experts.rs`
- 2-file cycle: `crates/rustico-vulkan/src/backend.rs -> crates/rustico-vulkan/src/lib.rs -> crates/rustico-vulkan/src/backend.rs`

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

## Communities (372 total, 40 thin omitted)

### Community 0 - "CudaBackend"
Cohesion: 0.05
Nodes (23): attend_names(), AttentionState, CudaBackend, DeltaNetState, EngramSnaps, EngramState, EngramWeights, GpuExpert (+15 more)

### Community 1 - "SyclBackend"
Cohesion: 0.05
Nodes (47): DeltaSnaps, DevMoe, Raw, W4Dpas, ENGRAM_CACHE, EngramSnaps, f32_bytes(), GEMM_MIN_TOKENS (+39 more)

### Community 2 - "mount"
Cohesion: 0.06
Nodes (99): connState(), go(), routes, mount(), chart(), hardware(), heat(), hist (+91 more)

### Community 3 - "rustico-sycl/src/lib.rs"
Cohesion: 0.04
Nodes (59): Call, Ctx, CTX, device_backend(), device_memory(), devices(), FLUSH_EVENTS, FREES (+51 more)

### Community 4 - "Milestones & Bench Docs"
Cohesion: 0.03
Nodes (128): GPU thermal throttling 1700 -> 900 MHz after ~45 s, Open issue: prefill 3.1x slower than llama.cpp at 64k, rustico_backend::Backend trait, rustico_moe::CachePolicy (LFU with decay), rustico_moe::CachePolicy (LFU con decadimento), rustico_tokenizer::chat::ChatTemplate (minijinja), rustico_cpu::CpuBackend, CpuExperts AVX2 expert FFN kernels (Q8_K activations) (+120 more)

### Community 5 - "QsaDims"
Cohesion: 0.09
Nodes (28): QsaDims, select_positions(), imrope_equals_neox_for_text_positions(), PARALLEL_MIN, rms_norm(), rms_norm_groups(), rms_norm_groups_per_head(), rms_norm_unit_rms() (+20 more)

### Community 6 - "M12 Backend Vulkan e stack Intel"
Cohesion: 0.12
Nodes (34): Args, at(), base64(), base64_and_byte_table(), Block, blocks(), by_update(), byte_chars() (+26 more)

### Community 7 - "docs/GUIDA.md"
Cohesion: 0.03
Nodes (80): AGENTS.md (agent instructions), Code style: Rust 2024, thiserror/anyhow, tracing, SAFETY comments, Do not: ML frameworks, Node build step, claim speedup without bench, Env vars: RUSTICO_MODELS, RUSTICO_LLAMACPP, CUDA_ARCHS, NVCC, RUSTICO_NVRTC, Git: feature branches from develop, Conventional Commits, no push without request, Kernel rules: CPU f32 reference, GGUF block layout, ggml porting attribution, End-of-session PROGRESS.md update (mandatory), Test and validation: golden vs llama.cpp, greedy speculative identical (+72 more)

### Community 8 - "Device"
Cohesion: 0.04
Nodes (16): Device, DeviceInfo, Event, scalar!, MappedHost, pinned_add(), pinned_bytes(), PINNED_NOW (+8 more)

### Community 9 - "rsycl_rec"
Cohesion: 0.10
Nodes (40): rsycl_rec(), rsycl_indexer_scores(), rsycl_mqa_attend(), bf16, DnWyNormGateK, DnWyPreK, DnWyScanK, DpasI8PrefillK (+32 more)

### Community 10 - "DeviceBuf"
Cohesion: 0.06
Nodes (28): Rope, Stream, add_assign_f32(), argmax_rows(), axpy_f32(), fill_f32(), get_rows(), grid_rows() (+20 more)

### Community 11 - "rustico-cuda/src/backend.rs"
Cohesion: 0.05
Nodes (35): ATTEND_SMEM, ATTEND_SPLIT, ATTEND_SPLIT_CHUNK, ATTEND_SPLIT_MAX_GROUP, ATTEND_SPLIT_MAX_HD, DeltaSnaps, dn_chunk_cfg(), DN_CHUNK_MIN (+27 more)

### Community 12 - "Buf"
Cohesion: 0.13
Nodes (8): AfterLayer, bytes_of(), NemoChonk<'m, D>, read_floats(), Route, State<B>, Trace, swap()

### Community 13 - "grammar.rs"
Cohesion: 0.05
Nodes (40): Allowed, CACHE_MASKS, Constraint, DEAD, Frame, Grammar, GrammarError, Schema (+32 more)

### Community 14 - "GGUF Values"
Cohesion: 0.13
Nodes (47): next_lookup_k(), a_grammar_keeps_the_generated_text_inside_it(), a_new_scheduler_takes_over_the_clients_of_the_old_one(), a_request_with_images_starts_fresh_and_leaves_no_state_behind(), block_drafting_needs_a_drafter(), block_drafts_keep_greedy_output_identical(), cancel_queued_running_and_dropped(), checkpoints_off_reads_the_prompt_again() (+39 more)

### Community 15 - "rustico"
Cohesion: 0.06
Nodes (31): CUDA_ARCHS, args, context, dockerfile, resources, HOME, RUSTICO_API_KEY, interval (+23 more)

### Community 16 - "scheduler.rs"
Cohesion: 0.12
Nodes (6): Result, VkAttnState, Other, VkBuf, VkDeltaState, VulkanBackend

### Community 17 - "scheduler.rs"
Cohesion: 0.04
Nodes (56): Active, CacheMetrics, Client, collect(), DraftSource, Block, Mtp, Ngram (+48 more)

### Community 18 - "rustico-server/src/lib.rs"
Cohesion: 0.08
Nodes (32): ApiError, AppState, auth(), cache_json(), cache_stats(), chat_completions(), completions(), config() (+24 more)

### Community 19 - "rustico-vulkan/src/device.rs"
Cohesion: 0.07
Nodes (22): VkBackendError, Host, Vk, coop_name(), CoopMatrixShape, cstr(), describe(), DeviceInfo (+14 more)

### Community 20 - "rustico-vulkan/src/backend.rs"
Cohesion: 0.10
Nodes (20): DeltaRule, DeltaSnap, ENGRAM_CACHE, gemm_ids_of(), gemm_of(), GpuMoe, ids_variant(), PipeCache (+12 more)

### Community 21 - "GgmlType"
Cohesion: 0.04
Nodes (45): GgmlType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+37 more)

### Community 22 - "WeightError"
Cohesion: 0.07
Nodes (15): CpuBackend, fits(), shape(), DeltaNetState, EngramState, Matrix<'a>, matvec_and_swiglu(), parallel_matvec_equals_serial() (+7 more)

### Community 23 - "Backend"
Cohesion: 0.06
Nodes (5): AttentionMark, Backend, EngramMark, MoeDims, Spec

### Community 24 - "router.rs"
Cohesion: 0.07
Nodes (19): AliasCfg, Candidate, error(), Health, LocalCfg, Router, RouterConfig, secs() (+11 more)

### Community 25 - "tune.rs"
Cohesion: 0.09
Nodes (40): a_candidate_must_beat_the_noise_to_be_adopted(), Args, Candidate, candidates(), candidates_keep_the_baseline_first_and_only_real_gains(), chrono_stamp(), cmdline(), code_text() (+32 more)

### Community 26 - "GgufModel"
Cohesion: 0.09
Nodes (36): DeviceReport, Heatmap, DeltaNetViews, EngramViews, HcMixViews, MoeViews, MtpViews, QsaViews (+28 more)

### Community 27 - "rustico-sycl/src/lib.rs"
Cohesion: 0.09
Nodes (25): NgramPersist, ambiguous_contexts_do_not_draft(), fnv(), full_candidate_lists_keep_the_frequent_ones(), key(), learns_continuations_and_drafts_the_longest_context(), MAGIC, MAX_CANDIDATES (+17 more)

### Community 28 - "2026-12-17-f1-verify.md"
Cohesion: 0.15
Nodes (14): Per-expert MoE prefill experiment (discarded), moe_sort counting sort of expert slots, 2026-12-17 — F1 chiusa: esperti letti una volta per esperto, soglia del GEMM a 192, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity, Modifiche, mmvq MV_SORTED expert slots grouped by expert, Obiettivo (+6 more)

### Community 29 - "pathbuf"
Cohesion: 0.12
Nodes (6): BATCH, open(), Args, files_of(), run(), tokenizer_tag()

### Community 30 - "Rng"
Cohesion: 0.17
Nodes (22): main(), main(), main(), main(), pick(), random_q8_0(), random_weights(), Rng (+14 more)

### Community 31 - "rustico-vulkan/src/nemochonk.rs"
Cohesion: 0.24
Nodes (6): check(), groups_of(), NemoBuf, Result, VulkanNemo, words()

### Community 32 - "ADR-004-second-backend.it.md"
Cohesion: 0.05
Nodes (39): RUSTICO_NVRTC runtime kernel compilation fallback, Backend trait (no CUDA types outside rustico-cuda), rustico-backend crate, rustico-cpu crate, rustico-cuda crate, rustico-gguf crate (GGUF parser, mmap), rustico-model crate, Cargo workspace crate layout (+31 more)

### Community 33 - "rustico-cuda/src/lib.rs"
Cohesion: 0.11
Nodes (15): AttentionWeights, ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, kerr(), u32a(), VIT_MAX_TOKENS, VitDType (+7 more)

### Community 34 - "rustico-quant/src/lib.rs"
Cohesion: 0.09
Nodes (40): quantize(), bf16_to_f32(), block_iq1_m(), block_iq1_s(), block_iq2_s(), block_iq2_xs(), block_iq2_xxs(), block_iq3_s() (+32 more)

### Community 35 - "backend_ops.rs"
Cohesion: 0.17
Nodes (31): attend(), bench_sparse_attention_decode(), bench_sparse_attention_with(), block_selection_matches_host(), both(), bytes(), close(), close_tol() (+23 more)

### Community 36 - "reasoning.rs"
Cohesion: 0.08
Nodes (28): budget_from(), ChatDefaults, DEFAULT_BUDGET_MESSAGE, effort_alias(), efforts_and_budgets(), mistral_effort(), mistral_tags_and_efforts(), MISTRAL_THINK (+20 more)

### Community 37 - "preprocess.rs"
Cohesion: 0.11
Nodes (36): a_call_in_the_thinking_ends_the_turn_as_a_call(), a_router_in_front_of_the_local_model_keeps_serving_it(), advice_endpoint_and_snapshot_agree_and_start_empty(), answer(), api_key_is_required_except_for_health(), budget_zero_and_enable_thinking_close_the_block_in_the_prompt(), byte_chars(), cache_stats_endpoint_reports_zero_tiers_when_off() (+28 more)

### Community 38 - "Fake"
Cohesion: 0.13
Nodes (4): Fake, FakeError, FakeState, next_cyclic()

### Community 39 - "rustico-vulkan/src/nemochonk.rs"
Cohesion: 0.13
Nodes (11): GEMM_MIN_TILES, GEMM_MIN_TOKENS, matvec_shader(), MAX_UPDATE, NemoChonkVk, NemoError, Shape, Vk (+3 more)

### Community 40 - "gpu.rs"
Cohesion: 0.13
Nodes (21): Args, run(), a_model_that_does_not_fit_is_refused_with_the_biggest_parts(), a_model_that_fits_or_an_unknown_device_is_accepted(), args(), check_device(), device_limit(), device_need() (+13 more)

### Community 41 - "plan.rs"
Cohesion: 0.11
Nodes (36): all_experts_in_vram(), ARENA_ALIGN, ARENA_CHUNK, ARENA_OWN_MIN, BUDGET, budget_errors_and_cap(), budgets_parse_auto_as_no_limit(), buffers() (+28 more)

### Community 42 - "Scheduler Tests"
Cohesion: 0.06
Nodes (30): Args, drive(), generate(), prepare(), PROMPT_BATCH, PROMPT_BATCH_VULKAN, Prompts, run() (+22 more)

### Community 43 - "quant.rs"
Cohesion: 0.08
Nodes (42): DeltaNetWeights, Kernels, Blas, dequant(), dequant_view(), has_mmq(), has_mmvq(), is_supported() (+34 more)

### Community 44 - "src/hw.rs"
Cohesion: 0.20
Nodes (16): a_sample_has_the_cpu_and_a_list_of_gpus(), cpu(), LAST, num(), nvidia(), read(), read_num(), read_str() (+8 more)

### Community 45 - "respond"
Cohesion: 0.10
Nodes (17): Timings, Usage, Kind, Chat, Completion, Piece, Done, Error (+9 more)

### Community 46 - "DeviceBuf"
Cohesion: 0.17
Nodes (8): ci(), f(), fm(), need(), SyclDevice, um(), chk(), DeviceBuf

### Community 47 - "backend_ops.rs"
Cohesion: 0.12
Nodes (13): a_new_scheduler_request_inherits_a_cancel(), cancel(), clip(), detail(), follow(), Guard, list(), Live (+5 more)

### Community 48 - "logs.rs"
Cohesion: 0.10
Nodes (17): FLAG_BYTES, SEGMENTS, global(), GLOBAL, Inner, install(), level_of(), levels_and_filters() (+9 more)

### Community 49 - "Split 1/2 tensor table (911 tensors)"
Cohesion: 0.24
Nodes (17): APP.md section 3 model spec, Layer layout from attention.recurrent_layers / compress_ratios metadata, Finding: layer layout from recurrent_layers metadata, Decision D-004 (Engram on NVMe), Gated DeltaNet linear attention (16 groups, 32 V heads, state 128), Engram = PLE per-layer embedding (n-gram hash table, injected at layer 1), Expert quant types per layer (IQ1_M..IQ3_S, Q4_K at MTP), GGUF dump of Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (2 splits) (+9 more)

### Community 50 - "hardware.rs"
Cohesion: 0.11
Nodes (29): an_explicit_tier_ignores_the_device(), auto_on_the_reference_laptop(), changes_for(), every_tier_leaves_room_per_sequence(), flags_typed_by_the_user_are_never_overridden(), GIB, Hardware, Auto (+21 more)

### Community 51 - "State"
Cohesion: 0.09
Nodes (3): ModelRunner<'_, 'm, B>, Checkpoint, State

### Community 52 - "scalar.rs"
Cohesion: 0.06
Nodes (64): argmax_before(), items(), rsycl_argmax_rows(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_conv_l2(), rsycl_dn_delta(), rsycl_dn_delta_norm_gate() (+56 more)

### Community 53 - "rsycl_ctx"
Cohesion: 0.05
Nodes (41): rsycl_ctx, dn_pf, dn_pf_cap, ev, exec, graph, keep_cols, keep_ready (+33 more)

### Community 54 - "blocks.cu"
Cohesion: 0.13
Nodes (21): att_stage(), bsum(), dn_l2_norm(), dn_norm_gated(), engram_gate(), fa_pack(), kv_at(), kv_f2h() (+13 more)

### Community 55 - "is_stub"
Cohesion: 0.26
Nodes (15): first_experts(), most_used_experts(), residents_go_where_the_uses_are(), argmax(), env(), expert_usage_and_call_cost(), key(), kl() (+7 more)

### Community 56 - "Forward"
Cohesion: 0.06
Nodes (7): State, ConfigError, Done, Forward, Load, Scheduler<F>, Slot<S, C>

### Community 57 - "ModelControl"
Cohesion: 0.11
Nodes (13): a_failed_load_is_reported_not_retried(), a_fixed_model_cannot_be_unloaded_and_quit_wakes_the_supervisor(), a_request_waits_for_the_load_and_the_supervisor_sees_it(), Inner, ModelControl, ModelState, Loaded, Loading (+5 more)

### Community 58 - "kernels/experts.rs"
Cohesion: 0.07
Nodes (32): calibrate(), prefill_threshold(), calibrate_threads(), CpuExperts, DN_TILE, ExpertError, Shape, Unsupported (+24 more)

### Community 59 - "Cmd"
Cohesion: 0.20
Nodes (22): implementation(), matvec_rows(), supported(), avx2_is_bit_identical_to_scalar(), avx512_is_bit_identical_to_scalar(), bit_identical(), block_bytes(), FF (+14 more)

### Community 60 - "GraphError"
Cohesion: 0.11
Nodes (10): GraphError, Backend, Usage, View, Model<'m, B>, Mtp, MtpState, MtpWs (+2 more)

### Community 61 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 62 - "Guida pratica a rustico"
Cohesion: 0.06
Nodes (31): 1. Requisiti, 2. Installazione, 2b. Installare e provare su un'altra macchina, 3. Il modello, 4.1 Una generazione da riga di comando, 4.2 Il server (consigliato per lo sviluppo), 4.3 Chiamare l'API, 4.4 Prove rapide di sviluppo (+23 more)

### Community 63 - "Piano prestazioni decode SYCL B60"
Cohesion: 0.10
Nodes (34): 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads, Async uploads via 8 MiB pinned staging ring (rsycl_upload_async), Device numbering: --sycl 0 = B60 OpenCL, --sycl 2 = B60 Level Zero, Device-timestamp profile of the decode, SYCL decode profile on B60 (2026-12-17), Hot kernel: experts IQ2_XXS at 31 GB/s, Hot kernel: output Q6_K 248320x2048 2.38 ms/token at 175 GB/s, Hot kernel: matvec Q8_0 260x8192 (hc down_inject) 4.30 ms/token at 42 GB/s (+26 more)

### Community 64 - "RawCtx"
Cohesion: 0.09
Nodes (65): ATTEND_SPLIT_TOKENS, rsycl_argmax_rows(), rsycl_copy(), rsycl_dn_conv(), rsycl_dn_conv_l2(), rsycl_dn_delta(), rsycl_dn_delta_norm_gate(), rsycl_dn_delta_norm_gate_prefill() (+57 more)

### Community 65 - "2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)"
Cohesion: 0.12
Nodes (6): softmax_f32(), block_max(), block_sum(), nc_mqa_softmax(), vit_attention(), vit_layernorm()

### Community 66 - "router_tests.rs"
Cohesion: 0.18
Nodes (21): standalone(), aliases_give_an_ordered_list_with_model_renaming(), all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds(), ask(), falls_back_on_503_429_and_refused_connections_without_the_client_noticing(), Mock, mock(), Mode (+13 more)

### Community 67 - "moe_dpas.cpp"
Cohesion: 0.08
Nodes (40): bf16, by_row_tier(), i8_group_accum(), launch_moe_dn(), launch_moe_gu(), MoeDpasDnK, MoeDpasGuK, MoeRoutePack (+32 more)

### Community 68 - "HostBuffer"
Cohesion: 0.13
Nodes (11): copy_or(), hw(), HostBuffer, Pages, Huge, Small, read_bandwidth(), read_bandwidth_range() (+3 more)

### Community 69 - "rustico"
Cohesion: 0.18
Nodes (11): resources, devices, reservations, command, deploy, image, ipc, ports (+3 more)

### Community 70 - "rustico-cuda/tests/multi_seq.rs"
Cohesion: 0.22
Nodes (12): argmax(), check(), forward_multi_matches_single(), forward_multi_matches_single_cpu(), max_diff(), multi_case(), Logits, All (+4 more)

### Community 71 - "mmq.cu"
Cohesion: 0.16
Nodes (25): __forceinline__(), grid4(), grid8(), h2f(), half_at(), ld16(), ld32(), mma_s8() (+17 more)

### Community 72 - "convert_dflash.rs"
Cohesion: 0.19
Nodes (23): a_folder_converts_to_a_gguf_with_the_same_values(), Args, config(), convert(), DflashConfig, Dir, folder(), int() (+15 more)

### Community 74 - "Backend trait (no CUDA types outside rustico-cuda)"
Cohesion: 0.06
Nodes (31): dn_delta(), ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative, Conseguenze, Contesto, Decisione, ADR-003 — Gated DeltaNet a blocchi per il prefill (CUDA), Alternative (+23 more)

### Community 75 - "golden_blocks.rs"
Cohesion: 0.19
Nodes (31): silu(), swiglu_ffn(), argmax(), batched_backend_equals_reference(), model(), same_bits(), Act, act_dir() (+23 more)

### Community 76 - "logs.rs"
Cohesion: 0.13
Nodes (17): Args, BATCH, chunk_nll(), run(), CHUNKS, CTX, LLAMA_CPU, LLAMA_CUDA (+9 more)

### Community 77 - "DeltaNetDims"
Cohesion: 0.15
Nodes (17): DeltaNetDims, conv_is_causal_with_state(), conv_step(), delta_rule_stores_and_recalls(), delta_step(), DeltaInputs, DeltaNetWeights, DeltaNetWeights<'a> (+9 more)

### Community 78 - "EngramParams"
Cohesion: 0.11
Nodes (20): EngramParams, hash_rows(), hash_rows_ahead(), merge_top_k(), merged_parts_give_the_row_top_k(), route(), route_picks_what_a_full_sort_would(), rows_ahead_are_the_rows_of_each_token_in_order() (+12 more)

### Community 79 - "PROGRESS.md - stato di avanzamento rustico"
Cohesion: 0.03
Nodes (121): Project documents: APP, MILESTONES, PROGRESS, ADR, bench, Vision usage: describe and image_url data URLs, UD-Q4_K_M quant, MILESTONES.md - Piano di sviluppo, Trait Backend (CpuBackend / CudaBackend), M8 Dashboard embedded: /metrics, /api/stats, heatmap esperti, Gated DeltaNet chunked per prefill (D-022), MILESTONES.md - piano di sviluppo rustico (+113 more)

### Community 80 - "2026-12-10-kv-64k.it.md"
Cohesion: 0.10
Nodes (18): 2026-12-10 — Attenzione sparsa in prefill su tensor core (`qsa_flash_*`), Correttezza, CudaOptions::flash_attention, flash_attention_matches test, qsa_flash_* FlashAttention-2 sparse prefill kernel, qsa_tile_blocks, Prestazioni, qsa_select (GPU top-k radix select) (+10 more)

### Community 81 - "rustico-sycl/src/vision.rs"
Cohesion: 0.11
Nodes (21): PHASE_NS, Pooled, rsycl_vit_add(), rsycl_vit_attention(), rsycl_vit_convert(), rsycl_vit_gelu(), rsycl_vit_layernorm(), rsycl_vit_linear() (+13 more)

### Community 82 - "toolcalls.rs"
Cohesion: 0.08
Nodes (26): a_call_cut_short_goes_back_with_what_it_had(), argument_text_without_parameter_blocks_passes_through(), arguments_that_are_no_object_are_kept_under_a_name(), arguments_to_json(), CALL1, CALL_CLOSE, CALL_OPEN, CLOSE (+18 more)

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
Cohesion: 0.10
Nodes (18): ChatTemplate, ChatTemplateError, Parse, Raised, Render, Error, float_repr_like_python(), generation_tags_become_noops() (+10 more)

### Community 87 - "reference/nemochonk.rs"
Cohesion: 0.13
Nodes (11): gdp_token(), GdpInputs, GdpWeights, indexer_scores(), LayerState, MIN_WEIGHT_SUM, mqa_attend(), NemoChonk (+3 more)

### Community 88 - "Q6Part"
Cohesion: 0.11
Nodes (19): q6_k_dotp(), q6_k_pre(), Q6Part, bq8, d, sc, uo, v (+11 more)

### Community 89 - "Result"
Cohesion: 0.18
Nodes (15): GgufError, ArrayTooDeep, BadMagic, BadMetadata, BadTensor, BadUtf8, BadValueType, BigEndian (+7 more)

### Community 90 - "Tokenizer"
Cohesion: 0.21
Nodes (4): Bpe, Symbol, TokenId, Tokenizer

### Community 91 - "dequant.h"
Cohesion: 0.14
Nodes (35): bitf(), block_bytes(), block_vals(), byteof(), f16(), grid4(), grid8(), half_to_float() (+27 more)

### Community 92 - "dflash_tests.rs"
Cohesion: 0.09
Nodes (36): top_k(), a_backend_device_matches_the_host_pass(), B, causal_rows_ignore_later_rows(), configs_the_arithmetic_does_not_cover_are_refused(), conv(), D, EPS (+28 more)

### Community 93 - "Result"
Cohesion: 0.16
Nodes (10): Image, Fatbin, Source, kernel_build(), KernelBuild, Fatbin, Nvrtc, Module (+2 more)

### Community 94 - "golden_nemochonk.rs"
Cohesion: 0.11
Nodes (18): set_threads(), metadata(), Rng, toy(), VOCAB, argmax(), compare(), golden_dir() (+10 more)

### Community 95 - "threads.rs"
Cohesion: 0.14
Nodes (25): dp4a(), f2h(), __forceinline__(), get_int_b2(), get_int_b4(), get_int_from_table_16(), h2f(), half_at() (+17 more)

### Community 96 - "paged.rs"
Cohesion: 0.20
Nodes (6): check(), page_size(), PagedRows, PagedStats, prop(), update()

### Community 97 - "monitor.rs"
Cohesion: 0.19
Nodes (15): advice(), host_memory(), host_memory_is_read_from_proc_text(), HostMemory, metrics(), parse_host_memory(), proc_kb(), raw_snapshot() (+7 more)

### Community 98 - "SyclDevice"
Cohesion: 0.19
Nodes (20): attend(), attention_matches_the_reference_and_a_token_alone_gives_the_same_bits(), floats(), HD, KPOOL, KVD, N_HEAD, N_KV (+12 more)

### Community 99 - "rustico-cli/src/vision.rs"
Cohesion: 0.12
Nodes (14): EmbedCache, EncodedImage, FileWeights, Gpu, gpu_matches_cpu(), ImageKey, ImageTower, img() (+6 more)

### Community 101 - "M16 Dashboard v2: log, playground interattivo, ispezione richieste"
Cohesion: 0.08
Nodes (28): ADR-006 — Dashboard v2: embedded files, log capture, request registry, Consequences, Decisions, ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste, Conseguenze, Decisioni, inflight::Registry and request capture/cancel, Stderr capture into log ring buffer (/api/logs) (+20 more)

### Community 102 - "Cmd"
Cohesion: 0.08
Nodes (22): Cli, Cmd, Bench, BenchExperts, ConvertDflash, ConvertNemochonk, Describe, Hw (+14 more)

### Community 103 - "src/engram.rs"
Cohesion: 0.20
Nodes (10): advise(), cache_returns_the_rows_and_evicts_with_clock(), EngramRows, EngramRows<'m>, EngramStats, hot_rows_and_warm_up(), MAX_TRACKED_ROWS, read_ahead() (+2 more)

### Community 104 - "Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model"
Cohesion: 0.10
Nodes (19): CpuBackend, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, 2026-12-09 — Harness golden dei logit: riferimento CPU contro llama.cpp, Golden logits harness (top-1, KL vs llama.cpp), tests/golden/logits/prompts corpus (7 prompts, 491 tokens), tools/logit-dump, 2026-12-09 — Perplexity su wikitext-2: riferimento CPU contro llama.cpp, APP.md sec.10 criterion (+-1% PPL vs llama.cpp) (+11 more)

### Community 105 - "rustico-nemochonk/src/lib.rs"
Cohesion: 0.13
Nodes (24): Attention, FeedForward, Gdp, Layer, Loader, Logits, All, Last (+16 more)

### Community 106 - "rustico-gguf/src/tests.rs"
Cohesion: 0.19
Nodes (18): parse_split_path(), split_path(), bad_alignment_rejected(), custom_alignment(), every_truncation_is_an_error_not_a_panic(), inconsistent_splits_rejected(), mmap_tensor_data(), open_by_first_split_and_explicit_files() (+10 more)

### Community 107 - "is_stub"
Cohesion: 0.25
Nodes (16): is_stub(), a_kept_input_gives_the_same_bits(), cases(), device_top_k_matches_the_host(), f16_bits(), integer_dot(), matvec_bandwidth(), matvec_ids_matches_the_reference_for_every_type() (+8 more)

### Community 108 - "profile.rs"
Cohesion: 0.14
Nodes (19): ALL, chat_has_no_disk_tier_and_agents_run_two_sequences(), coding_wants_long_contexts_and_big_persistent_prefix_caches(), every_profile_fits_the_reference_contexts(), flags(), flags_typed_by_the_user_are_never_overridden(), GIB, plan() (+11 more)

### Community 109 - "Sampler Ref Build"
Cohesion: 0.13
Nodes (15): ChatRequest, CompletionRequest, DetokenizeRequest, fields_map_to_params(), GenFields, GenParams, Prompt, Text (+7 more)

### Community 110 - "rustico-sycl/src/nemochonk.rs"
Cohesion: 0.08
Nodes (12): NemoChonkSycl, ptr(), ptr_mut(), quant(), rsycl_nc_add(), rsycl_nc_layer_norm(), rsycl_nc_relu_sqr(), rsycl_nc_stream_init() (+4 more)

### Community 111 - "ctx.h"
Cohesion: 0.05
Nodes (23): main(), state, buf, dir, seen, want, write_tensor(), json (+15 more)

### Community 112 - "nemochonk.cu"
Cohesion: 0.14
Nodes (29): warp_sum(), mmvq_impl(), mmvq_warp_rows(), dot4(), e2m1(), f16_round(), half_scale(), ldw() (+21 more)

### Community 113 - "2026-12-10-mmvq.it.md"
Cohesion: 0.13
Nodes (18): VRAM expert cache, Router logits wait (host sync), 2026-12-10 — Primo run del modello intero con il MoE ibrido, Conclusioni, Dove va il tempo (run 3, contatori di `CudaBackend::moe_profile`, ~53 ms per token), --expert-stats persisted expert statistics, Hybrid MoE (GPU expert cache + CPU missed experts), bench_quant_products micro-benchmark (+10 more)

### Community 114 - "RouterConfig"
Cohesion: 0.15
Nodes (13): BlockDrafter, C0 - Baseline measurement and verification cost, C1 - Larger prefill chunks and byte-sized upload ring, C4 - Cheap multi-token verification, C5 - MTP on CUDA with confidence threshold, C6 - DFlash2 drafter on CUDA, C8 - CUDA graphs for decode and verify windows (D-035), CPU expert pool (rustico_cpu::kernels::experts) (+5 more)

### Community 115 - "serve.rs"
Cohesion: 0.13
Nodes (24): apply_hardware(), apply_profile(), Args, device_memory(), disk_tag(), drop_file_cache(), engram_stats_file(), ENGRAM_STATS_ROWS (+16 more)

### Community 116 - "rsycl.cpp"
Cohesion: 0.04
Nodes (119): rsycl_matvec_ids(), byte_of(), bytes_ne0(), rsycl_ctx, dp4a(), g64hi(), g64lo(), gpus() (+111 more)

### Community 117 - "ModelConfig"
Cohesion: 0.19
Nodes (10): EngramConfig, HyperConnConfig, IndexerConfig, LayerKind, Recurrent, SparseAttention, ModelConfig, MoeConfig (+2 more)

### Community 118 - "ngram.rs"
Cohesion: 0.30
Nodes (19): bench_quant_products(), check_product(), cpu_dequant(), data(), dequant_matches_reference(), f16_bits(), f32_matvec_matches_its_arithmetic_bit_for_bit(), fixture() (+11 more)

### Community 119 - "2026-12-11-speculative-ngram.it.md"
Cohesion: 0.22
Nodes (9): Disco (L2) e slot, stessa macchina, Disco (L2) e slot, stessa macchina, KV disk cache L2 (--kv-disk-cache, zstd), Prefix cache L1 (RAM, --prefix-cache-ram), Prefix cache L1 (RAM) — `scripts/prefix_cache_check.py`, test prefix_cache_serves_shared_blocks, test rewind_matches_fresh_sequence, Slot save/restore (--slot-save-path) (+1 more)

### Community 120 - "SYCL decode: graph probe, shared q8_1 input, direct logits download"
Cohesion: 0.13
Nodes (21): SYCL device ordering: OpenCL vs Level Zero backends, 2026-12-17 — Decode SYCL sulla B60: dove va il tempo (timestamp del dispositivo), upload asincroni, Costi di lancio e trasferimento (micro-benchmark, B60 via Thunderbolt 3), Profilo con timestamp del dispositivo (rsycl_rec, rsycl_prof_tag/collect), Decode SYCL sulla B60: profilo con timestamp del dispositivo, upload asincroni, Profilo del decode con i timestamp del dispositivo, Prossimi passi (stime, da misurare), Risultato (+13 more)

### Community 121 - "2026-12-17-f1-verify.md"
Cohesion: 0.19
Nodes (11): 2026-12-17 — F1, step 1: multi-token matvec decodes each weight part once, Change, Checks, MvRaw (block pointer for types without decoded form), mmvq pre/dotp per-type interface (decode weight part once), Results, F1 target (8-token verify pass <= 2x decode, not reached: 2.46x), test integer_matvec_keeps_the_perplexity (+3 more)

### Community 122 - "advice.rs"
Cohesion: 0.21
Nodes (19): a_quiet_healthy_server_gets_no_advice(), Advice, advise(), GIB, ids(), Level, Info, Warn (+11 more)

### Community 123 - "CudaNemo"
Cohesion: 0.15
Nodes (5): check(), CudaNemo, MARGIN, NemoBuf, NemoChonkCuda

### Community 124 - "long_prefill.rs"
Cohesion: 0.12
Nodes (11): argmax(), BATCH, DEPTH, EVERY, long_prefill_logits(), TEXTS, argmax(), BATCH (+3 more)

### Community 125 - "2026-12-10-cpu-avx512.it.md"
Cohesion: 0.09
Nodes (22): 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, Esperti del modello, tutti mancati (`rustico bench-experts --layers 12 --skip 4 --pages mmap`), Implementazione, 2026-12-10 — Kernel CPU AVX-512 (VNNI) e IQ1_M vettoriale, rustico-cpu kernels/avx512.rs, rustico bench-experts command, avx2/avx512_is_bit_identical_to_scalar tests, Runtime dispatch AVX-512 / AVX2 / scalar (RUSTICO_NO_AVX512) (+14 more)

### Community 126 - "docs/budget-decode.md"
Cohesion: 0.21
Nodes (13): GdpDims, gdp_scratch_len(), GdpBuffers, Device, floats(), matches_the_cpu_reference_for_any_split_of_the_tokens(), model_dims(), time_of_a_model_layer() (+5 more)

### Community 127 - "Distribuzione accessi agli esperti e hit rate cache VRAM"
Cohesion: 0.08
Nodes (31): llama.cpp --n-cpu-moe (-ncmoe) layer-static expert placement, Concentrazione degli accessi (per layer, media sui 40 layer), Conclusioni, Corpus (116 774 token), Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09), Distribuzione accessi agli esperti e hit rate cache VRAM, tools/expert-sim (byte hit-rate simulator), tools/expert-trace (+23 more)

### Community 128 - "rustico-vulkan/tests/nemochonk.rs"
Cohesion: 0.24
Nodes (13): KEY_SPLIT_COUNT, KEY_SPLIT_NO, KEY_SPLIT_TENSORS, argmax(), device(), env(), key(), kl() (+5 more)

### Community 129 - "super"
Cohesion: 0.31
Nodes (10): bf16(), enabled(), f16_round(), f16_rounding_matches_exhaustive_neighbours(), f32_to_f16(), for_weight(), q8_0(), q8_blocks_are_exact_on_grid() (+2 more)

### Community 130 - "2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (11): rms_norm_f32(), 2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB), Decode A/B (`bench --pp 512 --tg 128 --depth 0,4096 --cpu-threads 6 --prefill-gpu-min-tokens 64`), 2026-12-18 — Kernel densi lenti del decode: decode +17–24%, stessi bit (RTX 3060 Laptop 6 GB), A/B del decode (`bench --pp 512 --tg 128 --depth 0,4096 --cpu-threads 6 --prefill-gpu-min-tokens 64`), Micro-benchmark (`bench_quant_products`, 1 token, µs), Secondo giro: cosa resta, e tre tentativi che non hanno reso, Stessi bit (+3 more)

### Community 131 - "M13 Backend SYCL per Intel Xe2"
Cohesion: 0.32
Nodes (5): R, checkpoint_bytes_round_trip(), LayerMark, Recurrent, Sparse

### Community 132 - "rustico-server/src/lib.rs"
Cohesion: 0.23
Nodes (17): aligned16(), dequant_impl(), __forceinline__(), gather_impl(), grid4(), grid8(), h2f(), half_at() (+9 more)

### Community 133 - "golden_full.rs"
Cohesion: 0.23
Nodes (6): argmax(), Dump, full_model_on_gpu_matches_llama_cpp(), kl(), load(), Stats

### Community 134 - "preprocess.rs"
Cohesion: 0.19
Nodes (17): bicubic(), cfg(), clip8(), decode(), flat_image_stays_flat_and_normalizes(), png_roundtrip_decodes(), PRECISION_BITS, PreprocessError (+9 more)

### Community 135 - "Session log (most recent on top)"
Cohesion: 0.05
Nodes (44): M6 RAM and disk cache, M7 Speculative decoding (n-gram + MTP), M7 exit: speedup >= 15% and O9 with MTP (not reached), N-gram drafter / cache, Prefix cache (hash chain, L1 RAM / L2 disk), Intel Arc Pro B60 (BMG G21, Thunderbolt), B-Line (fork Apache-2.0 di Xenithium, C++20/SYCL/ESIMD), B-Line F0: roofline del decode e costo della verifica (+36 more)

### Community 136 - "Tokenizer"
Cohesion: 0.07
Nodes (23): Bigram, EOG_TEXTS, K_MERGES, K_MODEL, K_PRE, K_TOKENS, K_TYPES, PreTokenizer (+15 more)

### Community 137 - "docs/bench/2026-12-10-kv-64k.md"
Cohesion: 0.07
Nodes (32): Decode @64k 39.97 tok/s (1.37x llama.cpp), Cache KV f16 / q8_0 (layout block_q8_0 GGUF), Prefill 3.1x piu lento di llama.cpp (SGEMM su dequant vs MMQ), Streaming esperti di prefill a gruppi di 16 con doppio buffer pinned, qsa_select (selezione top-k blocchi su GPU, radix select), qsa_select GPU radix top-k block selection, rustico bench (llama-bench style), Throttling termico GPU laptop (900 MHz) (+24 more)

### Community 138 - "CachePolicy"
Cohesion: 0.08
Nodes (19): Routed, Host, Vram, COPY_THREADS, ExpertCache, HostExperts, HostTensor, Slot (+11 more)

### Community 139 - "2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c)"
Cohesion: 0.39
Nodes (18): expert-sim, rustico-backend, rustico-cli, rustico-cpu, rustico-cuda, rustico-engine, rustico-gguf, rustico-kv (+10 more)

### Community 140 - "3. Da dove viene la velocità di B-Line"
Cohesion: 0.12
Nodes (16): 1. Che cos'è, 2. Numeri pubblicati sulla B60 (1 scheda) e confronto, 3.10 Serving, 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6), 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe, 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto, 3.4 Hyper-connections fuse, 3.5 lm_head a due stadi e scelta sul dispositivo (+8 more)

### Community 141 - "arc"
Cohesion: 0.24
Nodes (7): file(), index(), load(), assets!, mime(), mime_types(), reply()

### Community 142 - "arc"
Cohesion: 0.24
Nodes (9): base64(), embeddings(), inputs(), INSTRUCT, JUDGE, loaded(), MAX_ITEMS, MODEL_LOAD_WAIT (+1 more)

### Community 143 - "tests/mqa.rs"
Cohesion: 0.16
Nodes (13): top_cells(), DIM, floats(), HEADS, INDEX_DIM, INDEX_HEADS, Layer, matches_the_cpu_reference() (+5 more)

### Community 144 - "budget-decode.it.md"
Cohesion: 0.10
Nodes (20): 1. Pesi letti per token (quant locale GSQ-RCO-IQ3_XXS, layer 0–39), 2. Calibrazione su llama.cpp, 3. Proiezione per rustico @ 64k, 4. Conclusioni, 5. Aggiornamento: hit rate misurato (stesso giorno), 6. Rivalutazione di D-013 con i dati reali di UD-Q4_K_M, Budget del decode con le misure reali (2026-12-09), D-013 GSQ-RCO-IQ3_XXS chosen for speed (+12 more)

### Community 145 - "docs/bench/2026-12-11-speculative-ngram.md"
Cohesion: 0.18
Nodes (12): Gated DeltaNet linear attention (30 layers), MTP multi-token prediction layer, N-gram speculative decoding (context/dynamic/static), N-gram speculative (lookup) decoding, Speculative verify and rollback (KV truncation, recurrent states), Speculative verification and rollback of recurrent states, Online cost model (SpecCosts) keeps speculation off when it does not pay, MTP drafter acceptance 71-74% at k=1 (+4 more)

### Community 146 - "Result"
Cohesion: 0.51
Nodes (3): Missing, Meta, Result

### Community 147 - "2026-12-16-sycl-vulkan-opt.it.md"
Cohesion: 0.17
Nodes (13): Decision D-043: XMX joint_matrix rejected, RUSTICO_SYCL_PROFILE profiling, SYCL tiled GEMM (64x128, local memory, decode in groups of 8), GEMM_MIN_TOKENS 16 -> 192, GEMM_MIN_TOKENS 16 -> 192, 2026-12-17 — rustico against llama.cpp on the Arc Pro B60, 2026-12-17 — rustico contro llama.cpp sulla Arc Pro B60, KHR_coopmat / XMX cooperative matrices (+5 more)

### Community 148 - "State"
Cohesion: 0.13
Nodes (3): Runner<'_, D>, Checkpoint, State

### Community 149 - "inspect.rs"
Cohesion: 0.14
Nodes (19): clip(), collapse(), collapse_and_ranges(), fmt_dims(), GIB, md_cell(), MIB, NEMOCHONK_RESERVE (+11 more)

### Community 150 - "disk.rs"
Cohesion: 0.05
Nodes (48): archs(), compile(), find_nvcc(), inline_includes(), main(), block(), BlockFile, Counters (+40 more)

### Community 151 - "resident.rs"
Cohesion: 0.32
Nodes (10): CTX, errors(), layers(), mean(), model(), planned(), resident_experts_match_the_full_cache_inside_the_plan(), run() (+2 more)

### Community 152 - "BlockQ8K"
Cohesion: 0.07
Nodes (68): apply_signs(), available(), dot_fn(), gather64(), hsum(), iq1_m_avx2(), iq2_s_avx2(), iq2_xs_avx2() (+60 more)

### Community 153 - "Buffer"
Cohesion: 0.11
Nodes (4): VkDevice, Buffer, VkDevice, Pipeline

### Community 154 - "reference/dflash.rs"
Cohesion: 0.07
Nodes (24): berr(), Bufs, Context, ctx_of(), DFlash, DFlash<'a, D>, DFlash<'a, Host>, dot() (+16 more)

### Community 155 - "Type"
Cohesion: 0.11
Nodes (18): Type, BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+10 more)

### Community 156 - "Tokenizer"
Cohesion: 0.14
Nodes (13): 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Implementazione, 2026-12-10 — Batch multi-sequenza, priorità e limite della coda (scheduler M5 b, c), Correttezza, Forward::forward_batch, Model::forward_multi, forward_multi_matches_single test (+5 more)

### Community 157 - "moe_dpas.rs"
Cohesion: 0.13
Nodes (11): delta_net_lazy_replay_matches_sequential_bit_for_bit(), f32_bytes(), dpas_i8_bandwidth_b60(), dpas_i8_matches_cpu_and_is_bit_identical_across_m(), rel_err(), f32_bytes(), hc_dpas_fused_is_bit_identical_across_n_and_matches_cpu(), run() (+3 more)

### Community 158 - "quantize.rs"
Cohesion: 0.10
Nodes (40): Args, Arr, bf16_rounds_to_nearest_even(), checkpoint(), data_is_big(), encode_tensor(), export_mmproj(), gptq_becomes_q4_0_exactly() (+32 more)

### Community 159 - "HcDims"
Cohesion: 0.10
Nodes (26): HcDims, MtpDims, batched_ops_equal_reference(), view(), combine(), gated_mean(), HcMixWeights, HcMixWeights<'a> (+18 more)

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

### Community 165 - "golden.rs"
Cohesion: 0.38
Nodes (10): chat_template_fixture_is_the_model_template(), check_attributes(), check_encoding(), corpus(), golden_dir(), matches_llama_cpp(), parse_ids(), tekken_matches_llama_cpp() (+2 more)

### Community 166 - "2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C1: pezzi di prefill più grandi su CUDA (RTX 3060 Laptop 6 GB), Controlli, Modifica, Non fatto, `rustico bench --pp N --tg 0 --depth 0 --batch B --ctx 8192|16384` (+4 more)

### Community 167 - "rustico-cli/src/nemochonk.rs"
Cohesion: 0.13
Nodes (19): decode_usage(), encode_usage(), host_experts_for_ram(), load(), LoadOptions, MAX_CHUNK, max_draft(), MAX_DRAFT (+11 more)

### Community 168 - "Arena"
Cohesion: 0.16
Nodes (4): Arena, mtp_advance_long_prompt_matches_token_by_token(), T2, T3

### Community 169 - "instant"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C1b: the expert cache lends VRAM to big prefill passes (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C1b: la cache esperti presta VRAM ai grandi passi di prefill (RTX 3060 Laptop 6 GB), Controlli, Il problema lasciato da C1, Modifica, Non fatto (+4 more)

### Community 170 - "steps"
Cohesion: 0.14
Nodes (12): 2026-12-18 — C5: MTP with a confidence threshold on CUDA — no gain on 6 GB (RTX 3060 Laptop), Also in this step: golden CUDA, and a regression it led to, Change, Decision, Identity of the greedy text (AGENTS.md §6) — corrected on 2026-12-18 (`2026-12-18-calibration.md`), 2026-12-18 — C5: MTP con soglia di confidenza su CUDA — nessun guadagno sui 6 GB (RTX 3060 Laptop), Anche in questo passo: golden CUDA, e una regressione che ne è nata, Decisione (+4 more)

### Community 171 - "ModelConfig"
Cohesion: 0.09
Nodes (39): ExpertTensor, Out, activations(), activations_quantize_like_the_reference(), add_block(), block(), BLOCK, BLOCK_BYTES (+31 more)

### Community 172 - "golden_vk.rs"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C0: CUDA baseline and verify-pass cost (RTX 3060 Laptop 6 GB), Baseline (runs 2 and 3, tok/s), 2026-12-18 — C0: baseline CUDA e costo del passo di verifica (RTX 3060 Laptop 6 GB), Baseline (run 2 e 3, tok/s), Lettura, Non fatto / prossimo, Passo di verifica, testo vero, ms per passata (run 2 / run 3), Not done / next (+2 more)

### Community 174 - "expert-sim/src/main.rs"
Cohesion: 0.14
Nodes (8): DecayLfu, expert_bytes(), Lru, main(), Policy, run(), Static, Trace

### Community 175 - "Tokenizer"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C2: the CPU computes the uncached experts few prompt tokens use (RTX 3060 Laptop 6 GB), Change, Checks, 2026-12-18 — C2: la CPU calcola gli esperti non in cache usati da pochi token del prompt (RTX 3060 Laptop 6 GB), Controlli, Modifica, Non fatto, Risultati (pp tok/s, due ripetizioni) (+2 more)

### Community 176 - "act_dump.cpp"
Cohesion: 0.10
Nodes (22): Prefix, a_checkpoint_can_be_added_later(), block_key(), block_larger_than_budget_is_refused(), Cache, chain_keys(), chain_keys_match_insert_keys_and_depend_on_the_prefix(), CHAIN_SEED (+14 more)

### Community 177 - "2026-12-11-cpu-experts-q4km.it.md"
Cohesion: 0.09
Nodes (19): 2026-12-10 — K/V in RAM pinned (`--kv-offload`): 128k e 256k in 6 GB, Come funziona, Correttezza, K/V block cache in VRAM (kvc_plan, kvc_copy, CLOCK-like), kv_block_cache_matches_vram test, --kv-offload ram|vram|auto (mapped pinned host K/V), Micro-benchmark (`backend_ops::bench_sparse_attention_decode`), Piano di memoria (budget 6 GiB, `rustico inspect --kv-offload ram`) (+11 more)

### Community 178 - "QuantType"
Cohesion: 0.11
Nodes (18): gemm_ok(), QuantType, Bf16, F16, F32, Iq1M, Iq1S, Iq2S (+10 more)

### Community 179 - "NemoChonkConfig"
Cohesion: 0.11
Nodes (20): Ffn, Dense, None, Mixer, Attention, Gdp, NcLayer, NemoChonkConfig (+12 more)

### Community 180 - "2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C3: parte degli esperti mancanti sul PCIe nel decode — risultato negativo (RTX 3060 Laptop 6 GB), Cosa è stato provato, Decisione, Perché (non misurato a parte), Risultati (decode tok/s), Results (decode tok/s) (+2 more)

### Community 181 - "qwen4exp architecture (41 blocks, 256x8 MoE, embedding 2048)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — Start-up CPU calibration: what it decides, how it moves, and what it does to A/B runs (RTX 3060 Laptop 6 GB), Change and rules, Does the decision it takes matter?, How the measure moves, 2026-12-18 — Calibrazione CPU all'avvio: cosa decide, come si muove e cosa fa alle prove A/B (RTX 3060 Laptop 6 GB), Come si muove la misura, Cosa fa alle misure, La decisione che prende conta? (+2 more)

### Community 182 - "golden_gpu.rs"
Cohesion: 0.28
Nodes (15): argmax(), bench_block_ops_gpu(), bench_truncated_model_gpu(), checkpoint_case(), checkpoint_rewind_matches_fresh_sequence(), feed(), GPU, gpu_lock() (+7 more)

### Community 183 - "golden_vk.rs"
Cohesion: 0.35
Nodes (10): one(), argmax(), check(), going_back_into_a_verification_pass_matches_a_rerun(), LAYERS, model(), run(), sparse_selection_on_vulkan_matches_cpu() (+2 more)

### Community 184 - "vision.cpp"
Cohesion: 0.38
Nodes (12): items(), rsycl_vit_add(), rsycl_vit_attention(), rsycl_vit_convert(), rsycl_vit_gelu(), rsycl_vit_layernorm(), rsycl_vit_linear(), rsycl_vit_linear_xmx() (+4 more)

### Community 185 - "Intel Arc Pro B60 (BMG G21, 24 GB)"
Cohesion: 0.11
Nodes (16): Banda dei pesi (subgroup fissato a 32), Correttezza, Intel Arc Pro B60 (BMG G21, 24 GB), Banda dei pesi (subgroup fissato a 32), Correttezza, Vulkan shader matvec_q8_0.comp (32-lane subgroup, subgroupAdd), Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11, Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11 (+8 more)

### Community 186 - "Modello target: Qwen4-35B-A3B — dump GGUF"
Cohesion: 0.13
Nodes (15): Budget di questo quant (IQ3_XXS GSQ-RCO), Confronto con UD-Q4_K_M (header letto da Hugging Face, 2026-12-09), Dump: Engram (split 2/2), Dump: file principale (split 1/2), Metadata, Metadata, Modello target: Qwen4-35B-A3B — dump GGUF, Scoperte rispetto ad APP.md §3 (+7 more)

### Community 187 - "bench_experts.rs"
Cohesion: 0.19
Nodes (12): Args, check_copy(), copies_that_leave_no_margin_are_refused(), et(), Layer, RAM_MARGIN, Raw, rng() (+4 more)

### Community 188 - "Piano prestazioni B60"
Cohesion: 0.04
Nodes (84): Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), SYCL/oneAPI backend (rustico-sycl, icpx + FFI), ESIMD + DPAS (XMX) decode kernels, Fused hyper-connections (combine + RMSNorm), MoE block in 4 launches, rows packed per expert, Step graph on Level Zero (record_step_graph), Two-stage lm_head with on-device pick, D-050 F1: 8-token step 2.46x a decode (+76 more)

### Community 189 - "ThreadPool"
Cohesion: 0.15
Nodes (11): a_panic_beside_waits_for_the_workers(), Job, part(), parts_cover_the_range(), pin_to(), pin_to_cpu(), runs_every_thread_once_per_job(), Shared (+3 more)

### Community 190 - "2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)"
Cohesion: 0.20
Nodes (8): 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB), Decision, 2026-12-18 — C7: avvio a caldo della cache esperti da un profilo — nessun guadagno robusto (RTX 3060 Laptop 6 GB), Cosa è cambiato, Decisione, Misura, Measure, What changed

### Community 191 - "2026-12-09-cuda-backend.it.md"
Cohesion: 0.10
Nodes (19): 2026-12-09 — `CudaBackend`: blocchi su GPU e modello troncato full-GPU, Correttezza (stesso comando), CudaBackend, llama.cpp decode baseline 37.4 tok/s, Osservazioni, RTX 3060 Laptop 6 GB (sm_86), Tempo per op sui pesi reali, Velocità del modello troncato (4 layer + testa) (+11 more)

### Community 192 - "Speculative decoding con drafter n-gram (M7, prima parte)"
Cohesion: 0.18
Nodes (11): hc_concat(), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), Correttezza, Costo di verifica per lunghezza del batch (limite superiore per MTP), MTP implementato (`serve --spec mtp`), Perché non conviene su questa macchina, Speculative decoding con drafter n-gram (M7, prima parte) (+3 more)

### Community 193 - "2026-12-10-kv-q4-paged.it.md"
Cohesion: 0.13
Nodes (11): 2026-12-09 — Kernel CUDA di base (M3), rms_norm CUDA kernel, RoPE CUDA kernel, SwiGLU CUDA kernel, 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), hostio::Readback, Non fatto: CUDA graphs (+3 more)

### Community 194 - "rsycl.h"
Cohesion: 0.13
Nodes (15): rsycl_gdp(), silu(), softplus(), rsycl_nc_add(), rsycl_nc_layer_norm(), rsycl_nc_relu_sqr(), rsycl_nc_stream_init(), rsycl_nc_stream_read() (+7 more)

### Community 195 - "iq_buffer.rs"
Cohesion: 0.10
Nodes (18): IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, iq_tables(), KSIGNS (+10 more)

### Community 196 - "2026-12-10-scheduler.it.md"
Cohesion: 0.18
Nodes (9): 2026-12-10 — Scheduler e server: decode con più sequenze, 2026-12-10 — Scheduler e server: decode con più sequenze, rustico serve OpenAI endpoints (completions, SSE streaming, stop, cancel), Multi-sequence decode (--parallel, interleaved steps), prefill_gpu_min_tokens calibration fix (time_decode warm-up, threshold >= 2), `rustico run` (128 token), `rustico serve` (`--ctx 16384 --parallel 2`, curl), `rustico run` (128 token) (+1 more)

### Community 197 - "Decode roofline and verify cost on the B60 (F0 of the B-Line plan)"
Cohesion: 0.19
Nodes (18): 1. Decode roofline (OpenCL, depth 0, 64 tokens), 2026-12-17 — Decode roofline and verify cost on the B60 (F0 of the B-Line plan), 2. Cost of verifying k tokens, 3. Client-side speed, Checks, D-049: batching changed text on SYCL (rows sent to GEMM), fixed, Decode roofline: 2.286 GB weights/token, 213 GB/s (47% of peak), ~200 tok/s ceiling, DFlash2 drafter acceptance (2.6-5.4 tokens/step) (+10 more)

### Community 198 - "Q40Part"
Cohesion: 0.18
Nodes (9): 2026-12-19 — AutoRound W4A16 checkpoint as a GGUF (X1): Q4_0 experts, +1.6% perplexity, Decisions (DQ-X1, DQ-X2), 2026-12-19 — Checkpoint AutoRound W4A16 come GGUF (X1): esperti Q4_0, perplexity +1,6%, Decisioni (DQ-X1, DQ-X2), Qualità (`tests/model_compare.rs`: wikitext-2, 8 chunk da 512, 2040 token valutati, matvec intera, stessa tokenizzazione), Velocità (decode, `bench --pp 0 --tg 256`, alternato, 3 prove), Quality (`tests/model_compare.rs`: wikitext-2, 8 chunks of 512, 2040 scored tokens, integer matvec, same tokenization), Speed (decode, `bench --pp 0 --tg 256`, alternated, 3 runs) (+1 more)

### Community 199 - "SYCL ahead-of-time compilation for the B60"
Cohesion: 0.52
Nodes (7): 2026-12-17 — SYCL ahead-of-time compilation for the B60, SYCL ahead-of-time compilation for the B60, 2026-12-17 — Compilazione SYCL in anticipo (AOT) per la B60, Compilazione SYCL AOT per la B60, librsycl.so, RUSTICO_SYCL_TARGETS env var, SYCL AOT compilation (intel_gpu_bmg_g21,spir64)

### Community 200 - "mmvq_shape"
Cohesion: 0.12
Nodes (17): mmvq_shape(), q8_0_pre(), Q8Part, d, iqs, w, vec_dot_q8_0(), Cosa è cambiato (+9 more)

### Community 201 - "Parser"
Cohesion: 0.21
Nodes (11): byte_by_byte_pushes_give_one_call_and_no_content(), Event, Call, Content, merge(), mistral_calls_across_chunks(), parse(), Parser (+3 more)

### Community 202 - "ValueType"
Cohesion: 0.11
Nodes (14): ValueType, Array, Bool, F32, F64, I16, I32, I64 (+6 more)

### Community 203 - "StDir"
Cohesion: 0.31
Nodes (3): decode(), StDir, StTensor

### Community 204 - "2026-12-16 — Decode workspace: what the pool costs per token"
Cohesion: 0.22
Nodes (8): Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, Correttezza (GPU contro encoder CPU di riferimento), Encoder visivo su GPU (M15 voce 3) — 2026-12-11, test gpu_matches_cpu, GPU vision encoder (cuBLAS f32 SGEMM + vision.cu, mmproj BF16), Tempi, Tempi

### Community 205 - ".new"
Cohesion: 0.29
Nodes (5): LayerState, Attention, Gdp, Loader<'_, 'm, D>, Tensor

### Community 206 - "golden.rs"
Cohesion: 0.08
Nodes (18): Qwen4 Jinja Chat Template (golden fixture), render_content macro, render_reasoning macro, render_tool_calls macro, render_tools macro, Golden prompt: Italian prose, Golden prompt: English prose, Golden prompt: Rust code (argmax fn) (+10 more)

### Community 207 - "GUIDA.it.md"
Cohesion: 0.07
Nodes (35): Unreleased changes (Vulkan, reasoning, vision, profiles, tune), D-022 DeltaNet recurrence deferred chunked form, Gated DeltaNet chunked WY form (dn_delta_chunked), Chat template and reasoning controls, Online advice rules (/api/advice), rustico tune (planner candidates + measured A/B), Thermal throttling and power profile, Tuning levers on different hardware (+27 more)

### Community 208 - "rustico-cuda/tests/nemochonk.rs"
Cohesion: 0.24
Nodes (10): argmax(), device(), env(), key(), kl(), load(), long_context_matches_llama_cpp(), released_model_matches_llama_cpp() (+2 more)

### Community 209 - "qsa_scores"
Cohesion: 0.06
Nodes (49): block_scan(), kvc_copy(), kvc_plan(), qsa_attend_combine(), qsa_scores(), qsa_select(), qsa_tile_blocks(), sel_key() (+41 more)

### Community 210 - "LayerState"
Cohesion: 0.31
Nodes (5): LayerState, Recurrent, Sparse, Model<'a>, State

### Community 211 - "THIRD_PARTY.md - Codice e dati di terze parti"
Cohesion: 0.15
Nodes (21): DFlash 2 block drafter (8-token block per pass), D-051 DFlash2 on CPU: 2.84 tokens per step, greedy identical, DQ-1 / D-046 drafter converter to GGUF, F2 DFlash2 drafter (convert, feature tap, chain then tree), THIRD_PARTY.md - Codice e dati di terze parti, B-Line / Xenithium (Apache-2.0), rustico convert-dflash (safetensors → GGUF dflash2), CUDA mmvq.cu port of ggml mul_mat_vec_q (+13 more)

### Community 212 - "VramPeak"
Cohesion: 0.36
Nodes (9): ADR-006 Dashboard v2, API key auth (fetch-based SSE), Embedded UI assets (include_str, no bundler), inflight Registry and request capture, Slot telemetry and GPU sensors, stderr tee log capture and ring buffer, API key input and theme toggle, Dashboard HTML shell (+1 more)

### Community 213 - "Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure)"
Cohesion: 0.21
Nodes (32): Intel Arc Pro B60 24 GB (Thunderbolt 3 enclosure), Qwen4-35B-A3B GSQ-RCO-IQ3_XXS model, SYCL expert matvec with integer dot products for IQ types (55.1 -> 59.4 tok/s), IQ grids in local memory (tried, dropped), Matvec esperti SYCL a prodotti interi per i tipi IQ, test matvec_ids_matches_the_reference_for_every_type, rsycl_mmvq_ids (IDS form of mmvq, called by rsycl_matvec_ids), vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m (ported from rustico-cuda mmvq.cu) (+24 more)

### Community 214 - "2026-12-10-long-context.it.md"
Cohesion: 0.17
Nodes (10): rustico bench (llama-bench style), 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, 2026-12-10 — Contesti lunghi: needle-in-a-haystack, stress 64k, bench 4k–64k, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`), scripts/needle.py needle-in-a-haystack, `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`, rustico serve, Needle-in-a-haystack (`scripts/needle.py` contro `rustico serve`) (+2 more)

### Community 216 - "src/mqa.rs"
Cohesion: 0.43
Nodes (4): need(), rsycl_indexer_scores(), rsycl_mqa_attend(), SyclDevice

### Community 217 - ".engram"
Cohesion: 0.22
Nodes (4): EngramSnap, lock(), VkEngram, VkEngramState

### Community 218 - "Answer"
Cohesion: 0.53
Nodes (5): Answer, Out, Call, Content, Reasoning

### Community 219 - "environment"
Cohesion: 0.17
Nodes (17): NVIDIA_DRIVER_CAPABILITIES, NVIDIA_VISIBLE_DEVICES, ONEAPI_DEVICE_SELECTOR, RUSTICO_API_KEY, RUSTICO_CHAT_TEMPLATE, RUSTICO_CHAT_TEMPLATE_KWARGS, RUSTICO_CPU_SPIN_US, RUSTICO_MMPROJ (+9 more)

### Community 220 - "ValueType"
Cohesion: 0.06
Nodes (34): DEFAULT_ALIGNMENT, MAGIC, MAX_ARRAY_DEPTH, MAX_DIMS, Reader, Value, Array, Bool (+26 more)

### Community 221 - "VisionConfig"
Cohesion: 0.24
Nodes (15): attention(), Block, dot(), gelu(), InputPrep, interpolated_positions(), layer_norm(), linear() (+7 more)

### Community 222 - "src/dflash.rs"
Cohesion: 0.12
Nodes (17): ConfigError, Invalid, Tensor, UnsupportedArch, ARCH, DFlashConfig, DFlashLayerViews, DFlashViews (+9 more)

### Community 223 - "VkDevice"
Cohesion: 0.61
Nodes (7): argmax(), diffs(), forward_multi_matches_single(), lone(), M, max_diff(), together()

### Community 224 - "Harness golden (top-1 / KL vs llama.cpp, D-017)"
Cohesion: 0.24
Nodes (9): Per-row bit identity in multi-row kernels, Mandatory verifications per item (matvec tests, golden SYCL, clippy, speculative identity, bench), Harness golden (top-1 / KL vs llama.cpp, D-017), Greedy output identical with/without speculative, M2 Implementazione di riferimento su CPU, Prompt golden 04-chat (anno bisestile, reasoning low), Leap-year chat prompt with low reasoning effort and <think>, D-017 golden criteria (top-1 ≥ CUDA−2pt and ≥90%, KL ≤ 2× CUDA) (+1 more)

### Community 225 - "call"
Cohesion: 0.20
Nodes (19): a_call_at_the_end_of_the_thinking_counts(), a_json_object_between_the_markers_is_a_call(), a_missing_parameter_close_ends_with_the_call_marker(), a_value_may_quote_a_whole_call(), a_value_may_quote_the_call_syntax(), an_example_in_code_is_not_a_call(), call(), content() (+11 more)

### Community 226 - "Qwen4-35B-A3B model (qwen4exp)"
Cohesion: 0.14
Nodes (13): VRAM expert cache (fixed slabs, LFU with decay, persisted stats), Golden numerical validation vs llama.cpp (per block + end-to-end logits), Hybrid MoE offloading (experts in RAM, hot experts in VRAM), Hyper-connections (4-branch gated residual), Sparse attention indexer (top-2048 token blocks), llama.cpp / ggml (reference implementation), Prefill expert streaming to GPU with double buffering, Qwen4-35B-A3B model (qwen4exp) (+5 more)

### Community 228 - "path"
Cohesion: 0.20
Nodes (11): Dump, golden_dir(), kl(), KL_RATIO_MAX, load(), logits_match_llama_cpp_on_corpus(), save(), Stats (+3 more)

### Community 229 - "Plan"
Cohesion: 0.13
Nodes (9): Dynamic, Experts, Line, Place, Disk, Ram, Unused, Vram (+1 more)

### Community 230 - "golden_sycl.rs"
Cohesion: 0.28
Nodes (13): argmax(), check(), integer_matvec_keeps_the_perplexity(), LAYERS, layers(), model(), run(), SERIAL (+5 more)

### Community 231 - "4. Fasi"
Cohesion: 0.08
Nodes (24): 1. Dove sta la differenza (stato misurato di rustico contro Xenithium), 2. Che cosa fa Xenithium su questo modello (novità rispetto a `analisi-b-line.md`), 3. Decisioni da prendere (da registrare in PROGRESS.md prima di scrivere codice), 4. Fasi, 5. Ordine, dipendenze e rischi, 6. Prima voce da eseguire, 7.1 Dove sta il lavoro, 7.2 Fatto in questa sessione (misurato, con nota in `docs/bench/`) (+16 more)

### Community 232 - "encode.rs"
Cohesion: 0.25
Nodes (15): block_q4_0(), block_q4_k(), block_q5_k(), block_q6_k(), block_q8_0(), BlockFn, can_quantize(), f16() (+7 more)

### Community 233 - "Quant Quality: GSQ-RCO-IQ3_XXS vs UD-Q4_K_M vs UD-Q8_K_XL"
Cohesion: 0.13
Nodes (14): Golden Logits Harness Results, Golden Logits Harness (rustico ref vs llama.cpp CPU), KL Divergence / top-1 agreement metric, tools/logit-dump, Unstable Positions (model amplifies minimal differences), Perplexity on wikitext-2 Benchmark, Perplexity Evaluation (llama-perplexity method, wikitext-2), APP.md §10 criterion: ±1% from llama.cpp (+6 more)

### Community 234 - "rustico-tokenizer/src/tests.rs"
Cohesion: 0.42
Nodes (8): bpe_merges_by_rank(), pretokenizer_regex_cases(), s(), special_tokens(), strs(), toy(), unsupported_pre_tokenizer(), words()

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

### Community 239 - "2026-12-09-memory-plan.it.md"
Cohesion: 0.13
Nodes (12): golden_gpu test, 2026-12-09 — `rustico-cuda`: memory pool e trasferimenti, cuMemAllocAsync stream-ordered allocation, OutOfBudget error, rustico VRAM memory pool, 2026-12-09 — Piano di memoria (`rustico inspect --vram-budget`), Memory planner (inspect --vram-budget), Osservazioni (+4 more)

### Community 240 - "ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`"
Cohesion: 0.17
Nodes (10): ADR-007 — Tool calls: parsing the model's native syntax into OpenAI `tool_calls`, Consequences, Context, Decisions, ADR-007 — Tool calling: la sintassi nativa del modello diventa `tool_calls` OpenAI, Aggiornamento 2026-12-23, Conseguenze, Contesto (+2 more)

### Community 241 - "docs/bench/2026-12-16-sycl-vulkan-opt.md"
Cohesion: 0.12
Nodes (18): 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought, SYCL decode 25 ms/token breakdown: small Q8_0 matvecs 6.4 ms, SYCL matvec uses all 32 lanes per block, Not measured / still open, RUSTICO_SYCL_PROFILE / RUSTICO_VK_PROFILE per-kernel profiling, Result, SYCL on B60: pp512 468, tg128 39.7 tok/s, Tiled GEMM plus moe_sort per-expert GEMM (+10 more)

### Community 243 - "2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization)"
Cohesion: 0.17
Nodes (10): 2026-12-18 — Which quant types are fast on the B60 (for a B60-specific quantization), Estimate for a B60 quantization (not built), 2026-12-18 — Quali tipi di quantizzazione sono veloci sulla B60 (per una quantizzazione dedicata), I due modelli che abbiamo, decode per kernel (64 token, timestamp del dispositivo), Le altre varianti del repository ISTA-DASLab GSQ-RCO (tipi letti dai suoi file `tensor-allocation`; nulla scaricato), Matvec per tipo (micro-benchmark `matvec_bandwidth`, denso, Level Zero), Stima per una quantizzazione per la B60 (non costruita), Matvec per type (micro-benchmark `matvec_bandwidth`, dense, Level Zero) (+2 more)

### Community 244 - "lm_head.cpp"
Cohesion: 0.08
Nodes (29): bf16, launch_repack_w4(), launch_rescore_argmax(), launch_rescore_cands(), launch_w4_tilemax(), LmHeadW4DraftArgmaxK, LmHeadW4DraftArgmaxReduceK, LmHeadW4DraftCandsK (+21 more)

### Community 245 - "2026-12-11-tune-coding-quick.it.md"
Cohesion: 0.40
Nodes (3): 2026-12-11 — `rustico tune --profile coding --quick`, 2026-12-11 — `rustico tune --profile coding --quick`, rustico tune --profile coding --quick

### Community 246 - "Baseline llama.cpp Qwen4-35B-A3B (2026-12-09)"
Cohesion: 0.12
Nodes (17): Baseline di riferimento per rustico (quant IQ3_XXS, senza MTP), Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09), Comandi (prima passata), Configurazione, Baseline llama.cpp Qwen4-35B-A3B (2026-12-09), Esperti in VRAM (`-t 8`, contesto vuoto, tg128, `-r 3`), Baseline llama.cpp: >= 30 tok/s @ 64k (M4 exit criterion), Osservazioni (+9 more)

### Community 247 - "2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity"
Cohesion: 0.14
Nodes (12): 2026-12-17 — F2: DFlash 2 drafter on the CPU reference, acceptance and greedy identity, Command, Cost on the CPU reference (not the target of F2), 2026-12-17 — F2: drafter DFlash 2 sul riferimento CPU, accettazione e identità del greedy, Comando, Cosa gira, Costo sul riferimento CPU (non è l'obiettivo di F2), Risultati (+4 more)

### Community 248 - "docs/bench/baseline-llamacpp.md"
Cohesion: 0.04
Nodes (56): Levers for 40 tok/s on DDR4 (5.5), Decode time model t = G + ctx + sync + (1-hit)*W/BW, Expert VRAM cache with LFU decay policy, CudaBackend, Decode Bottlenecks (matvec 1/3 bandwidth, host syncs, Engram host gather, small launches), CudaBackend Benchmark (truncated model full-GPU), Per-op Timing (hc_mix, delta_net, sparse_attention, moe_ffn, engram), Truncated 4-layer Model (DeltaNet, Engram, sparse attention) (+48 more)

### Community 249 - "NemoChonk: revisione delle prestazioni — 2026-12-22"
Cohesion: 0.25
Nodes (7): Accodamento durante gli esperti su CPU, Correttezza dopo le modifiche, Dove andava il tempo, Modello vero, MTP: rimisurato con il kernel nuovo (F5i), NemoChonk: revisione delle prestazioni — 2026-12-22, Residenti scelti su tutti gli strati

### Community 250 - "src/gdp.rs"
Cohesion: 0.43
Nodes (5): Buffers, Dims, GdpBuffers, rsycl_gdp(), SyclDevice

### Community 251 - "gemm.cpp"
Cohesion: 0.62
Nodes (5): gemm_dispatch(), gemm_t(), rsycl_gemm(), rsycl_gemm_ids(), rsycl_moe_sort()

### Community 252 - "CHANGELOG"
Cohesion: 0.05
Nodes (42): [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, CHANGELOG, [0.1.0] — 2026-12-11, Aggiunto, Aggiunto, Changelog (+34 more)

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

### Community 257 - "rustico-cuda/src/hwbench.rs"
Cohesion: 0.36
Nodes (5): best(), device_summary(), DeviceSummary, transfer_bandwidth(), TransferReport

### Community 258 - "services"
Cohesion: 0.22
Nodes (8): volumes, name, volumes, services, llamacpp, rustico, volumes, rustico-models

### Community 260 - "vulkan-spike/src/main.rs"
Cohesion: 0.36
Nodes (5): f16_bits(), f16_to_f32(), main(), Rng, SHADER

### Community 261 - "Measured rustico CUDA state (decode, prefill, verify cost)"
Cohesion: 0.67
Nodes (3): Qwen4-35B-A3B IQ3_XXS model (with Engram n-gram shard), RTX 3060 Laptop 6 GB / RTX 3060 12 GB (seldon), Measured rustico CUDA state (decode, prefill, verify cost)

### Community 262 - "Iq1mPart"
Cohesion: 0.29
Nodes (7): Iq1mPart, delta, dh, g, qb, sc0, sc1

### Community 263 - "2026-12-16-decode-workspace.it.md"
Cohesion: 0.11
Nodes (16): 2026-12-10 — Sincronizzazioni del decode: router, upload piccoli, lanci, Dove va il tempo (nsys, 136 forward), Non fatto: CUDA graphs, Round trip di sincronizzazione (`readback_round_trip`, GPU scarica, 2000 prove), Upload piccoli via ring pinned (`hostio::UploadRing`), 2026-12-16 — Decode workspace: what the pool costs per token, Baseline today, 2026-12-16 — Workspace del decode: quanto costa il pool per token (+8 more)

### Community 265 - "steps"
Cohesion: 0.36
Nodes (9): steps, steps, GH_TOKEN, steps, env, name, run, uses (+1 more)

### Community 289 - "Model"
Cohesion: 0.10
Nodes (11): build(), open(), report(), ModelRunner, ModelRunner<'a, 'm, B>, Target, SchedulerStats, Moe (+3 more)

### Community 291 - "2026-12-17-f1-iq4xs.it.md"
Cohesion: 0.33
Nodes (6): 2026-12-17 — F1, passo 1: il matvec multi-token decodifica ogni parte dei pesi una volta, Modifica, MvRaw (block pointer for types without decoded form), mmvq pre/dotp per-type interface (decode weight part once), Risultati, Verifiche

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

### Community 296 - "2026-12-11-speculative-ngram.it.md"
Cohesion: 0.31
Nodes (8): Base path not bit-for-bit deterministic (experts GPU/CPU, sum order), Decision D-040: MTP cannot give speedup with CPU expert split, hc_concat backend op (CPU+CUDA), MTP drafter (serve --spec mtp, Model::load_mtp, mtp_advance, blk.40), n-gram drafter (--spec ngram), Speculative rollback (DeltaNet state copy + KV/Engram rewind), SpecCosts online cost model, test speculative_greedy_output_equals_sequential

### Community 297 - "Trace"
Cohesion: 0.29
Nodes (6): Trace, base, ids, k, n_layer, tmp

### Community 298 - "Qwen4-35B-A3B model (qwen4exp)"
Cohesion: 0.10
Nodes (14): split_qwen35(), split_tekken_num3(), split_covers_input(), byte_to_char_table(), Flags, .DEFINED, .LETTER, .MARK (+6 more)

### Community 299 - "with"
Cohesion: 0.29
Nodes (7): with, fetch-depth, merge-multiple, name, path, pattern, ref

### Community 300 - "2026-12-10-deltanet-chunked.it.md"
Cohesion: 0.32
Nodes (6): dn_conv(), 2026-12-10 — Gated DeltaNet a blocchi (ADR-003), 2026-12-10 — Gated DeltaNet a blocchi (ADR-003), ADR-003 chunked Gated DeltaNet, bench_block_ops_gpu, dn_delta_chunked_16_64 kernel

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

### Community 306 - ".from_gguf"
Cohesion: 0.33
Nodes (5): moe_combine(), 1. Wall time (`rustico bench --verify 1,2,3,4 --verify-reps 16`, `Logits::All` + full D2H), 2. Breakdown GPU puro (`RUSTICO_PROFILE_TG=1 RUSTICO_SYCL_PROFILE=1`, `device ms / 8` per pass), 3. Baseline server live (`develop` @ `737fecb`, `--sycl 0 --ctx 8192`), Baseline SYCL Speculazione v3 (`V0`) — Profilo `verify k=1..4` su Intel Arc Pro B60 (2026-12-20)

### Community 308 - "release.yml"
Cohesion: 0.33
Nodes (5): env, CUDA_ARCHS, name, permissions, contents

### Community 309 - "CudaError"
Cohesion: 0.13
Nodes (14): CudaError, Driver, Kernel, NoDevice, OutOfBudget, Size, driver(), launch_err() (+6 more)

### Community 310 - "ADR-004-second-backend.it.md"
Cohesion: 0.05
Nodes (39): ADR-001 — Stack: Rust + cudarc + kernel `.cu` propri, nessun framework ML nel percorso core, Alternative scartate, Conseguenze, Contesto, cudarc (CUDA driver bindings), Decisione, No ML framework (candle/burn/tch) in core path, Own GGUF parser on memmap2 (zero-copy) (+31 more)

### Community 311 - "synthetic"
Cohesion: 0.60
Nodes (3): main(), pixel(), synthetic()

### Community 313 - "Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video)"
Cohesion: 0.22
Nodes (8): Ordine e uscita, Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video), Stato di partenza verificato, Stato finale (2026-12-19), V1 — Encoder SYCL (priorità 1), V2 — Piano di memoria, V3 — Cache delle immagini, V4 — URL e video

### Community 314 - "golden.rs"
Cohesion: 0.20
Nodes (9): 1. Obiettivo e vincoli, 2. Cosa c'è nel GGUF, 3. Memoria, 4. Grafo (da `nemochonk.cpp`), 5. Tokenizer, 6. Fasi, 7. Rischi, Estensione del 2026-12-22: CUDA e Vulkan (+1 more)

### Community 315 - "docs/bench/hw.md"
Cohesion: 0.07
Nodes (31): Decode time estimate model (t_token = G + ctx + sync + (1-hit)W/BW), GSQ-RCO-IQ3_XXS reference quant, GSQ-RCO-IQ3_XXS reference quant, O9 decode >= 40 tok/s @ 64k, Objective O9: decode >= 40 tok/s @ 64k, Reference hardware RTX 3060 Laptop 6GB, 38GB DDR4-2933, Thermal throttling risk (up to -55% decode), UD-Q4_K_M quality quant (+23 more)

### Community 316 - "quote.rs"
Cohesion: 0.33
Nodes (8): BASE, CALLS, encode(), END, mark(), marks(), specials(), texts()

### Community 317 - "release"
Cohesion: 0.50
Nodes (4): release, if, needs, runs-on

### Community 318 - "2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q8_0 matvec with integer dot products and lanes per row by shape: decode 51.7 → 55.1 tok/s, Accuracy, Checks, Device time per call, Model

### Community 319 - "ConfigError"
Cohesion: 0.22
Nodes (8): ConfigError, Deepstack, Key, NotMmproj, Projector, reads_the_qwen4_mmproj(), VisionConfig, Preprocessor

### Community 320 - "Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60"
Cohesion: 0.25
Nodes (7): 1. Micro-benchmark kernel ESIMD XMX/DPAS su B60, 2. `rustico bench` (`AutoRound-Q4_0`, `--sycl 0`, `--pp 512 --tg 128 --verify 1,2,3,4,8`), 3. `scripts/stream_bench.py --runs 2` (client end-to-end, `--ctx 8192`, greedy), 4. Identità bit-per-bit verificata, Benchmark SYCL Fase 1 (S1.2 + S1.3 + S1.4) — Intel Arc Pro B60, `dpas_i8` (`12288 × 2048`, `Q5_K` → `RepackI8` VNNI, `tests/dpas.rs`), `moe_dpas` (`256 esperti, top-8, H=2048, I=512, SI=512`, `W4G128` + shared `RepackI8`, `tests/moe_dpas.rs`)

### Community 321 - "Benchmark SYCL Fase 3 (S3.1 — Prefill XMX/DPAS) — Intel Arc Pro B60"
Cohesion: 0.33
Nodes (5): 2. Micro-benchmark kernel prefill (`tests/prefill.rs` su B60), 3. Progressione end-to-end `rustico bench` (`AutoRound-Q4_0`, `--sycl 0`, `--ctx 4096`), 4. Breakdown per-kernel `pp 512` (`--batch 512`, `RUSTICO_SYCL_PROFILE=1`), 5. Validazione finale end-to-end (`stream_bench.py --runs 2`, `--ctx 8192`, greedy, S3.2), Benchmark SYCL Fase 3 (S3.1 — Prefill XMX/DPAS) — Intel Arc Pro B60

### Community 323 - "Weights read per token: 378 MB experts + 1914 MB VRAM"
Cohesion: 0.67
Nodes (3): Weights read per token: 378 MB experts + 1914 MB VRAM, Experts read per decode token ~378 MB, Memory budget by tensor role (routed experts 11.70 GiB)

### Community 324 - "NemoChonk su Vulkan — 2026-12-22"
Cohesion: 0.33
Nodes (5): Caricamento (B60, SYCL, page cache del modello svuotata), Correttezza, NemoChonk su Vulkan — 2026-12-22, Prestazioni, B60 (stesso test, 256 token di prompt, passata calda), RTX 3060 6 GB

### Community 325 - "2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente"
Cohesion: 0.33
Nodes (6): 1. Grafo del passo di decode: misurato, non adottato, 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente, 2. Una sola copia q8_1 dell'input di un blocco, 3. Copia dei logit, Modello, Verifiche

### Community 326 - "LayerState"
Cohesion: 0.50
Nodes (3): LayerState, Recurrent, Sparse

### Community 329 - "2026-12-19-vision-sycl.md"
Cohesion: 0.33
Nodes (4): f16 on the matrix engine (`RUSTICO_VIT_XMX=1`): not faster, off by default, f16 sul matrix engine (`RUSTICO_VIT_XMX=1`): non più veloce, spento di default, Torre di vision sulla Arc Pro B60 (SYCL, piano V1), 2026-12-19, Vision tower on the Arc Pro B60 (SYCL, plan V1), 2026-12-19

### Community 330 - "GSQ-RCO-IQ3_XXS quant (experts IQ1_M..IQ3_S, imatrix)"
Cohesion: 0.40
Nodes (6): docs/bench/hw.md RAM bandwidth measurement, Routed expert bytes per decode token (~378 MB; ~50 tok/s CPU ceiling), GSQ-RCO-IQ3_XXS quant (experts IQ1_M..IQ3_S, imatrix), imatrix calibration (632 entries, 1000 chunks), UD-Q4_K_M reference quant (unsloth), VRAM expert cache budget @64k context

### Community 331 - "Value"
Cohesion: 0.27
Nodes (9): declared(), delta_call(), inside_quoted_call(), Params, params_to_json(), split_args(), tool_calls(), tool_calls_json_shape() (+1 more)

### Community 332 - "Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)"
Cohesion: 0.40
Nodes (4): 1. Decode e curva di verifica (`Qwen4-35B-A3B-B60-Q4_K`), 2. Server live (`scripts/stream_bench.py --runs 2`, `Qwen4-35B-A3B-AutoRound-Q4_0`, `--sycl 2`), 3. Diagnosi quantitativa (perché serve Fase 1), Benchmark Fase 0 SYCL su Intel Arc Pro B60 (2026-12-19)

### Community 333 - "Reuse"
Cohesion: 0.40
Nodes (4): Reuse, Extend, Fresh, Rewind

### Community 334 - ".partition_special"
Cohesion: 0.60
Nodes (3): Fragment, Text, Token

### Community 335 - "CUDA: meno attese della GPU in decode — 2026-12-23"
Cohesion: 0.29
Nodes (6): Cosa resta, Cosa è cambiato, CUDA: meno attese della GPU in decode — 2026-12-23, Dove andava il tempo, Provato e scartato, Risultati

### Community 336 - "2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192"
Cohesion: 0.40
Nodes (5): 2026-12-17 — F1 closed: experts read once per expert, GEMM threshold at 192, Changes, Checks, Results, Target

### Community 337 - "NemoChonk su B60: prestazioni (F5), 2026-12-22"
Cohesion: 0.22
Nodes (8): Avvio a freddo, Contesto lungo (oltre i 2048 token dell'indexer), Costo di una chiamata con più token, Esperti residenti scelti in base all'uso, Esperti sulla CPU (kernel MXFP4 a quattro righe, AVX-512), Lettura del prompt: CPU e scheda insieme, MTP: decisione (F5f), NemoChonk su B60: prestazioni (F5), 2026-12-22

### Community 340 - "2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — SYCL Q4_K / Q5_K / IQ4_XS matvec with integer dot products: decode 59.4 → 65.3 tok/s, A fix: the q8_1 quantization on the device, Checks, Device time per call, Model

### Community 341 - "2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q8_0 SYCL a prodotti interi e lane per riga secondo la forma: decode 51,7 → 55,1 tok/s, Modello, Precisione, Tempo del dispositivo per chiamata, Verifiche

### Community 342 - "EncoderError"
Cohesion: 0.21
Nodes (7): GgufFile, EncoderError, Missing, Shape, Size, Type, load()

### Community 343 - "ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`"
Cohesion: 0.33
Nodes (7): hc_combine(), ADR-002 — Trait `Backend`: viste dei pesi comuni, op a livello di blocco, grafo in `rustico-model`, Alternative scartate, Conseguenze, Contesto, Decisione, Note di implementazione (2026-12-09)

### Community 344 - "moe_dpas.rs"
Cohesion: 0.36
Nodes (5): f32_bytes(), make_g128_q4_0(), moe_dpas_matches_cpu_and_is_bit_identical_across_n(), moe_dpas_qwen4_layer_bench_b60(), rel_err()

### Community 345 - "Work"
Cohesion: 0.50
Nodes (3): Work, Decode, Prefill

### Community 346 - "mxfp4_experts.rs"
Cohesion: 0.35
Nodes (7): mxfp4_scratch_bytes(), activations(), costs_of_a_layer_split_between_device_and_host(), experts_match_the_cpu_kernels(), floats(), mxfp4(), upload()

### Community 347 - "2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s"
Cohesion: 0.50
Nodes (4): 2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s, Modello, Tempo del dispositivo per chiamata, Verifiche

### Community 349 - "golden_sampler.rs"
Cohesion: 0.50
Nodes (3): LLAMACPP_BUILD, LLAMACPP_SRC, build.sh script

### Community 350 - "LayerState"
Cohesion: 0.50
Nodes (3): Kernel degli esperti, NemoChonk: kernel CPU degli esperti MXFP4 e piano di memoria (2026-12-22), Piano di memoria

### Community 351 - "snapshots.rs"
Cohesion: 0.49
Nodes (7): argmax_on_the_device_matches_the_host(), backend(), delta_net_replay_matches_sequential_bit_for_bit(), engram_capture_and_restore_matches_sequential(), f32_bytes(), Rng, truncate_attention_across_block_boundary()

### Community 352 - "NemoChonk: speculazione n-gram — 2026-12-22"
Cohesion: 0.33
Nodes (5): Aperto, Come funziona, Correttezza, NemoChonk: speculazione n-gram — 2026-12-22, Velocità, B60 SYCL (generazione, tok/s)

### Community 354 - "2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione"
Cohesion: 0.33
Nodes (6): 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione, Cosa è stato fatto, con la misura che lo ha giustificato, Dove va il tempo ora (decode SYCL, 25 ms/token), Non misurato / ancora aperto, Provato e scartato, Risultato

### Community 355 - "NemoChonk: esperti che non stanno tutti in RAM — 2026-12-23"
Cohesion: 0.29
Nodes (6): Causa, Disco (3 GiB a offset casuali, blocchi da 3,2 MiB), Limiti, Modifiche, NemoChonk: esperti che non stanno tutti in RAM — 2026-12-23, Risultati

### Community 356 - "stop.rs"
Cohesion: 0.36
Nodes (4): Released, released_text_never_contains_a_held_prefix_too_early(), run(), StopMatcher

### Community 357 - "NemoChonk su CUDA — 2026-12-22"
Cohesion: 0.50
Nodes (3): Correttezza, NemoChonk su CUDA — 2026-12-22, Prestazioni

### Community 359 - "2026-12-16-sycl-model-b60.it.md"
Cohesion: 0.14
Nodes (12): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11, 2026-12-16 — Modello intero su SYCL (Arc Pro B60): prima misura, ADR-005 Intel path threshold, Correttezza (+4 more)

### Community 361 - "2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line)"
Cohesion: 0.29
Nodes (7): 1. Roofline del decode (OpenCL, profondità 0, 64 token), 2026-12-17 — Roofline del decode e costo della verifica sulla B60 (F0 del piano B-Line), 2. Costo della verifica di k token, 3. Velocità vista dal client, Profilo di un passo da 8 token (OpenCL, 4 passi), Strumenti aggiunti, Verifiche

### Community 363 - "Choice"
Cohesion: 0.36
Nodes (8): Choice, choice(), Auto, Named, None, Required, opening(), tool_choice_shapes()

### Community 364 - "Matvec split-K SYCL sulla B60: decode 39.6 -> 47.2 tok/s"
Cohesion: 0.20
Nodes (12): Collo di bottiglia: matvec su matrici con poche righe (un sub-group per riga), 2026-12-17 — Matvec split-K SYCL sulla B60: decode 39.6 → 47.2 tok/s, Correttezza, Cosa è cambiato, Matvec split-K SYCL sulla B60: decode 39.6 -> 47.2 tok/s, Dove va il tempo ora (20.2 ms per token), lane_sum_nt<1> shared decoder (single-token and multi-token), Risultato (+4 more)

### Community 366 - "Righe Engram in anticipo su Vulkan, e cosa cambia su CUDA da 12 GB in su (2026-12-23)"
Cohesion: 0.29
Nodes (6): 1. Vulkan, 2. CUDA: avvio a freddo (RTX 3060 6 GB), 3. CUDA: piani di memoria oltre i 6 GB, 4. CUDA: tutti gli esperti in VRAM, 5. Da fare per i 12 GB, Righe Engram in anticipo su Vulkan, e cosa cambia su CUDA da 12 GB in su (2026-12-23)

### Community 367 - "2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s"
Cohesion: 0.50
Nodes (4): 2026-12-17 — SYCL expert matvec with integer dot products for the IQ types: decode 55.1 → 59.4 tok/s, Checks, Device time per call, Model

### Community 371 - "Qwen4 su RTX 3060 12 GB — 2026-12-23"
Cohesion: 0.33
Nodes (5): Correttezza, Qwen4 su RTX 3060 12 GB — 2026-12-23, Regolazioni, Risultati, Speculazione

### Community 373 - "Bozze lunghe dal testo della richiesta, e speculazione su Vulkan — 2026-12-23"
Cohesion: 0.50
Nodes (3): 1. Bozze dal testo della richiesta, 2. Vulkan, Bozze lunghe dal testo della richiesta, e speculazione su Vulkan — 2026-12-23

### Community 375 - "2026-12-11-vulkan-model-b60.it.md"
Cohesion: 0.20
Nodes (9): Correttezza, Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch), Esperimento MoE per esperto nel prefill (scartato), golden_vk test (4-layer truncated model vs CpuBackend), Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero), Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11, RUSTICO_VK_PROFILE / RUSTICO_VK_STATS profiling, Vulkan tiled GEMM gemm_<type> (64x64, fused dequant) (+1 more)

### Community 377 - "Split 1/2 tensor table (911 tensors)"
Cohesion: 0.13
Nodes (18): rustico-gguf parser, rustico inspect command, Gated DeltaNet tensors (attn_qkv_gate, ssm_a, ssm_beta_alpha, ssm_conv1d, ssm_dt, ssm_norm, ssm_out), Full attention tensors (attn_q/k/v/output, q/k norm) at layers 3,7,...,39,40, Hyper-connection tensors (hc_attn/ffn_norm, up, down_inject 8192x260), Indexer tensors (indexer.q_proj, k_proj, q_norm, k_norm), MTP block blk.40 nextn tensors (eh_proj, enorm, hnorm, hc_head_*), Output head tensors (output.weight Q6_K, output_hc_down/norm/up) (+10 more)

### Community 380 - "LocalKind"
Cohesion: 0.33
Nodes (6): LocalKind, Chat, Completion, Embeddings, None, Rerank

### Community 384 - "ConfigError"
Cohesion: 0.60
Nodes (3): ConfigError, Invalid, Parse

### Community 385 - "State"
Cohesion: 0.40
Nodes (5): State, Args, Marked, Name, Scan

### Community 386 - "2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement"
Cohesion: 0.40
Nodes (4): 2026-12-16 — Whole model on SYCL (Arc Pro B60): first measurement, Correctness, Reading, Speed

### Community 387 - "2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s"
Cohesion: 0.40
Nodes (5): 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s, Modello, Tempo del dispositivo per chiamata, Una correzione: la quantizzazione q8_1 sul dispositivo, Verifiche

## Knowledge Gaps
- **652 isolated node(s):** `Entry<P, C>`, `Slot<S, C>`, `Bf16`, `F16`, `F32` (+647 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 2426 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **40 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `M13 Backend SYCL per Intel Xe2` connect `Piano prestazioni B60` to `ADR-004-second-backend.it.md`, `Session log (most recent on top)`, `PROGRESS.md - stato di avanzamento rustico`, `budget-decode.it.md`, `docs/bench/2026-12-16-sycl-vulkan-opt.md`, `GUIDA.it.md`, `THIRD_PARTY.md - Codice e dati di terze parti`, `ADR-004-second-backend.it.md`, `Piano prestazioni decode SYCL B60`?**
  _High betweenness centrality (0.114) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `DeviceBuf` (e.g. with `read_f32()` and `upload_f32()`) actually correct?**
  _`DeviceBuf` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Entry<P, C>`, `Slot<S, C>`, `Bf16` to the rest of the system?**
  _652 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CudaBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.048118985126859144 - nodes in this community are weakly interconnected._
- **Why does `GgmlType` connect `GgmlType` to `CudaBackend`, `super`, `QsaDims`, `M12 Backend Vulkan e stack Intel`, `CachePolicy`, `rustico-cuda/src/backend.rs`, `rustico-vulkan/src/backend.rs`, `inspect.rs`, `WeightError`, `BlockQ8K`, `GgufModel`, `quantize.rs`, `HcDims`, `rustico-vulkan/src/nemochonk.rs`, `rustico-quant/src/lib.rs`, `rustico-vulkan/src/nemochonk.rs`, `gpu.rs`, `plan.rs`, `ModelConfig`, `quant.rs`, `NemoDevice`, `kernels/experts.rs`, `Cmd`, `bench_experts.rs`, `GgufHeader`, `EncoderError`, `ValueType`, `VisionConfig`, `src/engram.rs`, `encode.rs`, `rustico-nemochonk/src/lib.rs`, `rustico-sycl/src/nemochonk.rs`, `ngram.rs`, `CudaNemo`, `docs/budget-decode.md`?**
  _High betweenness centrality (0.102) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `DeviceBuf` (e.g. with `both()` and `down()`) actually correct?**
  _`DeviceBuf` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `SyclBackend` be split into smaller, more focused modules?**
  _Cohesion score 0.05290354330708662 - nodes in this community are weakly interconnected._