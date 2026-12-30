# MILESTONES.md — Piano di sviluppo di `rustico`

Legenda: `[ ]` da fare · `[~]` in corso · `[x]` fatto · `[-]` scartato (motivare in PROGRESS.md).
Ogni milestone ha un **criterio di uscita** (Definition of Done). Non si passa alla successiva
finché il criterio non è verificato e registrato in `PROGRESS.md`.

Ordine logico: prima **corretto**, poi **veloce**, poi **comodo**.

```
M0 Setup ─► M1 GGUF+Tokenizer ─► M2 CPU reference ─► M3 CUDA base ─► M4 MoE offload
                                                                         │
             M9 Router ◄─ M8 Dashboard ◄─ M7 Speculative ◄─ M6 Cache ◄─ M5 Engine+API+Long ctx
                │
                └─► M10 Docker & release ─► M11 Multi-backend prep ─► M12 Vulkan + Intel ─► M13 SYCL (Xe2)
```

---

## M0 — Setup, ricognizione e baseline
- [x] Installare Rust con `rustup` (stable 1.100.1); `cmake` già presente
- [x] Installare CUDA Toolkit (`nvcc`): CUDA 13.2 dal repo apt NVIDIA (`cuda-toolkit-13-2`), driver Pop 595 invariato
- [x] Inizializzare repo git, `.gitignore` (target/, modelli, cache)
- [x] Scegliere la licenza (`Apache-2.0` in `Cargo.toml`) e aggiungere il file `LICENSE`
- [x] Creare workspace Cargo con i crate vuoti di APP.md §4.1 (`cargo fmt`, `clippy -D warnings`, `test` verdi)
- [x] Script CI locale (`scripts/check.sh`, opzione `--cpu`)
- [x] Modello di riferimento presente in locale: GSQ-RCO-IQ3_XXS (2 split, MTP incluso) — D-013
- [ ] Scaricare un MoE piccolo per i test (e, opzionale, UD-Q4_K_M come quant di qualità) — UD-Q4_K_M e UD-Q8_K_XL scaricati (2026-12-09); manca il MoE piccolo
- [x] Verificare spazio e tipo di disco: modelli su `/mnt/data` (`nvme1n1`, 234 GB, 187 liberi); root su Micron 3400 NVMe
- [x] Compilare llama.cpp (versione con supporto `qwen4exp`) con CUDA come **riferimento** (golden output + benchmark) — `llama.cpp/build-cuda` @ 5c28615b8
- [x] Dump completo dei metadata e dell'elenco tensori del modello target → `docs/model-qwen4-35b-a3b.md` (quant locale GSQ-RCO-IQ3_XXS)
- [ ] (Opzionale) Ripetere il dump su UD-Q4_K_M se scaricato
- [ ] Studiare l'implementazione di riferimento (transformers `qwen4_moe`, llama.cpp `qwen4exp`) e documentare in `docs/arch-qwen4.md`: Engram (hashing, head, conv, gating), hyper-connections (4 rami, low-rank 256), indexer + sparse attention, mRoPE interleaved parziale, output gate, MTP multi-step
- [x] Verificare APP.md §3 contro i metadata GGUF (nomi tensori, tipi quant per tensore, dove sta Engram, MTP nel file principale o separato) — vedi tabella "Scoperte" in `docs/model-qwen4-35b-a3b.md`
- [x] Misurare distribuzione accessi esperti su un corpus (llama.cpp + `tools/expert-trace`, `tools/expert-sim`) → `docs/bench/expert-access.md`: LFU-decay 2.3 GiB → hit 78–84%
- [ ] Misurare distribuzione accessi Engram (righe per head, riuso) — con il riferimento CPU in M2
- [x] Misurare: banda PCIe H2D/D2H (pinned e pageable), banda RAM multi-thread con curva banda/n° thread, banda VRAM → `docs/bench/hw.md` (RAM ~19 GB/s, PCIe 6.3 GB/s, VRAM 314 GB/s)
- [ ] Confermare configurazione RAM asimmetrica (`dmidecode` Size/Locator)
- [ ] Indagare PCIe a 6.3 GB/s: test con IOMMU passthrough (`iommu=pt`) e profilo energetico Performance
- [ ] Verificare se il BIOS permette di portare la RAM a 3200 MT/s (moduli da 3200, configurati a 2933): +9% banda
- [~] Baseline llama.cpp: `llama-bench` con `--n-cpu-moe` / `-ot exps=CPU` a ctx 4k, 32k, 64k, con e senza MTP → `docs/bench/baseline-llamacpp.md` (GSQ-RCO-IQ3_XXS, protocollo termico: 30.1 tok/s @ 64k senza MTP; manca la misura con MTP)
- [x] Ricalcolare il budget per token di APP.md §10 con le misure reali e confermare/correggere il target O9 (40 tok/s @ 64k) — `docs/budget-decode.md`; O9 confermato sul quant GSQ-RCO-IQ3_XXS (D-013)
- [x] ADR-001: scelte di stack (cudarc + kernel .cu, niente candle/burn come dipendenza core)

**Uscita:** workspace compila, documento modello e baseline llama.cpp presenti.

## M1 — GGUF loader, quantizzazioni, tokenizer
- [x] Parser GGUF v2/v3 (header, KV metadata tipizzati, tensor info, allineamento) su `mmap` (+ writer in memoria per i test)
- [x] Accessor tipizzato per metadata per-architettura (`ModelConfig` da metadata, nessun hardcode) — `qwen4exp`, validazioni come llama.cpp, controllo forme dei tensori
- [x] `rustico inspect`: stampa metadata, tensori, dimensioni, stima memoria (per tipo, ruolo e pattern di layer)
- [x] Tipi blocco quantizzati: F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_XS, IQ4_NL, IQ3_XXS, IQ3_S, IQ2_XXS/XS/S, IQ1_S, IQ1_M (tutti i tipi dei quant GSQ-RCO e UD) — `rustico-quant`
- [x] Caricamento di più file GGUF (file split `-0000N-of-…` automatici o elenco esplicito con nomi qualsiasi) — `GgufModel`
- [ ] Caricamento di un file MTP separato (`mtp-*`, opzionale: nel quant di riferimento è già incluso)
- [x] Dequantizzazione di riferimento (scalare, f32) con test su vettori noti — fixture generate da ggml, identiche bit per bit; tutti i tensori del modello reale decodificati
- [x] Tokenizer BPE byte-level da `tokenizer.ggml.*` (vocab, merges, pre-tokenizer regex Qwen, special tokens) — `rustico-tokenizer`, `rustico tokenize`
- [x] Test tokenizer: encode/decode identici a llama.cpp (`llama-tokenize`) su corpus di test (unicode, codice, emoji) — 1590 testi, 0 differenze
- [x] Chat template da `tokenizer.chat_template` con `minijinja` (+ tools / reasoning toggle) — 432 casi identici al motore Jinja di llama.cpp

**Uscita:** `rustico inspect` funziona sul modello target; tokenizer 100% identico su corpus di test.

## M2 — Implementazione di riferimento su CPU (lenta ma corretta)
- [x] Blocchi: RMSNorm, mRoPE interleaved parziale (64/256 dim), SwiGLU FFN — `rustico_cpu::reference`, confrontati con le attivazioni di llama.cpp
- [x] Gated DeltaNet (16 head QK / 32 head V, conv 4, stato f32) con stato ricorrente — `reference::deltanet`, stadi identici a llama.cpp
- [x] Qwen Sparse Attention: GQA 16/2 head dim 256, output gate sigmoid, indexer (MQA 4/1, compress 4, top 2048 token) — `reference::qsa`, selezione identica a llama.cpp su 3177 token
- [x] Hyper-connections (gated residual a 4 rami, low-rank 256) — `reference::hc`, mixer e combine dei layer 0 e 3 e mixer finale confrontati con llama.cpp
- [x] Engram: hashing bigrammi/trigrammi, lookup tabella, conv e iniezione al layer 1 (0-based, D-015) — `reference::engram`, lookup identico a llama.cpp anche con reset su EOS
- [x] MoE: router top-8 su 256, normalizzazione pesi, shared expert — `reference::moe`, top-8 identico a llama.cpp su 3177 token
- [x] Layer MTP (forward singolo, usato in M7) — `reference::mtp`, confrontato con il contesto MTP di llama.cpp
- [x] Grafo del modello composto dai blocchi in base a `ModelConfig` — `reference::model`, top-1 identico a llama.cpp su p1 (KL da tarare con l'harness golden)
- [x] Sampler base (greedy, temperature, top-k, top-p, min-p, seed) — `rustico_engine::sampler`, estrazioni identiche a llama.cpp a parità di seed
- [x] `rustico run` su CPU: generazione coerente sul modello target — greedy identico a llama.cpp (16 token su p1, 40 su un prompt chat); ~0.6 tok/s con 16 thread
- [x] Harness golden: dump logit da llama.cpp, confronto top-1 / KL → `tests/golden/logits` — 491 token, top-1 94.1% (llama.cpp CUDA vs CPU: 94.7%), soglie relative (D-017)
- [x] Perplexity su wikitext-2 (subset) vs llama.cpp — `rustico perplexity`; 512×4: 5.6346 vs 5.6537 (−0.34%; llama.cpp CUDA +0.36%)
- [x] Qualità dei quant: KL e perplexity di GSQ-RCO-IQ3_XXS e UD-Q4_K_M rispetto a Q8_0 (decide la conferma di D-013) — base UD-Q8_K_XL; PPL +1.85% / +0.31%, KL 0.152 / 0.048 (`docs/bench/2026-12-09-quant-quality.md`)

**Uscita:** criteri numerici di APP.md §10 rispettati in modalità CPU.

## M3 — Backend CUDA di base
- [x] Trait `Backend` + implementazione CPU che lo soddisfa (refactor di M2) — disegno in `docs/adr/ADR-002-backend-trait.md`
  - [x] Viste dei pesi (`QTensor`) e dimensioni dei blocchi in `rustico-backend`; caricatori per nome in `rustico-model`; riferimento CPU sulle viste comuni (golden invariati)
  - [x] Trait `Backend` (buffer, stati, op di blocco) + `CpuBackend` sopra il riferimento
  - [x] Grafo di produzione `rustico_model::qwen4exp` generico su `B: Backend`, identico al riferimento; `rustico run`/`perplexity` lo usano
- [x] `rustico-cuda`: device init, stream, eventi, memory pool (caching allocator), pinned host buffer — pool con budget VRAM (`docs/bench/2026-12-09-cuda-pool.md`)
- [x] `build.rs`: compilazione `.cu` → PTX/cubin con `CUDA_ARCHS`, fallback NVRTC opzionale — fatbin per arch + PTX della più nuova; NVRTC se manca nvcc o con `RUSTICO_NVRTC=1`
- [x] Kernel: RMSNorm, RoPE, softmax, SwiGLU, add/residual, embedding gather — errore ≤ 2e-7 vs riferimento; `docs/bench/2026-12-09-cuda-basic-kernels.md` (gather per ora f32/f16/bf16; tipi quantizzati con i kernel di dequant)
- [x] Matvec quantizzato (decode) per Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS (porting ggml mmvq) — tutti i tipi del modello (17), dequant per sotto-blocco bit-esatta vs fixture, prodotto f32 (non dp4a: D-020); `docs/bench/2026-12-09-cuda-quant-matvec.md`
- [x] Matmul quantizzato per prefill (mmq porting o dequant→cuBLAS come primo passo) — dequant a tile f32 + cuBLAS SGEMM oltre 16 token (~4 TFLOP/s)
- [x] Attention decode e prefill (prima versione semplice, poi flash in M5) — un blocco per (testa, token), logit in shared memory (le celle QSA sono ≤ top_k + kpool − 1)
- [x] Kernel Gated DeltaNet (chunked per prefill, ricorrente per decode) — conv, L2 norm, gate/β, ricorrenza (stato in registri per tutto il batch), norm gated; la forma chunked è rimandata (D-022)
- [x] Kernel indexer (score sulle chiavi compresse + top-k blocchi) e sparse attention su blocchi selezionati — pooling, score dei blocchi su GPU, top-k sull'host (D-021), denso finché tutti i blocchi visibili sono tenuti
- [x] Kernel fusi hyper-connections + RMSNorm + residual — `hc_post_down`, `hc_gated_mean`, `hc_combine` (residual con 2σ(inject)) + RMSNorm per stream
- [x] Test di ogni kernel vs riferimento CPU (tolleranze documentate) — `tests/{basic_kernels,quant_kernels,backend_ops}.rs`: ogni op di `CudaBackend` contro `CpuBackend`, errore ≤ 8e-7 (soglia 1e-5)
- [x] Modello denso piccolo interamente su GPU end-to-end + golden test — modello reale troncato a 4 layer (D-019), 52 righe di logit con top-1 identico, errore 1.5e-6; `docs/bench/2026-12-09-cuda-backend.md`

**Uscita:** modello piccolo full-GPU corretto; kernel testati; nessun tipo CUDA fuori dal crate.

## M4 — MoE offloading ibrido (CPU RAM + VRAM)
- [x] Planner di placement: dato `--vram-budget`, decide residenti, cache esperti, KV — `rustico_moe::plan`, `rustico inspect --vram-budget … --ctx …`; validato sulla VRAM misurata (pesi esatti, dinamico +10%) `docs/bench/2026-12-09-memory-plan.md`
- [x] Arena unica per i pesi residenti in VRAM (prima ogni tensore era arrotondato a 2 MiB dal pool: ~0.5 GiB persi) e token embedding in RAM — `WeightArena`, `Backend::prepare_embedding`; cache esperti pianificata 1.86 → 2.29 GiB (gli esperti escono dalla VRAM con il MoE ibrido)
- [x] Esperti in RAM (mmap) + staging pinned; opzione `mlock` — `HostBytes`, staging pinned a 4 buffer per gli upload in cache
- [x] Kernel CPU ottimizzati: matvec quantizzato AVX2 sui blocchi GGUF con prefetch software, thread pool pinnato — `rustico_cpu::kernels` (Q8_K, 7 tipi, AVX2 bit-identico allo scalare), `threads::ThreadPool`, `CpuExperts`; **obiettivo 80% non raggiunto: ~50% della banda (9–10 GB/s), limite di calcolo** come llama.cpp (`docs/bench/2026-12-10-cpu-experts.md`)
- [x] Esperti in memoria anonima con hugepages (THP/hugetlbfs) copiati all'avvio; confronto con mmap 4 KB — `HostBytes`/`HostOptions`; nessuna differenza misurabile (kernel limitato dal calcolo): default mmap
- [x] Calibrazione n° thread CPU (core fisici che saturano la banda) — `calibrate_threads` (meno thread entro il 5% del migliore); misurato: 7–8 core fisici, hyperthread peggiorano
- [x] Decode: router su GPU → split esperti cached(GPU) / cold(CPU) in parallelo → merge — `moe_ffn` ibrido; op esatta (3e-7 contro il riferimento con arrotondamento ggml), golden 4 layer ok, modello intero 18.8 tok/s (`docs/bench/2026-12-10-hybrid-moe.md`)
- [x] Cache esperti in VRAM: slab per layer, LFU con decadimento, upload asincrono su stream dedicato — `rustico_moe::CachePolicy` + slot per layer (un buffer del pool per matrice, < 1 MiB: nessuno spreco), stesso numero di slot per layer dal piano
- [x] Persistenza statistiche di frequenza esperti e warm-up all'avvio — `--expert-stats FILE`; hit rate 56.6% a freddo → 87.5% con warm-up
- [x] Prefill: streaming esperti layer-per-layer su GPU con double buffering — gruppi di 16 esperti, 2 staging pinned sullo stream di upload, copia RAM → pinned su 4 thread; il piano conta i gruppi in streaming (`docs/bench/2026-12-10-kv-64k.md`)
- [x] Auto-calibrazione soglie (CPU vs upload, `prefill_gpu_min_tokens`) all'avvio — `rustico_moe::prefill_gpu_threshold` da tempo CPU per coppia esperto-token (pagine scaldate prima) e banda PCIe pinned misurata; 43 token sulla macchina di riferimento
- [x] Prefetch esperti layer successivo (sperimentale, dietro flag) — `--prefetch-experts N`: router del layer successivo sull'input corrente, upload in anticipo; test ibrido ok, beneficio non misurato (default 0)
- [x] Matvec GPU a banda piena: porting di ggml mmvq (attivazioni q8_1 + `dp4a`) per gli 11 tipi del modello, esperti raggruppati per layer, niente eventi cudarc per uso — decode 18.8 → 34.2 tok/s a ctx 4096 (`docs/bench/2026-12-10-mmvq.md`)
- [x] Cache KV quantizzata f16 / q8_0 (layout GGUF), allocata una volta per il contesto pianificato; `--cache-type-k/v` (default q8_0 come la baseline)
- [x] Attenzione sparsa su GPU a 64k: selezione top-k dei blocchi su GPU (`qsa_select`), attenzione divisa sulle celle per testa KV con riquadri in shared memory + combine — decode a 16k 16.1 → 33.5 tok/s
- [x] Engram su disco: tabella letta via mmap dal GGUF (`MADV_RANDOM`), cache di righe CLOCK in RAM con budget (`--engram-cache`, 256 MiB), prefetch `MADV_WILLNEED` delle righe all'inizio del forward — `rustico_cpu::engram::EngramRows`
- [x] `rustico bench` (pp/tg a profondità, stile llama-bench, JSON + markdown) e confronto con la baseline — decode a 64k 1.43× llama.cpp nelle stesse condizioni termiche (`docs/bench/2026-12-10-kv-64k.md`)

**Uscita:** Qwen4-35B-A3B GSQ-RCO-IQ3_XXS gira in ≤ 6 GB VRAM a 64k; golden test ok; decode ≥ 35 tok/s @ 64k senza speculative (baseline llama.cpp 30.1, profilo Performance).

**M4 chiusa il 2026-12-10** (D-029 accettata). Le voci non bloccanti rimaste aperte sono spostate in
M5 ("Prestazioni rimandate da M4"). Stato dell'uscita: ≤ 6 GB a 64k ✅ (device 5.7–5.9 GB); golden ✅; decode a 64k ≥
llama.cpp nelle stesse condizioni ✅ (26.1 contro 18.3 tok/s); **35 tok/s assoluti a 64k ❌**: la
GPU del laptop va in throttling termico (900 MHz) durante il riempimento, D-029: l'uscita è valutata contro llama.cpp nelle stesse condizioni.
Rimisurato con CPU in performance e ventole al massimo (nessun throttling): **39.97 tok/s a 64k ✅**
(llama.cpp 29.11), quindi anche il criterio assoluto è soddisfatto.

## M5 — Engine, API e contesti lunghi
- [x] Scheduler: slot/sessioni, continuous batching, chunked prefill, cancellazione
  - [x] a) `rustico_engine::scheduler`: slot con stato per sequenza, coda FIFO, un token di decode
    per slot attivo + un chunk di prefill per passo, cancellazione (esplicita o client che chiude),
    eventi in streaming, riuso dello stato se il prompt estende i token dello slot;
    `rustico run -p … -p … --parallel N` (`docs/bench/2026-12-10-scheduler.md`)
  - [x] b) Batch multi-sequenza nello stesso forward (`Model::forward_multi`: embed, MoE e testa
    sulle righe di tutte le sequenze, DeltaNet/attenzione/Engram per sequenza); logit identici
    bit per bit alla sequenza da sola fino a 16 righe (mmvq con warp uniformi, D-033); 2 sequenze
    20.8 → 29.2 tok/s totali (`docs/bench/2026-12-10-multi-seq.md`)
  - [x] c) Priorità delle richieste (`priority`, anche nelle API) e limite della coda
    (`--max-queue`, HTTP 429)
- [x] Paged KV cache con blocchi allineati all'indexer (4 token), allocazione on-demand, statistiche — CUDA VMM: spazio riservato, pagine da 2 MiB mappate on-demand (D-034); 64k di contesto a 4k di uso: 5.30 → 4.58 GB (`docs/bench/2026-12-10-kv-q4-paged.md`)
- [x] KV quantizzata (f16/q8_0/q4_0 separati per K/V) — q4_0: golden decode 93.5% top-1, KL 3.09e-2 (q8_0 2.66e-2)
- [x] Sparse attention prefill (FlashAttention con maschera da indexer) ottimizzata — `qsa_flash_*` su tensor core: attenzione in prefill 1.76 → 0.55 s, pp @32k 206 → 325 tok/s (`docs/bench/2026-12-10-flash-attention.md`)
- [x] Gated DeltaNet chunked per il prefill (forma a blocchi WY / come ggml-cuda), al posto della ricorrenza token per token (D-022) — ADR-003, 6.7 → 4.0 ms a 512 token (`docs/bench/2026-12-10-deltanet-chunked.md`)
- [x] Stati DeltaNet gestiti per sessione: checkpoint di sequenza in host (stati DeltaNet ed Engram, chiavi indexer del blocco incompleto, lunghezza KV) e ritorno esatto (`Model::checkpoint/rewind`, test bit per bit su CPU e CUDA); lo scheduler salva un checkpoint a fine prompt e ci torna per rigenerare o ramificare (`--no-prompt-checkpoints`)
- [x] (Opzionale) KV a livelli: chiavi indexer sempre in VRAM, K/V in RAM pinned mappata, lettura zero-copy delle celle scelte in decode, finestra in VRAM per il prefill; `--kv-offload auto|vram|ram` (`docs/bench/2026-12-10-kv-ram.md`)
- [x] (Opzionale) Cache in VRAM dei blocchi K/V scelti di recente per il decode con KV in RAM (`--kv-cache-blocks`, default 4096): 128k 32.4 → 34.0 tok/s, 256k 29.7 → 31.2
- [x] (Opzionale) KV in RAM per contesti > 64k: test di capacità a 128k/256k — 128k 32.4 tok/s (in VRAM 34.9), 256k 31.2 tok/s, ≤ 5.8 GB di VRAM
- [x] Server axum: `/v1/chat/completions` (SSE), `/v1/completions`, `/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/props` — `rustico serve`, `--api-key`; provato con curl e col client OpenAI ufficiale (`openai` 3.66.0, `scripts/openai_client.py`: 13 controlli ok — chat e completions, streaming con usage, stop, finish_reason, priority, 401)
- [x] Sampling completo + penalità + stop sequences + logit bias (formule e ordine di llama.cpp; golden del sampler ancora identico)
- [x] Test di stress: 64k token su 6 GB senza OOM (picco 5.38 GB) — con la cache esperti del piano, 2.12 GB: 2.5 GB non entrano (D-032); needle-in-a-haystack a 16k/32k/64k: 9/9 (`scripts/needle.py`, `docs/bench/2026-12-10-long-context.md`)
- [x] Bench decode/prefill a 4k/16k/32k/64k → `docs/bench/2026-12-10-long-context.md`: tg 34.3/38.0/37.8/37.5, pp 228/213/206/182 tok/s

**Uscita:** 64k di contesto stabile in VRAM sulla macchina di riferimento, decode @ 64k ≥ 35 tok/s; API compatibile con client OpenAI.

**Prestazioni rimandate da M4** (non bloccanti, D-029):
- [x] Kernel CPU AVX-512 (VNNI `vpdpbusd` + VBMI `vpermb` per le griglie IQ) e IQ1_M vettoriale, per avvicinare l'80% della banda — VNNI + segni in registri maschera (vpermb non serve), IQ1_M 0.45 → 2.7 GB/s, esperti a 8 thread 11.6 → 12.7 GB/s (~65% della banda; `docs/bench/2026-12-10-cpu-avx512.md`)
- [x] Prefill a prodotti interi: porting di ggml MMQ (attivazioni q8_1) ed esperti raggruppati in un lancio — `kernels/mmq.cu`, 1.3–10× sul prodotto (`docs/bench/2026-12-10-mmq.md`); pp512 @4k 185.7 → 275.5 tok/s con DeltaNet chunked e flash attention
- [x] CUDA graphs per il percorso decode; router su memoria host mappata e spin-wait: sync < 30 µs per layer — sync misurata: 9.5 µs con copia bloccante; fusioni K4 (`1.704 → 1.466` lanci) + profilo `nsys` K6 (`small_gaps` ~1,8–2,1 ms netti): CUDA graphs scartati con misura, **D-035 chiusa** (`docs/bench/2026-12-20-cuda-strata-final.md`)
- [x] Workspace pre-allocati per il decode GPU (D-020) — fatto per i logit (`LOGIT_ROWS`) e per gli upload piccoli; **gli scratch dal pool non si cambiano** (D-041): ~1100 allocazioni/token a 126 ns = 0.14 ms su ~35 ms (0.4%, `docs/bench/2026-12-16-decode-workspace.md`)

## M6 — Cache in RAM e su disco
- [~] Prefix cache: hash per blocco di token, radix/hash chain, riuso automatico — fatto l'indice (`rustico-kv::prefix`: hash chain, lookup al checkpoint più lungo, 10 test); fatto anche `Backend::export/import_attention` (CPU+CUDA, test bit-exact); mancano `Model::export_kv/import_kv` e l'integrazione nello scheduler
- [~] Tier L1 RAM con eviction LRU e budget configurabile — fatta la struttura (`PrefixCache`: LRU sulle foglie, budget in byte, statistiche di hit); manca il flag `--prefix-cache-ram`
- [x] Tier L2 disco: formato versionato (`rustico-kv/src/disk.rs`, `RKVB` v1 con tag modello/KV/block, checksum, scritture atomiche, pruning), `zstd` opzionale (`--features zstd`)
- [x] Checkpoint degli stati DeltaNet allineati ai blocchi (riuso del prefisso solo nei punti di checkpoint) — un checkpoint a ogni blocco (D-037); il prefill si ferma sui confini di blocco
- [~] Engram: statistiche di accesso persistite e warm-up della cache RAM all'avvio (`--engram-stats`, `EngramRows::warm`) — fatto; **tier VRAM per le righe più calde non fatto** (opzionale)
- [x] API slot save/restore (stile llama.cpp) — `POST /slots/{id}?action=save|restore|erase`, `--slot-save-path`
- [x] N-gram cache: contesto / dinamica (RAM) / statica (disco), persistenza periodica — `rustico-spec::ngram` (`NgramSet`); la dinamica è alimentata dallo scheduler e salvata ogni N richieste (`--ngram-cache`, `--ngram-static`); il drafter che la interroga è M7
- [x] Tool CLI per costruire una n-gram cache statica da un corpus — `rustico ngram-build`
- [x] Metriche hit-rate per ogni tier — `GET /cache/stats` (JSON) e riepilogo allo spegnimento; Prometheus in M8

**Uscita:** TTFT ridotto drasticamente su prompt con prefisso già visto (anche dopo riavvio).

## M7 — Speculative decoding (n-gram + MTP)
- [x] Forward di verifica batch (k token draft) con logit per ogni posizione — `Forward::verify` (`Logits::All`)
- [x] Accept/reject greedy e speculative sampling per temperature > 0 — greedy (`temperature == 0.0`, bit-identico) + speculative sampling esatto Leviathan et al. 2023 (`Sampler::speculative_accept`, `Backend::matmul_top_k`, `Model::mtp_draft_sampled`, `docs/bench/2026-12-20-sycl-temp-spec.md`: B60 `temp=0,7` **74,5 → 105–108 tok/s**)
- [x] Rollback KV (troncamento) e stati ricorrenti — `Model::spec_begin/rollback/commit` + snapshot per posizione su SYCL (`0,4 ms`) e CUDA (`K1`: `dn_lazy` + `engram` + `truncate_attention` O(1), rollback **26 → 0,2 ms**, D-044)
- [x] Drafter n-gram (usa cache M6) — cache per richiesta + dinamica + statica (`Scheduler::enable_speculative`, `serve --spec ngram`)
- [x] Drafter MTP: blocco `blk.40` con cache propria, bozze multi-step, esperti nello schema di offload comune — `serve --spec mtp` (fast sub-vocab `matmul_draft_top_k` 65k su CUDA / W4G128 131k su SYCL, `blk.40` in cache ibrida, default `spec_min_p = 0,5` su GPU ibride): **D-040 superata anche su 6 GB** (`stream_bench` **56,5 tok/s mediana**, `essay3` **60,7 / picco 61,0**, +12–19% vs plain; B60 SYCL **122,5 tok/s mediana**, `code` **166,1**)
- [x] Draft adattivo (lunghezza in base all'acceptance rate e al costo MoE del batch) — `SpecCosts`: misura online; spegne la speculazione quando non conviene
- [x] Test: output greedy identico con e senza speculative — **3/3 MD5 bit-identico** su modello reale sia su B60 SYCL (`docs/bench/2026-12-20-sycl-spec-v3.md`) sia su RTX 3060 6 GB CUDA (`docs/bench/2026-12-20-cuda-k5.md`, 384 token, 157 verify, 39 rollback)
- [x] Bench su codice/chat: speedup e acceptance rate — `docs/bench/2026-12-20-cuda-k5.md` (CUDA 6 GB: **+12–19%**, 70–76% acc.) e `docs/bench/2026-12-20-sycl-spec-v3.md` (SYCL B60: **+27–72%**)

**Uscita:** output identico in greedy; speedup ≥ 15% medio e ≥ 30% su codice; **decode @ 64k con MTP ≥ 40 tok/s (obiettivo O9)**.

## M8 — Dashboard web e playground
- [x] Endpoint `/metrics` (Prometheus), `/api/stats` (JSON) e `/api/stats/stream` (SSE, 2 Hz) — protetti dalla API key
- [x] Dashboard embedded (`include_str!` di una pagina sola, nessuna dipendenza nuova né build Node): grafici live decode/prefill tok/s, TTFT, ITL — `GET /` e `/ui`
- [x] Pannello memoria e heatmap esperti (residenza + frequenza): pool VRAM, K/V paginato, upload esperti, RAM host (macchina, heap del processo, modello mappato), memoria pinned (contatore globale in `rustico-cuda`), cache prefix in RAM, heatmap layer×esperto
- [x] Pannello cache (prefix tier hit, n-gram) e speculative (acceptance, costi misurati)
- [x] Playground: chat + completion, parametri sampling, streaming, tok/s per richiesta, top-n prob (`logprobs`/`top_logprobs`, solo in streaming; tooltip per token)
- [x] Storico richieste recenti con tempi (ultime 100: coda, TTFT, prefill/decode tok/s)

**Uscita:** dashboard usabile da browser servita dal binario, nessun build step Node obbligatorio.

## M9 — Router verso altri motori
- [x] Config `router.toml`: upstreams (llama.cpp, vLLM, Ollama, OpenAI-compatibile), alias, pesi — `docs/router.example.toml`; upstream con `priority`, `weight`, `api_key`, `models`; alias con target ordinati e rinomina del modello
- [x] Instradamento per `model`, fallback ordinato, timeout, retry su errori idempotenti — alias → lista ordinata; altrimenti upstream (e modello locale) che servono il modello, per priorità e peso casuale; fallback su connessione/timeout/429/502/503/504 prima degli header
- [x] Proxy SSE trasparente — il corpo dell'upstream passa chunk per chunk (test sul tempo del primo chunk); la chiave del client non arriva agli upstream
- [x] Health check periodico + circuit breaker — `GET /v1/models` ogni `health_interval_s` (impara anche i modelli); breaker dopo N errori consecutivi, cooldown e una richiesta di prova
- [x] `/v1/models` aggregato — modello locale, alias, modelli degli upstream non giù
- [x] Metriche per upstream + selezione upstream nel playground — `rustico_router_*` in `/metrics`, tabella nella dashboard, selettore modello nel playground (mostra l'upstream usato)
- [x] Test d'integrazione con mock server HTTP — 12 test con engine finti su porte libere

**Uscita:** un client OpenAI può usare indifferentemente il modello locale o un upstream.

## M10 — Docker, packaging e release
- [~] `docker/Dockerfile` multi-stage (devel → runtime), `cargo-chef`, `CUDA_ARCHS` build-arg — chef/planner/builder/runtime su `nvidia/cuda` 12.8.1; **non costruito qui** (daemon non accessibile)
- [x] Utente non root, volumi `/models` e `/cache`, `HEALTHCHECK` — uid 10001, `VOLUME`, `HEALTHCHECK` via curl su `/health`
- [x] `docker/compose.yaml` d'esempio (+ upstream llama.cpp per il router) — GPU via `deploy.resources`, profilo `router` con `llama.cpp:server`; `docker compose config` valido
- [x] README con quickstart, tabella flag, esempi — quickstart, Docker, tabella flag, endpoint, router
- [x] Versioning semver, changelog, `THIRD_PARTY.md` (attribuzioni ggml/llama.cpp) — 0.1.0, `CHANGELOG.md`; `LICENSE` (Apache-2.0 dichiarata) non ancora nel repo

**Uscita:** `docker compose up` avvia server + dashboard con GPU.

## M11 — Preparazione multi-backend
- [x] Audit del trait `Backend`: nessuna assunzione CUDA-specifica (warp size, stream semantics) — in ADR-004: trait senza tipi CUDA; assunzioni nei kernel (warp 32, `mma.sync` PTX, cuBLAS) e in `plan.rs`
- [~] Feature flag `cuda` / `cpu-only`; build e test CPU-only in CI — `--no-default-features` builda e testa senza nvcc; `.github/workflows/ci.yml` (non ancora girato su GitHub)
- [~] Spike ROCm/HIP: hipify dei kernel principali, compilazione condizionale — solo analisi: niente hipcc né GPU AMD qui; hipify non eseguito
- [x] Spike Vulkan: matvec quantizzato in compute shader — `tools/vulkan-spike` (wgpu/WGSL): matvec Q8_0 nel layout GGUF corretto su Intel UHD (err rel 1.7e-5); velocità non rappresentativa
- [x] ADR con decisione sul secondo backend — ADR-004 accettata (Vulkan prima, ROCm dopo)

**Uscita:** documento di decisione e almeno un kernel funzionante su un secondo backend.

---

## M12 — Backend Vulkan e stack Intel (✅ chiusa 2026-12-11 con residui rinviati, ADR-004/ADR-005)
Dipende da M11 (decisione presa). L'utente ha una Intel Arc Pro B60 (Battlemage/Xe2, 24 GB), non nel computer di sviluppo attuale: le voci Arc richiedono di montarla o di lavorare sulla macchina che la ospita. Ordine voluto: Intel prima di ROCm.
- [~] Parametrizzare `plan.rs` per backend — per Vulkan fatto un budget di VRAM per i pesi (heap − 1.5 GiB, `RUSTICO_VK_BUDGET_MB`): le matrici che non entrano vanno sul backend CPU, i layer MoE interi su CPU (verificato con 8 GB: output identico); `plan.rs` stesso non è stato toccato
- [x] Crate `rustico-vulkan`: istanza/dispositivo/code, upload dei pesi GGUF, `VulkanBackend` (trait `Backend` completo), submission raggruppate, profilo GPU (ash 0.38, shaderc, push descriptor, `rustico hw`); l'allocatore è per-tensore (niente arena) e la scelta del dispositivo è per indice (`--vulkan <i>`)
- [x] Kernel base (norm, rope, softmax, attivazioni) con riferimento CPU e tolleranza documentata — rms_norm, softmax, swiglu, add_assign, rope (NeoX + M-RoPE) verificati sulla B60 contro riferimenti f64 (`docs/bench/2026-12-11-vulkan-b60-matvec-types.md`); l'embedding resta sull'host (una riga per token)
- [~] Matvec quantizzati per i tipi GGUF del modello (Q8_0, IQ3_XXS, …) leggendo il layout originale; micro-benchmark per tipo — Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, BF16, F32 fatti e verificati sulla B60 (165–430 GB/s, `docs/bench/2026-12-11-vulkan-b60-matvec-types.md`); IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M fatti con tabelle a runtime (`tables.rs`) e varianti per esperto-indice; letture a 32 bit solo su alcuni tipi
- [x] Blocchi del trait: DeltaNet, attenzione sparsa, MoE, Engram, HC su shader; golden test contro il riferimento CPU (4 layer, ≤ 1.9e-6, anche selezione sparsa) — `docs/bench/2026-12-11-vulkan-model-b60.md`
- [~] Matmul a tile per il prefill: fatto in f32 con dequantizzazione fusa (pp512 188 tok/s a batch 512); mancano le matrici cooperative (XMX), il batching degli esperti MoE e la variante `dp4a`. Variante `dp4a` (`VK_KHR_shader_integer_dot_product`) e variante matrici cooperative (XMX) scelte a runtime
- [x] iGPU Intel: 2.5 tok/s in decode contro 0.6 del backend CPU di riferimento (misurato; il confronto con la CPU ottimizzata non è stato fatto)
- [x] Arc Pro B60: llama.cpp Vulkan pp512 957 / tg 43,3 contro rustico Vulkan 267 / 29,5 (2026-12-16) e rustico SYCL 507 / 66,8 (`docs/bench/2026-12-17-llamacpp-b60.md`)
- [ ] Planner per la B60 (24 GB): quanti esperti e che KV tenere in VRAM; la strategia di offload cambia, non solo i numeri

**Chiusura (2026-12-11):** il backend è completo e verificato (golden ≤ 2.6e-6, B60: pp512 189 tok/s, tg 29.7 tok/s, `docs/bench/2026-12-11-vulkan-model-b60.md`). Rinviati, non bloccanti: confronto con llama.cpp SYCL/Vulkan (mancano oneAPI e `glslc` sulla macchina), `plan.rs` condiviso e planner per 24 GB, matrici cooperative XMX / `dp4a`, kernel IQ a 8 valori per elemento (il collo del prefill MoE, vedi l'esperimento scartato nel file bench), scelta automatica del dispositivo.

**Uscita:** `rustico serve --vulkan <i>` genera lo stesso output greedy del riferimento CPU su una GPU Intel; numeri di confronto con llama.cpp salvati.

## M13 — Backend SYCL per Intel Xe2 (pianificata, ADR-005)
Dopo M12 (condivide `plan.rs` parametrizzato, golden test e riferimento CPU). Richiede oneAPI (`icpx`) e la B60.
- [x] Spike: matvec Q8_0 in SYCL su B60 corretto contro il riferimento CPU — **verificato su B60 reale il 2026-12-16** (level_zero, `stub: false`): 14 tipi × 3 forme = 42 casi, errore relativo massimo 2.78e-6 (`crates/rustico-sycl/tests/matvec.rs`). Servono ReBAR e Above 4G Decoding nel BIOS e il compute-runtime recente (PPA `kobuk-team/intel-graphics`), vedi `docs/sycl-setup.md`
- [x] Crate `rustico-sycl`: libreria C++ (`cpp/rsycl.{h,cpp}`) linkata da `icpx` come `librsycl.so` (il link di rustc non incorpora i kernel: SIGSEGV), `build.rs` con fallback allo stub, FFI sicura, `is_stub()`, feature `sycl` del CLI (spenta di default) con rpath; nessun tipo SYCL fuori dal crate
- [~] Kernel base e matvec quantizzati (layout GGUF originale) con micro-benchmark per tipo — matvec generico per 14 tipi (`cpp/dequant.h`, porting dei `val` degli shader Vulkan), corretto contro `rustico_quant` **sulla B60** (≤ 2.78e-6); nessun micro-benchmark, nessuna ottimizzazione
- [x] GEMM a tile per il prefill e GEMM per esperto sugli slot raggruppati (MoE), 15 tipi, f32 — pp512 25.8 → 468 tok/s su SYCL e 183 → 267 su Vulkan (`docs/bench/2026-12-16-sycl-vulkan-opt.md`). **`joint_matrix` (XMX, operandi f16) provato e scartato** (più lento e fuori tolleranza sul golden, D-043); oneMKL non provato (richiede il pacchetto oneMKL, assente)
- [x] Blocchi del trait e golden test identici a quelli di Vulkan — `SyclBackend` interamente sul dispositivo (`cpp/blocks.cpp`: norm, RoPE, HC, DeltaNet, attenzione sparsa, MoE, Engram; sull'host restano solo l'embedding e l'hashing di Engram). **Verificato sulla B60 il 2026-12-16**: golden a 4 layer 1.1e-6 / 1.5e-6 (2 test), modello intero deterministico, 24 token greedy identici a CPU e Vulkan; pp512 25.8 / tg 17.2 tok/s (`docs/bench/2026-12-16-sycl-model-b60.md`). I kernel dei blocchi non hanno stub host (D-042)
- [x] Confronto Vulkan vs SYCL vs llama.cpp sulla B60 (2026-12-17, `docs/bench/2026-12-17-llamacpp-b60.md`): decode rustico SYCL 66,8 / 61,6 tok/s a 0 / 16k contro llama.cpp Vulkan 43,3 / 36,4 e llama.cpp SYCL 9,0 / 12,0; prefill llama.cpp Vulkan 957 / 541 contro rustico 507 / 429 (XMX: il prossimo obiettivo)
- [~] Docker: immagine con runtime oneAPI/Level Zero e `--device /dev/dri` — `docker/Dockerfile.intel` (builder `intel/oneapi-basekit`, runtime Ubuntu con il PPA del compute-runtime, SYCL + Vulkan); **scritta, non costruita né provata**

- Prestazioni del decode sulla B60 (aggiunte il 2026-12-17, `docs/bench/2026-12-17-sycl-decode-profile.md`). Nota: `--sycl 0` è la B60 via **OpenCL**, `--sycl 2` via **Level Zero**
  - [x] Profilo con timestamp del dispositivo (`RUSTICO_SYCL_PROFILE=1`, per forma della matrice; il vecchio resta come `=drain`): la GPU è occupata ~95% del tempo (24.3 ms su 25.2 per token), il collo sono i kernel, non i lanci
  - [x] Upload asincroni da un anello pinned (posizioni RoPE, Engram, embedding): OpenCL 38.9 → 39.6 tok/s, Level Zero 17.5 → 38.5 (pp512 70 → 472)
  - [x] Matvec split-K per le matrici con poche righe (soglia 1024 sub-group): decode OpenCL 39.6 → **47.2** tok/s, Level Zero 38.5 → 45.4; Q8_0 260×8192 da 53.7 a 16.4 µs; matvec multi-token con gli stessi tratti e lo stesso decodificatore → identico bit per bit al token singolo, output greedy uguale con e senza speculazione (`docs/bench/2026-12-17-sycl-splitk.md`)
  - Piano in ordine di priorità, con misure, file e criteri di accettazione: **`docs/piano-prestazioni-b60.md`**
  - [x] P1 Attenzione sparsa a contesto lungo: radix-select e attenzione a parti dal CUDA; tg a 16k 22.9 → 44.9 tok/s, pp a 16k 178 → 430 (`docs/bench/2026-12-17-sycl-qsa.md`)
  - [x] P2 Pausa dell'host a contesto lungo: dopo P1 lo scarto a 16k è ~1 ms/token; scratch che raddoppia (metà delle `free`, nessun guadagno misurabile), contatore delle `free` nel profilo
  - [x] P3 `output` Q6_K da 174 a **367 GB/s** (2,40 → 1,14 ms): matvec a prodotti interi (q8_1 + dp4a, 2 righe per sub-group); tg OpenCL 47,8/46,1/44,9 → 51,7/49,7/48,2 a 0/4k/16k, Level Zero 50,1/48,1/46,8 (`docs/bench/2026-12-17-sycl-q6k.md`)
  - [x] P4 Righe corte Q8_0: matvec a prodotti interi anche per Q8_0, lane e sub-group per riga scelti dalla forma; 8192×256 19,8 → 12,2 µs (obiettivo 8 non raggiunto), Q8_0 per token 4,08 → 2,82 ms; tg OpenCL **55,1 / 51,2** a 0 / 16k, Level Zero 52,3 / 48,5; perplexity −0,26% (`docs/bench/2026-12-17-sycl-q8-rows.md`)
  - [ ] Residuo P4: quantizzazione q8_1 fusa nel matvec o condivisa fra le matrici con lo stesso input (~1,2 µs per chiamata, ~0,3 ms per token)
  - [x] P5 Esperti IQ a prodotti interi (IQ2_XXS 68 → 20 µs, IQ3_XXS 67 → 24, IQ3_S 29/34 → 24/27): −1,5 ms per token; tg OpenCL **59,4 / 54,7** a 0 / 16k, Level Zero 56,2 / 52,1; tabelle in memoria locale provate e scartate; soglie di banda del piano non raggiunte (102–149 GB/s) (`docs/bench/2026-12-17-sycl-iq-experts.md`)
  - [x] P6 Matvec Q4_K / Q5_K / IQ4_XS a prodotti interi: −1,46 ms per token; Q4_K 250–303 GB/s, Q5_K 262–297, IQ4_XS 132–169 (soglia 300 non raggiunta per IQ4_XS); tg OpenCL **65,3 / 60,3** a 0 / 16k, Level Zero 62,2 / 57,2; corretta la quantizzazione q8_1 (divisione non IEEE sul dispositivo) (`docs/bench/2026-12-17-sycl-kquants.md`)
  - [x] P7a `rustico hw` e il nome del dispositivo mostrano backend (OpenCL / Level Zero) e memoria; scelta documentata in `docs/sycl-setup.md` §5 (OpenCL +5% decode, Level Zero +2% prefill); JIT: la cache del driver (`~/.cache/neo_compiler_cache`) toglie già ~11 s dai run dopo il primo (17,6 → 6,4 s)
  - [x] P7b Compilazione AOT per la B60 (`RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21,spir64`, opzionale): primo avvio a freddo 16–18 → 6,6 s, velocità e output invariati, build +28 s; ripiego SPIR-V provato sulla UHD (`docs/bench/2026-12-17-sycl-aot.md`)
  - [x] Grafo SYCL del decode: misurato con un probe (`tests/graph_probe.rs`), solo Level Zero: 15,59 → 15,02 ms/token (~ OpenCL senza grafo), non adottato (D-045)
  - [x] Input q8_1 condiviso fra i matvec di un blocco (`keep_q8`, 1978 → 1858 comandi/token) e logit copiati senza vettori temporanei: tg OpenCL **67,2 / 61,8** a 0 / 16k, Level Zero 63,5 / 58,7 (`docs/bench/2026-12-17-sycl-graph-probe.md`)
  - Piano B-Line (`docs/piano-b-line.md`, decisioni D-046–D-048):
    - [x] F0 Roofline del decode e curva di costo della verifica (`--verify`, colonne GB/s, `scripts/stream_bench.py`): 2,29 GB/token a 213 GB/s; k=8 = 3,1× un decode (`docs/bench/2026-12-17-roofline-b60.md`)
    - [x] Batch SYCL non identico in greedy: `forward_multi` raggruppa le righe per algoritmo (D-049), test `crates/rustico-sycl/tests/multi_seq.rs`
    - [x] F1 Verifica multi-riga economica (obiettivo: 8 token ≤ 2× un decode; raggiunto 2,46×, il resto in F3/F4: D-050)
      - [x] Matvec multi-token che decodifica ogni parte dei pesi una volta (IQ4_XS 473 → 118 µs; k=8 3,13× → 2,80×, `docs/bench/2026-12-17-f1-iq4xs.md`)
      - [x] Esperti letti una volta per esperto da 3 token, tutti i tipi a prodotto intero decodificati una volta (k=8 2,75× → 2,46× su testo, `docs/bench/2026-12-17-f1-verify.md`)
      - [x] Soglia del GEMM 16 → 192 (a 16 token 261 → 63 ms per passo)
      - [ ] → F3: matvec densi multi-token oltre ~100 GB/s (limite: caricamenti q8_1 per token; serve un kernel DPAS)
      - [ ] → F4: logit della verifica senza copia da 1 MB per token (il sampler applica le penalità su ogni riga)
    - [~] F2 Drafter DFlash2 (convertitore a GGUF, feature tap, catena poi albero)
      - [x] Convertitore safetensors → GGUF (`rustico convert-dflash`, arch `dflash2`, BF16 o Q8_0; test su drafter sintetico)
      - [x] Conversione dei pesi veri di RadixArk e lettura con `inspect`
      - [x] Loader `dflash2` in `rustico-model` (config dai metadati)
      - [x] Feature tap (input del mixer del layer L + 1, tap 1 di B-Line), costo nullo senza drafter
      - [x] Passata del drafter, riferimento CPU f32, test contro f64 indipendente
      - [x] Catena di 7 bozze nello scheduler (`--spec dflash2 --drafter`), greedy identico (4 prompt), 2,84 token per passo su CPU (`docs/bench/2026-12-17-f2-dflash2-cpu.md`)
      - [ ] Passata del drafter sul dispositivo (SYCL) e misura tok/s sulla B60 (≥ 150 tok/s)
      - [ ] Feature tap nelle passate di più sequenze (`forward_group`)
      - [ ] Alberi (7 nodi)
    - [x] F3 Kernel di decode ESIMD/DPAS (con repacking esplicito al caricamento) e fusioni (≥ 95 tok/s) — **completato 2026-12-20 (`docs/piano-xenithium.md` §8 S0.1–S2.3, `docs/bench/2026-12-20-sycl-fase2.md`)**: `plain` warm **95,2–95,5 tok/s**, `--spec mtp` auto **98,5 mediana (`code` 133,0)**, `--spec mtp --spec-force` **105,2 mediana**, 709 comandi/passo, MD5 greedy identico
    - [x] F4 `lm_head` a due stadi e scelta del token sul dispositivo (`S0.2`, `S2.4`) — `rsycl_argmax_rows` (8 B/riga D2H) + `W4G128` shortlist top-24 tile + rescore esatto `Q6_K` (`M=1` 843 µs, `M=4` 965 µs, `M=8` 1.143 µs; top-1 100%)
    - [x] F5 Grafo del passo su Level Zero (`S2.5`, rivalutato 2026-12-20 a 709 comandi/passo): eager 10,52 vs graph + 8 B D2H 10,28 ms/tok (+2,3% teorico), confermata D-045
    - [x] F6 Prefill con XMX (`S3.1`, `librsycl_xl.so` `-doubleGRF`, `docs/bench/2026-12-20-sycl-fase3.md`): `pp 512 --batch 256` 391,9 → **1.926,1 tok/s (4,91×)**, `pp 512 --batch 512` → **2.167,7 tok/s (5,53×)**, `pp 1024 --batch 1024` → **2.233,4 tok/s (5,70×)** (dense `load_2d` 42 TFLOPS, MoE zero-SLM, QSA Flash XMX, DeltaNet Chunked WY XMX; l'ulteriore salto a 3,5–4,5k richiederebbe oneDNN W4A8/W8A8 e attivazioni/KV `bf16`/`int8`)
    - [ ] F7 Throughput con più utenti (≥ 300 tok/s a 4 utenti)
  - Piano SYCL Speculazione & Throughput v3 (`docs/piano-sycl-spec-v3.md`, branch `feature/sycl-spec-150`, **chiuso 2026-12-20**):
    - [x] V0 Profilo `verify k=1..4` e baseline su B60 (`docs/bench/2026-12-20-sycl-spec-v3-baseline.md`)
    - [x] V1 Fast MTP Draft Head (`W4G128` 1-stage `131072` + speciali, `222/274 µs`, 0 MB extra) + zero-copy `spec_begin` + `MtpState::cached_last` (`draft_ms` 0,94 ms)
    - [x] V2 Ottimizzazione `verify` e `plain`: `DpasBf16` router `256×2048` (`4,3 µs`, 2,3×, −40 MB VRAM) + `moe_route_pack` 8-exp (`11,0 µs`), `moe_dpas` **2,10 ms/40 layer** → `plain` warm **97,5–98,0 tok/s** (`qsa_attend_dense` multi-riga rimandata: solo +0,30 ms residui)
    - [x] V3 Scheduler ibrido Prompt-Lookup (`6..3` greedy, `6..4` sampled) + MTP senza dirottamento 1-gram + `best_draft_for_force` fluido
    - [x] V4 Confidence early-exit `cum_q < 0,25` su `mtp_draft_sampled` (`temp=0,7` **122,4–133,0 tok/s**, +64–79% vs 74,5; mini-tree completo opzionale futuro)
    - [x] V5 Validazione finale (`docs/bench/2026-12-20-sycl-spec-v3.md`, `stream_bench` **122,5 mediana / `code` 166,1**, 3/3 MD5 greedy identici, 23/23 `rustico-sycl` AOT verdi) e merge in `develop` (senza push)

**Uscita (raggiunta il 2026-12-16 con `serve --sycl 0`, 39.7 tok/s):** `rustico serve --sycl <i>` produce lo stesso output greedy del riferimento CPU sulla B60 e il confronto con Vulkan è registrato.

---

## M14 — Tuning automatico per profilo (pianificata)
- [x] Profili statici `serve --profile chat|coding|agent|batch` e `rustico profiles` (i flag dell'utente vincono; cache RAM limitata dalla memoria disponibile)
- [x] `rustico tune`: sonda hardware + ricerca analitica col planner (ctx, KV, budget) senza caricare il modello — candidati dal planner (profilo, KV q4_0, budget più grande, batch 1024), `--plan-only`
- [x] Misura di 2–4 candidati con A/B alternati, rilevamento del throttling, replay di una traccia di richieste (TTFT, hit prefix cache, tok/s) — server figli con cache nuove, carico sintetico, profilo misurato due volte (rumore); provato: `docs/bench/2026-12-11-tune-coding-quick.md`
- [x] Obiettivo per profilo (chat: TTFT; coding: tok/s a profondità + hit; agent: hit + throughput parallelo) e report in `docs/bench/` — pesi per profilo, verdetto con margine max(5%, rumore); report in `$RUSTICO_CACHE`
- [x] Suggerimenti online dalla dashboard (es. hit rate basso → alza la prefix cache) — `advice.rs`, scheda nella dashboard e `/api/advice`; 7 regole con soglia minima di evidenza

**Uscita:** `rustico tune --profile coding` produce la riga di comando migliore misurata e un report; nessun flag dell'utente viene sovrascritto.

---

## M14b — Kernel CPU per gli esperti di UD-Q4_K_M
Trovato provando il Docker con `UD-Q4_K_M`: i kernel CPU degli esperti coprono solo IQ1_M, IQ2_*, IQ3_*, Q4_K; il quant ha esperti IQ4_XS, Q5_K e Q6_K e finora il server andava in panic (ora dà un errore chiaro).
- [x] Prodotto scalare CPU di riferimento per IQ4_XS, Q5_K, Q6_K (porting di ggml), con test contro la dequantizzazione di riferimento
- [x] Versioni AVX2 con test di bit-identità con lo scalare (AVX-512 non fatta: memory-bound, come Q4_K)
- [x] Micro-benchmark e corsa del modello con `UD-Q4_K_M`: 27–29 tok/s decode (`docs/bench/2026-12-11-cpu-experts-q4km.md`)
- [ ] Golden: top-1/KL di `UD-Q4_K_M` contro llama.cpp

**Uscita:** `rustico serve` con `UD-Q4_K_M` genera lo stesso testo greedy del riferimento CPU e il bench è salvato.

---

## M14c — Solo CPU veloce (`--cpu`)
- [x] `FastCpuBackend`: prodotti sui blocchi GGUF, token a gruppi, un solo pool di thread; test contro il riferimento
- [x] Kernel AVX-512 VNNI a più token per Q4_K, Q5_K, Q6_K; Q8_0 e Q4_0 (AVX2/VNNI)
- [x] Ripristino dopo una bozza senza rifare il passaggio; `serve --cpu --spec mtp`
- [x] Misure (`docs/bench/2026-12-25-cpu-only.it.md`)
- [x] Percorso ibrido CUDA rimisurato con i kernel nuovi: 14,7–14,9 → 17,8–18,4 tok/s (Q4_K, 6 GB), stesso testo
- [ ] Perplexity del backend veloce contro il riferimento
- [x] Prodotti a più token per Q8_0/Q4_0 e BF16 (prompt dei modelli Q4_0)

## M15 — Vision (Qwen4 `mmproj`, proiettore `qwen3vl_merger`)
Trovato: `mmproj-BF16.gguf` (0.9 GB) in `/mnt/data/ai/models/llm/strata/Strata-data/models/qwen4-35b-a3b/`. ViT da 27 layer, hidden 1152,
16 teste, FFN 4304, patch 16, merge spaziale 2×2, proiezione a 2048; **nessun layer deepstack** (`is_deepstack_layers` tutti falsi).
Riferimento: `llama.cpp/tools/mtmd` (`models/qwen3vl.cpp`, `mtmd-image.cpp`, `mtmd-graph.cpp`) e il binario `llama-mtmd-debug` per il golden.
Pipeline: smart-resize (multiplo di 32, bicubico, media/std 0.5) → patch embedding (due conv 16×16, somma, + bias) → riordino a blocchi 2×2
→ + position embedding 48×48 interpolato bilineare (align-corners) → 27 blocchi (LN, QKV+bias, RoPE 2D visione, attenzione piena, FFN GELU)
→ `post_ln` → merge 4 patch (4608) → `mm.0` GELU `mm.2` → N token da 2048, tra `<|vision_start|>` e `<|vision_end|>`.
- [x] Caricamento config mmproj e preprocessing immagine (`rustico-vision`: decodifica PNG/JPEG, smart-resize, bicubico Pillow bit-identico, normalizzazione); il caricamento dei tensori arriva con l'encoder
- [x] Encoder di riferimento CPU f32 (`VisionEncoder`), golden contro `llama-mtmd-debug` su grigio 128 e arcobaleno 160 (tolleranza 4e-3; 1.2 s per 100 patch su 16 core)
- [x] Encoder su GPU (cuBLAS BF16→f16; 27 blocchi su ≤ ~4k patch) e confronto con il riferimento — fatto: `rustico-cuda/src/vision.rs` + `kernels/vision.cu`, differenza dalla CPU ≤ 1.3e-5, 0.9 s per 225 token (docs/bench/2026-12-11-vision-encoder-gpu.md)
- [x] Lato LLM: `Media` nello stato (embedding al posto dei token, posizioni mRoPE t/h/w dalla griglia, il testo dopo l'immagine riparte da `p + max(gh, gw)`), `Backend::set_rope_positions` (CUDA; il riferimento CPU rifiuta); `rustico describe` per provarlo end to end. Non fatti: checkpoint su disco e prefix cache con immagini, MTP dopo un'immagine, immagini multiple per prompt nel CLI
- [x] Server: `--mmproj`, parti `image_url` (solo URL `data:`) nelle chat, espansione di `<|image_pad|>`, `Request.media`; le richieste con immagini non usano né alimentano le cache (nessun riuso tra turni: da fare con l'hash dell'immagine nelle chiavi)
- [x] Piano di memoria: l'encoder non deve rubare VRAM alla cache esperti — **piano V1–V4 (`docs/piano-vision-sycl.md`) completato** (incluso `rustico inspect --mmproj` con riga memoria transitoria e `0 B` sottratti alla cache esperti)

**Uscita:** una foto nella richiesta chat produce una descrizione corretta e il numero di token d'immagine coincide con llama.cpp.

---

## M16 — Dashboard v2: log, playground interattivo, ispezione richieste (🔄 M16a–e in gran parte fatte, 2026-12-16)
Punto di partenza (rivisto il 2026-12-16 confrontando `crates/rustico-server/src/ui/index.html` con la UI di llama-swap, `../llama-swap/ui`):
la dashboard di M8 è una pagina sola da 157 righe con JS minificato a mano. Mancano: **nessun log** (`tracing` va solo su stderr), il playground
invia solo con Ctrl+Enter, niente markdown / blocchi `<think>` / storico / modifica e rigenera, nessuna vista delle richieste (prompt e risposta),
nessuna cancellazione dalla UI, nessuna vista degli slot né della configurazione effettiva. Da llama-swap si riprende l'organizzazione
(pagine con route, log in streaming con storia, composer con invio/stop, attività, ispezione), **non lo stack**: AGENTS.md §10 vieta un build step Node
obbligatorio, quindi JS vanilla a moduli ES nativi, nessun bundler, asset in `web/` incorporati nel binario (APP.md §4.1, §8.3).
Priorità: **M16a–M16c** (base, log, playground) sono il risultato richiesto; le altre sono incrementali e indipendenti.

- [x] **M16a — Base:** UI in `web/` (HTML + CSS + moduli ES: `app.js`, `util.js`, `md.js`, `dashboard.js`, `logs.js`, `playground.js`, `requests.js`, `config.js`), incorporata con `include_str!` da un'unica tabella (`ui.rs`; `rust-embed` non serve, ADR-006); `serve --ui-dir <path>` serve da disco; routing a hash (`#/dashboard`, `#/playground`, `#/logs`, `#/requests`, `#/config`) con ultima pagina ricordata; tema chiaro/scuro; chiave API in un solo modulo (mai nell'URL, SSE via `fetch`); layout a barra laterale con regole per lo schermo stretto (non provato su un telefono vero); test: ogni file è servito, nessun import mancante, totale < 300 KiB (ora ~60 KiB)
- [~] **M16b — Log:** fatti: buffer ad anello alimentato da una copia di **stderr** (non un layer `tracing`: il codice stampa con `eprintln!`, ADR-006) — `--log-lines`, `GET /api/logs?since=&level=&q=&tail=`, SSE `GET /api/logs/stream` (storia, poi live, riprendibile), protetti dalla API key; pagina Log con autoscroll che si ferma se si scorre in alto + "Jump to latest", pausa, livello, filtro testo/regex, a capo sì/no, colori per livello, copia, scarica, svuota. **Non fatti:** id richiesta nelle righe e filtro per richiesta; contatore delle righe perse; colori ANSI
- [~] **M16c — Playground interattivo:** fatti: **Invio invia, Maiusc+Invio va a capo** (impostazione per Ctrl+Invio; non durante la composizione IME), textarea che cresce, pulsante invia ⇄ **Stop** (anche Esc; la risposta parziale resta), ↑ richiama l'ultimo messaggio; markdown sicuro (HTML sempre escapato) con copia per blocco di codice; `reasoning_content` e `<think>` in sezione comprimibile; per messaggio copia / modifica (e reinvia) / rigenera / reinvia / elimina da qui / continua (solo in modalità completion); storico in IndexedDB (rinomina, elimina, esporta/importa JSON); preset con nome (parametri + system prompt); parametri completi (min_p, penalità, stop, priority, top probabilities con tooltip); **indicatore di contesto** (barra «usato / massimo», esatto dopo ogni risposta da `prompt_n + cache_n + predicted_n`, stimato con `/tokenize` mentre si scrive, cresce in streaming; arancione > 80%, rosso > 95%); statistiche per messaggio (tok/s, token in cache, upstream, finish reason). **Non fatti:** continua in modalità chat, ramifica, vista del prompt dopo il template, completion modificabile in-place, allegati immagine, confronto A/B, tool call come schede, barra di avanzamento del prefill
- [~] **M16d — Richieste:** fatti: tabella delle richieste **in corso** (stato, token, TTFT) con **Annulla** (`POST /api/requests/{id}/cancel`, anche dalla Dashboard), storico filtrabile/ordinabile con export CSV, cattura opzionale (`--capture-requests N`, **spenta di default**, solo in memoria, 256 KiB per testo) con vista di dettaglio (parametri, prompt come lo vede il modello, risposta, copia). **Non fatti:** "riapri nel playground", collegamento alle righe di log
- [x] **M16e — Config, slot, hardware:** Config (`GET /api/config`, motore, gauge, `/props`); **stato degli slot esposto dallo scheduler** (`Telemetry::slots`: occupato/prefill/decode, `n_past`, richiesta, priorità, checkpoint) → `GET /slots` (forma llama.cpp + campi extra) e pagina **Slot** con barra di contesto e salva/ripristina/cancella; **throttling**: `hw.rs` campiona ogni 2 s frequenze e temperature CPU (`/sys`) e GPU NVIDIA (`nvidia-smi`: clock, potenza, motivi di throttle) e **Intel Arc/Battlemage** (driver `xe`: hwmon per temperature pkg/VRAM e ventola, energia della scheda → potenza, `freq0` per clock e motivi di throttle, `gtidle` → utilizzo); la scheda elenca tutte le GPU e marca quella su cui gira il motore (`backend` nello snapshot) → `GET /api/hardware` e scheda Hardware nella Dashboard con avviso (CPU: frequenza media < 60% del limite oltre 88 °C; GPU: motivi di `clocks_throttle_reasons`). **Aggiornamento regolabile** (Dashboard): periodo 0,5/1/2/5/10/30 s o in pausa, «Refresh now», ora dell'ultimo aggiornamento; vale per tutta la UI (`/api/stats/stream?interval=` in ms, 200–60000, ricordato in `localStorage`). **Gauge memoria dispositivo SYCL**: `SyclDevice::memory_stats` + `SyclBackend::report` (`vram_pool_in_use_bytes`, `peak`, `budget`). Non fatti: `rustico hw`/piano di memoria nella pagina Config; sensori AMD
- [~] **M16f — Rifinitura e prove:** fatti: scorciatoie (`g d|p|l|r|c`, `/` filtro, Esc), tooltip hover sui grafici della Dashboard, test Rust (anello, SSE/filtri, stderr→buffer, registro e cancellazione, file serviti, autenticazione, cattura end to end), prova a mano nel browser sul modello reale (GSQ-RCO-IQ3_XXS, CUDA): invio con Invio, streaming, blocco Thinking, Stop, Log, annullamento e cattura. **Non fatti:** intervallo di tempo/pausa sui grafici, soglie evidenziate, `aria-live` curato, prova su telefono, schermate salvate in `docs/`
- [x] **M16g — Playground che non perde lo streaming, fase negli slot (2026-12-18):** limite di output di default 8192 (le chat salvate con il vecchio 1024 passano a 8192); la risposta in corso vive a livello di modulo (`live` in `playground.js`): cambiando pagina si stacca solo la vista, la generazione continua e al ritorno la vista si riaggancia (Stop incluso, anche se la risposta finisce mentre si è altrove); la pagina Logs ha una barra sopra i log con, per ogni slot da `/slots`, **prefill con percentuale** (`n_past / prompt_tokens`, che il server aggiorna a ogni batch) e velocità, oppure decode con token, velocità e contesto usato, più le richieste in coda. Provato a mano sul modello reale (B60, `serve --ui-dir web`). Resta: barra di avanzamento del prefill anche nel playground

- [x] **M16h — Modello scaricabile, playground che segue (2026-12-19):** `GET /api/model`, `POST /api/model/load|unload`, tasto Unload/Load nella Dashboard, `serve --idle-unload SECONDI` (RAM e VRAM liberate, `posix_fadvise` sui file del modello), la richiesta a modello scaricato lo ricarica e attende; `Scheduler::attach` e `Client::detached` per ricollegare il client a ogni caricamento; `GET /api/requests/{id}/live` (SSE) e playground che segue una generazione avviata altrove; tasto Refresh allineato. Provato a mano sulla B60 (Q4_K): scarico a 8 s di inattività, ricarico in ~21 s. Non provato su CUDA/Vulkan

**Uscita:** da `rustico serve` si vedono i log in diretta e filtrabili dalla dashboard, si conversa nel playground premendo Invio (con stop, rigenera, modifica, storico e markdown), si vedono e si annullano le richieste in corso, tutto servito dal binario senza Node e senza richieste a siti esterni; `cargo test --workspace` e clippy verdi.

---

## M21 — Porting di NemoChonk Nano (`nemochonk`) sulla B60 (`docs/piano-nemochonk.md`, D-056)

Branch `feature/nemochonk`: non mergiare senza richiesta esplicita dell'utente.

- [x] F0 Sorgenti llama.cpp e header dei GGUF
- [x] F1a Dequantizzazione MXFP4 con golden da ggml
- [x] F1b `NemoChonkConfig` e forme dei tensori
- [x] F1-conv Convertitore safetensors ufficiali → GGUF, senza template
- [x] F1c Tokenizer `tekken-num3`
- [x] F1d Blocchi di riferimento f32 (residuo, FFN, MoE latente, GDP, indexer, MQA)
- [x] F1e Grafo completo, logit contro llama.cpp
- [x] F2 Planner scheda/RAM e kernel CPU MXFP4
- [x] F3a Costo degli scambi scheda–CPU a metà livello
- [x] F3b Kernel SYCL degli esperti MXFP4
- [x] F3c Kernel SYCL GDP
- [x] F3d Kernel SYCL indexer e MQA
- [x] F3e Forward completo sulla scheda con MoE divisa tra scheda e CPU
- [x] F4 Server: template, reasoning effort, tool call, checkpoint (`rustico serve --sycl N`)
    - [x] F4a Forward a blocchi di token con lo stato della sequenza separato (anticipato da F5)
    - [x] F4b `Forward` per il motore e caricamento in `serve`
    - [x] F4c Template Mistral: `[THINK]`, `[TOOL_CALLS]`, `reasoning_effort` low/high/max
    - [x] F4d Checkpoint, cache dei prefissi, salvataggio degli slot
- [x] F5 MTP e prestazioni
    - [x] F5a Esperti residenti scelti in base all'uso (conteggi in `~/.cache/rustico/nemochonk/`; decode +35–40%)
    - [x] F5b Contesti lunghi (oltre i 2048 token), confrontati con llama.cpp (3010 token: top-1 24/24)
    - [x] F5c Profilo e ottimizzazione degli esperti su CPU (kernel a 4 righe; il limite in decode è la banda RAM)
    - [x] F5d Profilo e ottimizzazione della lettura del prompt (CPU e scheda sovrapposte: +35–70%)
    - [x] F5e Avvio a freddo (esperti su host letti in anticipo: 65 s su B60, e decode subito a regime)
    - [x] F5f MTP: decisione con misure (non si fa: un passo da 4 token costa 2,7 volte quello da 1)
    - [x] F5g `rustico run` (SYCL e Vulkan)
    - [x] F5h Revisione delle prestazioni: kernel esperti SYCL a parole allineate, accodamento durante gli esperti su CPU,
      residenti scelti su tutti gli strati (B60: decode 22–24 → 42 tok/s, `docs/bench/2026-12-22-nemochonk-revisione.md`)
    - [x] F5i MTP rimisurato con il kernel nuovo: un passo da 4 token costa 2,1 volte quello da 1; guadagno atteso
      sotto il 20% fino all'80% di accettazione, resta non implementato
    - [x] F5j Speculazione n-gram (`--spec ngram` in `run` e `serve`): output greedy identico, ripristino in circa 1 ms;
      codice 31 → 37–45 tok/s con statistiche d'uso adatte, nessun guadagno senza (`docs/bench/2026-12-22-nemochonk-ngram.md`)
- [x] F6 Forward condiviso: la logica in un solo posto, ogni backend fornisce le operazioni
- [x] F7 Vulkan (B60 e RTX 3060): kernel, test contro la CPU, `serve` e `run` (`docs/bench/2026-12-22-nemochonk-vulkan.md`)
- [x] F8 CUDA (RTX 3060 6 GB): kernel, test contro la CPU, `serve` e `run` (gli esperti non stanno
  nella RAM di questa macchina: 6,5–7 tok/s in generazione, `docs/bench/2026-12-22-nemochonk-cuda.md`)
- [x] F9 Esperti sulla scheda che seguono il testo
    - [x] F9a Scambi durante l'uso su CUDA, Vulkan e SYCL, con simulazione (`docs/bench/2026-12-24-nemochonk-esperti-adattivi.md`)
    - [x] F9b Misura sulla B60 e taratura: 26,8 → 29,6 tok/s su testi diversi, dopo aver tolto letture dal disco e attese
    - [x] F9c KV cache quantizzata (`f16` / `q8_0`, indexer `f16`) su SYCL, CUDA e Vulkan, prefill 3,37× e decode v3 (`docs/bench/2026-12-27-nemochonk-sycl-perf.md`)
## Piattaforma multi-modello e client agentic (branch `feature/platform-multimodel-roadmap`)
Piano completo in `docs/piano-piattaforma-multimodello.md`; esempio di configurazione in `docs/config.example.yaml`.
Obiettivo: sostituto di `llama-server` + `llama-swap` per modelli MoE, compatibile con Claude Code, OpenCode, Goose, `dsh` e OpenWebUI.
Invarianti: `rustico serve --model …` resta identico; niente tipi CUDA/SYCL fuori dai backend; niente iperparametri hardcodati; niente build Node; ogni nuova architettura ha golden test vs llama.cpp e bench in `docs/bench/`.
Ordine: P1 → P2 → P3 → P4.1 → P4.2–P4.4 → P5.

### M17 (P1) — Compatibilità agentic OpenAI (OpenCode, Goose, `dsh`, OpenWebUI)
- [x] P1.1 Parser tool-call multi-dialetto in `rustico-server/src/toolcalls.rs`: `ToolDialect { Qwen4, HermesJson, DeepSeek, Mistral, Auto }`, rilevamento da chat template e architettura, override `--tool-parser` (`RUSTICO_TOOL_PARSER`); chunking arbitrario testato (1 char… intero); blocco non parsabile resta testo letterale
- [x] P1.1 Streaming SSE OpenAI rigoroso: `index` per chiamata (parallele), `id` unico `call_<24 hex>`, `type`, `finish_reason: "tool_calls"`, `parallel_tool_calls` (applicato con `tool_choice` forzato). `[-]` `function.arguments` incrementale: scartato, ogni chiamata esce intera alla chiusura (D-055)
- [x] P1.2 `tool_choice` (`none`/`auto`/`required`/funzione forzata) con vincolo GBNF dal dialetto attivo, `parallel_tool_calls: false` con la scelta forzata — **fatti** (grammatica che segue lo schema dei parametri, round trip con i parser dei 4 dialetti, 400 su nome sconosciuto, `tools` mancanti o conflitto con `response_format`/`grammar`); `strict: true` in modalità `auto` resta fuori: serve nel motore una grammatica che parte al primo marcatore (backlog); prova con un modello reale ancora da fare
- [x] P1.3 `max_completion_tokens` (già presente), ruolo `developer` → `system` se il template non lo conosce, messaggi `role: "tool"` (contenuto stringa, blocchi di testo, oggetto o null), `assistant` con `tool_calls` + `reasoning_content`/`reasoning` nei turni successivi (tenuto se il template lo rende, tolto altrimenti), `stream_options.include_usage` con tool call e thinking — `rustico-server/src/messages.rs`; provato solo con template di prova, non con un client reale
- [x] P1.4 OpenWebUI: metadati in `/v1/models` (`context_length`, `capabilities`, `status`), `--cors-origin` (spento di default, D-054), accettata anche `x-api-key`, protezione dello slot caldo con `--parallel ≥ 2` (scelta dello slot con meno token da perdere); prefix cache con immagini anche su L2 disco (test di riavvio); con `--parallel 1` la conversazione sopravvive solo se la prefix cache è attiva (`--prefix-cache-ram`, di default spenta); MTP dopo un'immagine: la voce del piano è superata, la speculazione con immagini funziona ed è già provata su B60 (nessun ripiego)
- [~] Test con payload di OpenWebUI, OpenCode, Goose e `dsh` (multi-turno, tool call paralleli, `tool_choice: required`, `reasoning_content`, SSE) — **fatti** 7 test end to end in `rustico-server/src/client_compat.rs` (template Qwen4 vero, modello a copione, payload ricostruiti dal comportamento documentato dei client); **manca** la prova manuale con i client veri e un modello reale

**Uscita:** i quattro client lavorano su Qwen4 senza proxy né adattamenti.

### M18 (P2) — Endpoint Anthropic nativo per Claude Code
- [x] P2.1 `rustico-server/src/anthropic.rs`: `POST /v1/messages` (SSE e JSON), `POST /v1/messages/count_tokens`, `x-api-key` (già in `auth`; `anthropic-version` ignorato), errori nel formato Anthropic per le richieste che passano da qui (un 401 del controllo chiave resta nel formato OpenAI); solo senza router, con `--router` `/v1/messages` va al proxy
- [x] P2.2 Traduzione richieste: `system` (stringa o blocchi), blocchi `text`/`image` (base64 o URL)/`tool_use`/`tool_result`/`thinking`, `tools` + `tool_choice` (`any` → `required`, `tool` → forzata, `disable_parallel_tool_use`), `thinking.budget_tokens` con chiusura del blocco a opera del server (meccanismo `reasoning_budget` esistente). **Non fatto**: `cache_control` non forza un checkpoint nella prefix cache (la cache tiene già i blocchi da sola; servirebbe toccare lo scheduler); `document` e i tool lato server di Anthropic sono rifiutati/ignorati
- [~] P2.3 Streaming SSE Anthropic: `message_start`, `ping`, `content_block_start/delta/stop` (thinking, text, tool_use con `input_json_delta`), `message_delta` con `stop_reason` e `usage` (`cache_read_input_tokens` da `timings.cache_n`, `cache_creation_input_tokens` se c'è un `cache_control`), `message_stop`, `ping` ogni 10 s di silenzio; chiusura del client → l'inner stream cade e lo slot viene cancellato dal meccanismo esistente. **Scostamento**: i numeri di `usage` arrivano nel `message_delta` finale, `message_start` ha zeri (il prompt non è ancora valutato); **non provati**: ping reale dopo 10 s e cancellazione con un modello vero
- [~] Test di protocollo (sequenza e indici dei blocchi, un test per scenario di Claude Code in `client_compat.rs`, 5 unitari in `anthropic.rs`) **fatti**; **manca** la sessione reale con Claude Code (read/grep/edit/bash multi-step, cache hit sui turni successivi, Ctrl-C)

**Uscita:** `ANTHROPIC_BASE_URL=http://127.0.0.1:8182 claude` funziona su Qwen4 senza proxy esterni.

### M19 (P3) — Multi-modello in stile `llama-swap` (`--config models.yaml`)
- [x] P3.1 `rustico-cli/src/config_yaml.rs`: `server`, `groups` (`swap`, `backend`, `device`), `models` (path, splits, mmproj, alias, parametri di serving, `ttl_s`, `pinned`), `routes` con default di richiesta, `upstreams` (assorbe `router.toml`); `rustico config check` con stima VRAM via `rustico_moe::plan`
- [x] P3.2 (provato: `docs/bench/2026-12-21-model-swap-3060.md`; progetto in `docs/adr/ADR-008-model-manager.it.md`, da approvare) `rustico-server/src/manager.rs`: `ModelManager` da 1 a N modelli; swap deterministico (drain delle richieste, salvataggio `expert_stats`/`engram_stats`, drop completo di `Scheduler`/`Model`/`Backend`, verifica VRAM libera, caricamento del successivo); coalescing delle richieste durante il load; `serve --model` = manager con 1 modello `pinned`
- [x] P3.3 `/v1/models` con stato live, `/api/models`, `POST /api/models/load|unload` (nome nel body), `POST /api/config/reload` (solo route; il resto va in `restart_needed`), pagina `/models` con badge di stato e barre di memoria per gruppo. Selettore del modello nella dashboard e nel playground (header `X-Rustico-Model`)

**Uscita:** swap A → B → A su RTX 3060 6 GB senza leak (picco VRAM identico dopo 10 swap), stats salvate e ripristinate, richieste parallele durante lo swap, hot-reload, CLI esistente invariata.

### M20 (P4) — Architetture multi-MoE e ibride in `rustico-model` (CPU + GPU: SYCL, CUDA, Vulkan)
> **Implementata su CPU e su tutte le GPU (`--sycl`, `--vulkan`, CUDA) tramite motore universale `<B: Backend>` senza toccare il percorso caldo di `qwen4exp`, `nemochonk` o `minicpm` (2026-12-28).** Il dispatch per architettura avviene una sola volta al caricamento (`run`/`bench`/`serve`); nessuna modifica ai kernel CUDA/SYCL/Vulkan esistenti. Restano futuri i golden test contro llama.cpp su GGUF reali di `qwen3moe`/`deepseek2`/`mixtral`/`lfm2`/`inkling2` (non presenti sul disco locale).
- [x] P4.0 `enum Arch` da `general.architecture` in `rustico-model/src/arch.rs` (`qwen4exp`, `nemochonk`, `minicpm`, `llama`, `qwen2`, `qwen3`, `qwen3moe`, `deepseek2`, `mixtral`, `lfm2`, `lfm2moe`, `inkling2`, `inkling2_loop`) + motore universale GPU `<B: Backend>` (`rustico-model/src/universal/`) cablato in `run`/`bench`/`serve` con `Forward` + `checkpoint`/`rewind`
- [x] P4.1 `qwen3moe` (**Qwen3-Coder-30B-A3B**): `GeneralMoeConfig` + `GeneralMoeCpu` (CPU veloce) + `GeneralMoeGpu<B>` su SYCL/CUDA/Vulkan con **`Backend::moe_ffn` nativo GPU** (kernel DPAS/XMX su B60, MMQ + cache esperti su CUDA 6 GB; GQA + QK-norm + router softmax top-k `norm_topk_prob`), test sintetico `prefill == decode` verde
- [x] P4.1b `qwen35moe` (**Qwen3.5 / Qwen3.6-35B-A3B**, 122B-A10B): `Qwen35MoeConfig` + `Qwen35MoeGpu<B>` su SYCL/CUDA/Vulkan/CPU (3:1 Gated DeltaNet + GQA con output gate + **`Backend::moe_ffn` nativo GPU** con shared expert gated e fallback automatico per `ffn_gate_up_exps` fuso), test sintetico `prefill == decode` verde (sia nativo che fuso)
- [x] P4.2 `deepseek2` (DeepSeek-V2/V3/R1, GLM-4.5-Air): MLA con cache del solo latente (`kv_lora_rank` + `rope_head_dim`) e RoPE decoupled, routing sigmoid + `exp_probs_b` + group-limited top-k, shared experts, leading dense layers su CPU (`GeneralMoeCpu`) e GPU (`GeneralMoeGpu<B>`), test sintetico `prefill == decode` verde
- [x] P4.3 Mixtral / GPT-OSS (`mixtral`): GQA + MoE, sliding window opzionale, softmax top-k su CPU e GPU (`GeneralMoeGpu<B>`), test sintetico `prefill == decode` verde
- [x] P4.4 Modelli densi compatti (`minicpm`, `llama`, `qwen2`, `qwen3`): CPU veloce (`MiniCpmCpu`) + GPU (`DenseGpu<B>` su SYCL/CUDA/Vulkan, `MiniCPM4-0.5B` verificato dal vivo a **131,5 tok/s** su B60 SYCL e **155,8 tok/s** su RTX 3060 CUDA; `MiniCPM4.1-8B-Q4_K_M` **23,8 tok/s** su B60 SYCL vs 3,95 CPU), QKV bias (`qwen2`), QK-norm (`qwen3`), `forward_hidden` per `/v1/embeddings`
- [x] P4.5 Liquid AI **LFM2 / LFM2.5** (`lfm2`, `lfm2moe`): `Lfm2Config` + `Lfm2Gpu<B>` su SYCL/CUDA/Vulkan/CPU (ShortConv causale 1D gated + GQA con QK-norm e NeoX RoPE + SwiGLU/MoE), test sintetico `prefill == decode` verde
- [x] P4.6 Thinking Machines Lab **Inkling 2** (`inkling2`, `inkling2_loop`): `Inkling2Config` + `Inkling2Gpu<B>` su SYCL/CUDA/Vulkan/CPU (Looped Transformer `core_start..core_end × n_passes`, Attention Residuals `mix`, loop `control` gates, 4× shortconv statiche + dinamiche `attn_k/v_conv_proj`, relative-position bias + sinks + L2 clip + `tau`, MoE `ffn_gate_up_exps` + `SiTU`, logit softcapping + unpadded vocab), test sintetico `prefill == decode` verde

**Uscita:** per ogni architettura golden test vs llama.cpp (top-1 ≥ 94%, KL, PPL) su CPU + CUDA (+ SYCL), bench salvato, swap `Qwen4 ↔ Qwen3-Coder-30B-A3B` via `models.yaml`.

### M21 (P5) — Suite E2E e documentazione
- [x] (payload in `src/client_compat.rs`, già di M17/M18; stress in `manager::tests`, con VRAM provata sulla 3060 in P3.2) `rustico-server/tests/client_compat.rs` con payload reali di Claude Code, OpenCode, Goose, `dsh`, OpenWebUI; stress test di swap concorrente con controllo dei leak di VRAM
- [x] Guide di configurazione per i cinque client in `docs/GUIDA.it.md` e `docs/GUIDA.md` (§4c; impostazioni dei client non provate con i client veri); `docs/config.example.yaml` verificato con `config check` (0 errori, 1 avviso)
- [ ] Release 0.4.0 (bump versione, CHANGELOG, tag): da fare solo su richiesta; prima provare i client veri

**Uscita:** suite di compatibilità verde in CI (CPU) e guide pubblicate.

---

## Piano Vision & Speculative Multi-Modello (`docs/piano-vision-speculative-multimodello.md`)

Estensione di **Speculative Decoding** (M22) e **Vision multimodale (`--mmproj`)** (M23) a tutte le architetture supportate in `rustico-model/src/arch.rs` che non ne dispongono ancora, mantenendo invariato il percorso caldo di `qwen4exp`, `nemochonk`, `minicpm` e `SyclInkling2`.
Ordine: **M22 S1 → M23 V1 → M23 V2 → M22 S2 → M23 V3–V5 / M22 S3**.

### M22 — Speculative Decoding universale e MTP multi-modello
- [x] S1 N-gram / Prompt-Lookup su `SyclInklingRunner`, `UniversalRunner` e `MiniCpmCpu`: `verify` batch multi-token, rollback puro GPU D2D su `SyclInkling2State`, `spec_restore` a costo zero sui modelli pure-KV (`Dense`/`Moe`/`MiniCpmCpu`/`GeneralMoeCpu`), cablaggio `--spec ngram` in `serve`/`run`; verificato bit-identico in greedy (`docs/bench/2026-12-30-m22-s1-ngram-speculative.md`: `Inkling-2-Mini` B60 **28,15 → 48,33 tok/s, 1,72×**; `MiniCPM4.1-8B` B60 **13,73 → 18,78 tok/s, 1,37×**)
- [x] S2 Draft-Model Speculative universale (`--draft-model <gguf>`, `--draft-device auto|gpu|cpu`): `DraftSpecRunner<T, D>` in `rustico-engine/src/draft_spec.rs`, verifica esatta greedy (`temp = 0`) e speculative sampling esatto (`temp > 0`), rollback sincronizzato `target` + `draft` con riuso del prefisso KV del draft a costo zero, cablato in `run` e `serve`; benchmark `MiniCPM4-0.5B → MiniCPM4.1-8B` (`docs/bench/2026-12-30-m22-s2-draft-model.md`: CPU **3,56 → 5,67 tok/s, 1,59×**, bit-identico su CPU e B60 SYCL)
- [x] S3 MTP nativo su `deepseek2` (DeepSeek-V3/R1, GLM-4.5-Air) e `qwen35moe` (Qwen3.5/3.6 MoE): `MtpHead` opzionale in `rustico-model/src/universal/mod.rs` (`blk.{n_layer}.{enorm,hnorm,eh_proj}` / `mtp.*`) integrato in `GeneralMoeGpu`, `Qwen35MoeGpu` e `UniversalRunner::{mtp_supported, mtp_draft}`

**Uscita:** `--spec ngram` attivo e bit-identico in greedy su tutti i modelli; `--draft-model` funzionante su CPU e GPU con benchmark salvato in `docs/bench/`.

### M23 — Vision multi-architettura e multi-backend (`--mmproj`)
- [x] V1 Completamento `inkling2v` su CUDA (`rustico-cuda/kernels/vision.cu` + `VitGpu::encode_inkling2v`), `Inkling2Gpu::forward_embeddings` (senza `tok_norm` sulle posizioni immagine) e `UniversalRunner::{media_supported, attach_media}` + `serve --mmproj` per CUDA / Vulkan / CPU
- [x] V2 Riuso `qwen3vl_merger` + aggiunta `qwen2.5vl_merger` / `qwen2vl_merger` (RMSNorm, SwiGLU, window attention `n_wa_pattern`, `mm.0`/`mm.1`) in `rustico-vision`, più `forward_with_media` + **mRoPE 3D** (contiguo e interleaved IMRoPE) in `Qwen35MoeGpu`, `GeneralMoeGpu` (`qwen3moe`) e `DenseGpu` (`qwen2`, `qwen3`) e `UniversalRunner::{media_supported, attach_media}` per Qwen3.5/3.6-VL, Qwen3-VL e Qwen2.5-VL
- [x] V3 Proiettore `lfm2` / `lfm3vl` (SigLIP2 NaFlex + pixel-unshuffle + `mm.input_norm` + MLP) in `rustico-vision` + `Lfm2Gpu::forward_with_media` + `UniversalRunner` per LFM2-VL / LFM2.5-VL
- [x] V4 Proiettore `minicpmv` (`resampler` Perceiver cross-attention + `minicpmv4_6`/`4_7`) in `rustico-vision` + `forward_with_media` in `MiniCpmCpu` (`rustico-cpu/src/minicpm.rs`) e `DenseGpu` per MiniCPM-V 4.x
- [x] V5 Proiettore `pixtral` (RMSNorm + 2D RoPE interleaved + SwiGLU + `mm.patch_merger` + `v.token_embd.img_break`) in `rustico-vision` + `DenseGpu::forward_with_media` + placeholder `[IMG]` / `<image>` in `rustico-server` per modelli vision su architettura `llama` (Pixtral / Mistral-Small-3.1). *(Nota: `nemochonk`, `deepseek2` e `mixtral` sono architetture testuali senza `mmproj` ufficiale)*

**Uscita:** per ogni proiettore, implementazione CPU di riferimento verificata contro `llama.cpp` (`tools/mtmd/`), accelerazione GPU SYCL/CUDA, `rustico describe` e `rustico serve --mmproj` verdi.

---

## Backlog (non pianificato)
- [x] Grammar / JSON schema constrained decoding — `rustico-engine::grammar` (GBNF su byte, convertitore JSON schema, maschere per stato in cache), `response_format` / `json_schema` / `grammar` nelle API, thinking spento di default per le richieste vincolate; provato sulla B60 (Q4_K): JSON valido, 64 tok/s a stati noti (2026-12-19). Non fatto: `--grammar`/`--json-schema` in `rustico run`, `pattern` e `format` dello schema, classi con caratteri non ASCII
- [x] Embeddings / reranking endpoint — `/v1/embeddings` (stato nascosto dell'ultimo token, `Logits::Hidden`) e `/v1/rerank` (sì/no per documento); provato sulla RTX 3060 Q4_K: rerank corretto, embeddings poco discriminanti (coseno 0,763 vs 0,762) — per la ricerca serve un modello dedicato dietro il router (2026-12-19)
- [ ] Multi-GPU (pipeline per layer, esperti distribuiti)
- [~] Supporto altre architetture MoE (DeepSeek, GLM, gpt-oss, Mixtral) — pianificato in M20 (P4)
- [ ] Quantizzazione on-the-fly degli esperti (es. ricompressione per la cache VRAM) — misurato, non implementato: raddoppiare gli slot (13→27/layer) moltiplica il decode ×3,2 sulla 3060 (`docs/bench/2026-12-19-expert-cache-size-3060.md`); prima serve la perplexity Q4_K vs formato basso sullo stesso testo
- [ ] Placement "channel-aware": misurare la banda di ogni hugepage da 2 MB e mettere gli esperti più usati nelle pagine in zona dual channel (utile solo con DIMM asimmetriche)
- [ ] LoRA a runtime
- [~] Multimodale: vedi M15
- [x] Livelli di reasoning effort (xhigh/high/low/off) via chat template — già in `--reasoning-effort` e nel campo `reasoning_effort` delle richieste (alias OpenAI none/minimal/medium); chiuso il 2026-12-19 con il test `reasoning_efforts_are_rendered_and_conflicts_refused` (i quattro livelli, `off` chiude `<think>`, impostazioni in conflitto rifiutate)
