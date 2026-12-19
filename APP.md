# APP.md — Specifiche di `rustico`

> Motore di inferenza LLM scritto in Rust, per Linux, ottimizzato per modelli MoE
> su hardware consumer: esperti in RAM, attention ed esperti "caldi" in VRAM.
> Ispirazione: llama.cpp (ggml / llama-server), strata, ktransformers, vLLM (paged KV).

---

## 1. Obiettivi

| # | Obiettivo | Criterio di accettazione |
|---|-----------|--------------------------|
| O1 | Offloading MoE ibrido: esperti in RAM, attention + parti dense + esperti attivi/caldi in VRAM | Il modello target gira con ≤ 6 GB VRAM e ≤ 32 GB RAM |
| O2 | Supporto GGUF, modello di riferimento **Qwen4-35B-A3B** | Logit entro tolleranza vs llama.cpp (vedi §10) |
| O3 | Backend CUDA ottimizzato, architettura pronta per altri backend (ROCm/HIP, Vulkan, Metal) | Trait `Backend` senza tipi CUDA nelle API pubbliche |
| O4 | Cache in RAM e su disco: prefix/KV cache + n-gram cache; speculative decoding n-gram e MTP | Speedup misurabile in decode su prompt ripetitivi / codice |
| O5 | Contesto lungo su hardware limitato: **64k** sulla GPU da 6 GB (oltre solo con KV in RAM, opzionale) | 64k token su GPU 6 GB senza OOM con cache esperti ≥ 2.5 GB |
| O9 | **Decode ≥ 40 tok/s @ 64k** sul quant di riferimento **GSQ-RCO-IQ3_XXS** (D-013) sulla macchina di riferimento | `rustico bench` batch 1, profilo Performance: ≥ 40 tok/s con MTP, ≥ 35 tok/s senza speculative (baseline llama.cpp: 30.1) |
| O6 | Dashboard web: decode tok/s, prefill tok/s, memoria, cache hit, playground | Pagina servita dal binario stesso, aggiornamento live |
| O7 | Routing verso altri motori (llama.cpp, vLLM, Ollama, API OpenAI-compatibili) | Richieste instradate per nome modello/regole, con fallback |
| O8 | Dockerfile | Immagine multi-stage CUDA, `docker run --gpus all` funzionante |

### Non-obiettivi (per ora)
- Training / fine-tuning.
- Multi-GPU tensor parallel (prevedere solo i punti di estensione).
- Windows / macOS (solo Linux x86_64; aarch64 opzionale in futuro).
- Formati diversi da GGUF (safetensors eventualmente più avanti).

---

## 2. Hardware di riferimento (macchina di sviluppo)

| Risorsa | Valore |
|---------|--------|
| GPU | NVIDIA GeForce RTX 3060 Laptop, **6 GB** VRAM, Ampere sm_86, driver 595.x |
| RAM | ~38 GB DDR4 2933 MT/s (moduli da 3200, probabilmente asimmetrici): ~47 GB/s teorici, **~19 GB/s misurati** in lettura, **~14.6 GB/s effettivi** sugli esperti in llama.cpp (`docs/bench/hw.md`, `docs/budget-decode.md`) |
| CPU | 16 thread (AVX2 garantito; AVX-512 da rilevare a runtime) |
| Bus | PCIe laptop: **6.3–6.8 GB/s** H2D pinned misurati |

Tutte le scelte di design devono funzionare **su questa macchina**. Configurazioni più
grandi (24 GB VRAM, 128 GB RAM) sono un caso facile dello stesso design.

---

## 3. Il modello target: Qwen4-35B-A3B

Fonti (lette il 2026-12-09): `Qwen/Qwen4-35B-A3B` (`config.json` + model card) e
`unsloth/Qwen4-35B-A3B-GGUF` (model card, file list). Architettura GGUF: **`qwen4exp`**
(tag HF `qwen4_moe`). Il codice **non hardcoda** questi valori: li legge dai metadata GGUF;
la tabella serve per dimensionare il design.

> ⚠️ I dettagli esatti di Engram (hashing n-gram, gating), hyper-connections e indexer della
> sparse attention vanno ricavati dall'implementazione di riferimento
> (`transformers` `modeling_qwen4_moe.py` e il supporto `qwen4exp` in llama.cpp) in M0.

### 3.1 Iperparametri (da `config.json`)

| Voce | Valore |
|------|--------|
| Parametri | 35B (trasformer) + **20B embedding n-gram (Engram)** + 2B MTP = 57B; ~3B attivi/token |
| Layer | 40, layout `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))` |
| Hidden | 2048, RMSNorm eps 1e-6, SiLU |
| MoE | 256 esperti, 8 routed + 1 shared, intermediate 512 (routed e shared) |
| Gated DeltaNet (30 layer) | 16 head QK, 32 head V, head dim 128, conv kernel 4, stato in f32 |
| Sparse Attention (10 layer: 3,7,…,39) | 16 Q head, **2 KV head**, head dim 256, output gate sigmoid |
| Indexer (sparse attn) | MQA 4 head query / 1 head key, head dim 128, compress ratio 4, **budget 2048 token** (512 blocchi) |
| RoPE | mRoPE interleaved, sezioni [11,11,10], partial rotary 0.25 (64 dim su 256), θ = 1e7 |
| Gated residual (hyper-connections) | 4 rami, bottleneck low-rank 256 |
| Engram (n-gram embedding) | bigrammi/trigrammi, 10M righe, 8 head per n-gram, iniettato al **layer 2** (conv kernel 4) |
| MTP | 1 layer (full attention + MoE), addestrato multi-step; nel repo GGUF come file `mtp-*` separato (Q6_K 1.8 GB) |
| Vocabolario | 248 320, `lm_head` non condivisa con l'embedding |
| Contesto nativo | **1 048 576** token |
| Vision | encoder 27 layer in `mmproj-*.gguf` separato; **implementato in M15** (sperimentale): `rustico-vision`, encoder GPU con ripiego CPU, immagini `image_url` (data URL) nel server |

### 3.2 Conseguenze per il design
- **Attention ibrida confermata**: 30 layer DeltaNet a stato fisso + 10 layer di sparse attention.
  Con 2 KV head × 256, la KV cache costa **~20 KB/token in f16** (10 KB in q8_0).
- **Sparse attention**: in decode ogni layer legge solo **2048 token di KV** selezionati
  dall'indexer, più le chiavi compresse dell'indexer (1/4 dei token, 128 dim). Il costo del decode
  resta quasi costante con il contesto: i contesti lunghi diventano un problema di **capacità**,
  non di banda. La KV può stare in RAM e se ne caricano solo i blocchi selezionati.
- **Engram**: tabella da 20B parametri consultata solo per lookup (poche righe per token, indici
  noti appena il token è campionato) → candidata naturale a **disco (mmap NVMe) + cache in RAM**.
- **Hyper-connections**: lo stream residuo ha 4 rami → attivazioni ×4 e piccole matmul low-rank
  in più per layer, da fondere nei kernel di norm/residual.
- **MTP con MoE proprio**: anche il drafter usa esperti → stesso schema di offload.

### 3.3 File GGUF e budget di memoria

Dimensioni dei quant unsloth (file principale, include Engram; MTP separato):
UD-IQ2_M 26.6 GB · UD-Q3_K_XL 30.9 GB · UD-IQ4_XS 32 GB · **UD-Q4_K_S 34.2 GB** · **UD-Q4_K_M 35.2 GB** · Q8_0 60 GB.

Quant di riferimento (D-013): **GSQ-RCO-IQ3_XXS** — split 1 da 14.47 GiB (esperti IQ1_M…IQ3_S per
layer, resto BF16/Q8_0/Q4_K–Q6_K, MTP incluso come `blk.40`) + split 2 con la tabella Engram Q8_0
(20.27 GiB). Dump in `docs/model-qwen4-35b-a3b.md`. Motivo (rivalutato con l'header reale di
UD-Q4_K_M e l'hit rate misurato, `docs/budget-decode.md` §6): tetto teorico @64k 68–83 tok/s per
GSQ-RCO contro 35–42 per UD-Q4_K_M (esperti 630 MB/token a ~5 bpw, pesi VRAM 2.56 GB, meno cache).
UD-Q4_K_M resta il quant "di qualità" con target relativo (≥ +25% su llama.cpp). Qualità misurata
in M2 contro UD-Q8_K_XL (wikitext-2, 25 500 token, `docs/bench/2026-12-09-quant-quality.md`):
GSQ-RCO-IQ3_XXS PPL +1.85%, KL media 0.152, top-1 uguale 85%; UD-Q4_K_M +0.31%, 0.048, 91%.
Costo di qualità accettato per il tetto di velocità ~2× (D-013 confermata dopo la misura). Nel file
UD-Q4_K_M la tabella Engram è IQ4_NL (10.7 GiB).
Il testo sotto sui quant unsloth è la stima originale, mantenuta per confronto. Sulla macchina di riferimento (~32 GB di RAM libera)
**nessuno dei due sta tutto in RAM**: la tabella Engram va lasciata su disco (mmap) con una
cache LRU in RAM.

Budget reale per GSQ-RCO-IQ3_XXS a **64k** (da `rustico inspect`, vedi `docs/budget-decode.md`):
esperti routed 11.3 GiB (+0.45 MTP) in RAM; Engram 20.3 GiB su disco; `token_embd` BF16 0.95 GiB in
RAM; pesi in VRAM ~1.9 GB; KV q8_0 ~0.65 GB; **cache esperti ~2.3 GB** (~20% dei byte degli esperti).

Stima originale per UD-Q4_K_M a 64k (superata):

| Componente | Dove | Stima |
|------------|------|-------|
| Esperti routed (40 × 256 × ~1.9 MB) | RAM anonima con hugepages (copia dal GGUF all'avvio) + staging pinned | ~19–20 GB |
| Engram n-gram embedding (20B param) | **disco NVMe (mmap) + cache LRU in RAM** | ~10–12 GB su disco |
| DeltaNet, sparse attention, indexer, norm, router, shared expert, hyper-conn. | VRAM | ~0.9–1.3 GB |
| `lm_head` (248k × 2048) | VRAM | ~0.4 GB |
| Embedding token | RAM (lookup su CPU) | ~0.3–0.5 GB |
| MTP (attention + shared in VRAM, esperti in RAM) | VRAM / RAM | ~0.1 GB / ~1.7 GB |
| Contesto CUDA / driver | VRAM | ~0.35 GB |
| KV sparse attention @ 64k | VRAM | **~0.65 GB (q8_0)** / 1.3 GB (f16) / 0.33 GB (q4_0) |
| Chiavi indexer @ 64k | VRAM | ~20 MB |
| **Cache esperti caldi** | VRAM | **budget residuo ≈ 2.8–3 GB** (~15% degli esperti, hit rate atteso 30–40%) |
| Stati DeltaNet | VRAM | ~65 MB per sequenza (f32) |
| Workspace / attivazioni (×4 per hyper-conn.) | VRAM | ~0.3–0.6 GB (prefill a chunk) |

---

## 4. Architettura

```
┌──────────────────────────────────────────────────────────────────────┐
│ rustico-server (axum)                                                │
│  ├─ API OpenAI-compatibile  /v1/chat/completions, /v1/completions,   │
│  │                          /v1/models, /v1/embeddings (opz.)         │
│  ├─ API llama.cpp-like      /completion, /tokenize, /health, /props  │
│  ├─ Router  ── backend locale | upstream HTTP (llama.cpp/vLLM/Ollama) │
│  ├─ Dashboard web (asset embedded) + /api/metrics (SSE) + /metrics   │
│  └─ Playground                                                        │
├──────────────────────────────────────────────────────────────────────┤
│ rustico-engine                                                        │
│  ├─ Scheduler (continuous batching, chunked prefill, priorità)        │
│  ├─ Sessioni / slot, sampler, grammar (opz.), stop sequences          │
│  └─ Speculative: drafter n-gram | MTP → verify batch → accept/rollback│
├──────────────────────────────────────────────────────────────────────┤
│ rustico-model           grafo per architettura (qwen-moe ibrido, …)   │
│ rustico-moe             placement esperti, cache VRAM, CPU/GPU split  │
│ rustico-kv              KV paginato, stati ricorrenti, prefix cache   │
│                          a livelli VRAM → RAM → disco                 │
│ rustico-spec            n-gram cache (RAM+disco), MTP drafter         │
├──────────────────────────────────────────────────────────────────────┤
│ rustico-backend (trait) ── rustico-cuda   (cudarc + kernel .cu/PTX)   │
│                        └─ rustico-cpu    (SIMD AVX2/AVX-512, rayon)   │
│                        └─ [futuri: rocm, vulkan]                      │
├──────────────────────────────────────────────────────────────────────┤
│ rustico-gguf (parser, mmap, metadata) · rustico-quant (formati ggml)  │
│ rustico-tokenizer (BPE da metadata GGUF) · chat template (minijinja)  │
└──────────────────────────────────────────────────────────────────────┘
```

### 4.1 Workspace Cargo

```
rustico/
├─ Cargo.toml                 (workspace)
├─ crates/
│  ├─ rustico-gguf/           parser GGUF v2/v3, mmap, tensor index, metadata tipizzati
│  ├─ rustico-quant/          blocchi Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/… + dequant di riferimento
│  ├─ rustico-backend/        trait Backend, Buffer, Stream, Event, DeviceInfo
│  ├─ rustico-cpu/            kernel CPU (matvec quantizzato, MoE expert FFN, softmax, norm)
│  ├─ rustico-cuda/           kernel CUDA, build.rs → PTX/cubin, cuBLAS, memory pool
│  ├─ rustico-tokenizer/      BPE byte-level, special tokens, chat template
│  ├─ rustico-kv/             paged KV, quantizzazione KV, stati ricorrenti, prefix cache
│  ├─ rustico-moe/            router top-k, expert placement, cache LRU/LFU in VRAM, prefetch
│  ├─ rustico-model/          blocchi + grafo per architettura, caricamento pesi
│  ├─ rustico-spec/           n-gram cache, MTP, verifica e rollback
│  ├─ rustico-sycl/           backend Intel Xe2 (SYCL/oneAPI, C++ in `cpp/`): modello intero sul dispositivo (M13)
│  ├─ rustico-vulkan/         backend Vulkan (shader con shaderc), usato su Intel prima di SYCL (M12)
│  ├─ rustico-vision/         mmproj, preprocessing immagini, encoder CPU di riferimento (M15)
│  ├─ rustico-engine/         scheduler, sampler, sessioni, metriche
│  ├─ rustico-server/         HTTP API, router, dashboard
│  └─ rustico-cli/            binario `rustico` (serve, run, bench, inspect, perplexity, quantize, tune, hw, …)
├─ web/                       sorgenti dashboard (HTML/JS/CSS leggeri, niente build Node obbligatoria)
├─ kernels/                   sorgenti .cu condivisi (inclusi da rustico-cuda/build.rs)
├─ tests/golden/              riferimenti generati con llama.cpp
├─ docker/                    Dockerfile (CUDA), Dockerfile.intel (SYCL), compose, override del volume modelli
├─ scripts/                   build.sh, package-release.sh (deb/tar.gz/zip), bench e controlli
├─ .github/workflows/         ci.yml (CPU) e release.yml (pacchetti e GitHub Release)
└─ docs/                      ADR, note di design, benchmark
```

### 4.2 Astrazione backend

```rust
pub trait Backend: Send + Sync {
    type Buffer: DeviceBuffer;
    type Stream: DeviceStream;
    fn info(&self) -> &DeviceInfo;
    fn alloc(&self, bytes: usize, kind: MemKind) -> Result<Self::Buffer>;
    fn upload_async(&self, dst: &Self::Buffer, src: &PinnedSlice, s: &Self::Stream) -> Result<()>;
    // operazioni ad alto livello, non singoli kernel:
    fn rms_norm(&self, …); fn matmul_q(&self, …); fn rope(&self, …);
    fn attention(&self, …); fn delta_net(&self, …); fn moe_ffn(&self, …);
    fn sample(&self, …);
}
```
- Le op sono a granularità "layer-friendly" per permettere fusioni specifiche del backend.
- Nessun tipo `cudarc` fuori da `rustico-cuda`.
- La CPU è anch'essa un `Backend` (usata per esperti cold e come riferimento).

---

## 5. MoE offloading (cuore del progetto)

### 5.1 Placement
- **VRAM (residenti)**: embedding-out (`lm_head`), attention / linear attention, norm, router (gate),
  shared expert, KV cache, stati ricorrenti.
- **RAM**: tutti gli esperti routed, letti via `mmap` del GGUF (zero-copy) + copia opzionale in
  memoria **pinned** (`cudaHostAlloc`) per trasferimenti DMA veloci. `mlock` opzionale.
- **Disco + cache RAM**: tabella Engram (vedi §7.2), mai bloccata in memoria.
- **Cache esperti in VRAM**: slab di dimensione fissa (ogni esperto ha stessa dimensione nello stesso
  layer) gestita con politica **LFU con decadimento** + statistiche di frequenza persistite
  (file `.rustico/expert-stats.bin`) per un warm-up "caldo" al riavvio.

### 5.2 Decode (batch piccolo)
Per ogni layer MoE:
1. GPU calcola router → top-k esperti + pesi (copiati su host, ~poche decine di byte).
2. Esperti **in cache VRAM** → calcolati su GPU.
3. Esperti **non in cache** → calcolati su **CPU** (matvec quantizzato AVX2 multi-thread) leggendo
   direttamente dalla RAM; contemporaneamente la GPU procede con gli esperti in cache.
4. Somma pesata dei contributi (l'output CPU, 1 vettore hidden, viene caricato su GPU).
5. Opzionale: aggiornamento cache asincrono (upload dell'esperto mancato su stream dedicato,
   se la policy lo ritiene "caldo").

Motivazione: in decode, trasferire un esperto via PCIe costa più che calcolarlo in CPU
(la CPU legge dalla RAM a 40–60 GB/s, il PCIe laptop offre ~10 GB/s). Va **misurato** in M0/M4
e la soglia CPU-vs-upload resta un parametro auto-calibrato.

### 5.3 Prefill (batch grande)
- Con molti token, quasi tutti gli esperti vengono attivati: conviene **streammare** gli esperti
  di ogni layer su GPU (double/triple buffering su stream separati, upload layer *L+1* mentre si
  calcola *L*) e usare GEMM su GPU (grouped GEMM per esperto).
- Soglia `prefill_gpu_min_tokens` (auto-calibrata): sotto la soglia si usa il percorso decode.
- Chunked prefill (es. 512–2048 token per chunk) per limitare le attivazioni in VRAM.

### 5.4 Ottimizzazioni previste
- Prefetch speculativo degli esperti del layer successivo (predizione dal router corrente /
  statistiche di co-attivazione).
- Pinning dei thread CPU, NUMA-aware dove presente, pool di thread dedicato (no rayon globale
  nel percorso caldo, per latenza prevedibile).
- Kernel CPU che lavorano direttamente sui blocchi quantizzati GGUF (niente dequant completo).
- CUDA graphs per il decode quando la forma è stabile.

### 5.5 Leve per l'obiettivo 40 tok/s su DDR4 (in ordine di impatto)
Misurato su llama.cpp: la parte CPU vale **~79%** del tempo per token: ogni punto di efficienza
della banda RAM si traduce quasi direttamente in tok/s.
1. **Kernel CPU ≥ 80% della banda RAM misurata** (llama.cpp tipicamente 65–75%): matvec Q4_K/Q6_K
   AVX2 con prefetch software, tiling per esperto, riduzione senza false sharing.
2. **Esperti in memoria anonima con hugepages** (THP `MADV_HUGEPAGE` o hugetlbfs), copiati dal
   GGUF all'avvio, invece di mmap a pagine da 4 KB: riduce i TLB miss su 19–20 GB letti in modo sparso.
3. **Sync GPU↔CPU < 30 µs per layer**: CUDA graphs per i segmenti GPU, output del router scritto in
   memoria host mappata (zero-copy), thread CPU in spin-wait breve invece di park/unpark.
4. **Thread CPU = core fisici che saturano la banda** (tipicamente 6–8 su 16 thread logici),
   calibrati all'avvio; i restanti per I/O Engram e server. Evita throttling termico inutile.
5. **Cache esperti più grande possibile**: KV q8_0 (o q4_0) a 64k, `lm_head` in VRAM, workspace minimo.
6. **MTP attivo di default** per coprire il margine residuo (+15–35%).

---

## 6. Contesti lunghi (obiettivo 64k in VRAM, oltre opzionale con KV in RAM)

Qwen4 ha contesto nativo di 1M e la sparse attention rende il decode quasi indipendente dalla
lunghezza: il vincolo è **dove tenere la KV**, non la banda. Sulla GPU da 6 GB l'obiettivo è
**64k con KV interamente in VRAM** (q8_0, ~0.65 GB), per lasciare ~3 GB alla cache esperti
e raggiungere O9. I contesti più lunghi sono una modalità opzionale (punto 4), a costo di decode.

1. **Paged KV cache** con blocchi da 4 token allineati all'indexer (512 blocchi = budget 2048 token),
   raggruppati in pagine più grandi per l'allocazione.
2. **KV quantizzata**: f16 / q8_0 / q4_0 per K e V separatamente (`--cache-type-k/v`).
3. **Indexer su GPU**: le chiavi compresse dell'indexer (piccole) restano sempre in VRAM; top-k
   dei blocchi per layer con kernel dedicato.
4. **KV a livelli**: blocchi recenti/caldi in VRAM, il resto in **RAM pinned**; dopo la selezione
   dell'indexer si caricano solo i blocchi mancanti (≤ 2048 token × 10 layer ≈ 40 MB in q8 nel
   caso peggiore, molto meno con una cache dei blocchi selezionati di recente).
   Alternativa: sparse attention su CPU per i blocchi in RAM + merge log-sum-exp.
5. **Prefill**: FlashAttention tile-based con maschera sparsa dell'indexer, chunked prefill.
6. **Layer DeltaNet**: stato fisso, nessun costo KV.
7. Stima preventiva della memoria all'avvio (`rustico inspect --ctx 65536`) con piano di placement.

Capacità sulla macchina di riferimento: **64k con KV tutta in VRAM (obiettivo)**; ~160k in VRAM
sacrificando ~1 GB di cache esperti; oltre, con KV in RAM (milestone opzionale).

---

## 7. Cache e speculative decoding

### 7.1 Prefix / KV cache a livelli
- **L0 VRAM**: blocchi KV attivi (paged), condivisione copy-on-write tra sessioni con prefisso comune.
- **L1 RAM**: blocchi evicted, indicizzati da hash del prefisso di token (radix tree / hash chain per blocco).
- **L2 disco**: file per prefisso (`~/.cache/rustico/kv/<model-hash>/…`), formato versionato,
  compressione opzionale (zstd), con stati ricorrenti salvati a **checkpoint** (per i modelli
  ibridi lo stato DeltaNet si può riusare solo esattamente alla posizione del checkpoint).
- API: `POST /slots/{id}?action=save|restore` stile llama.cpp + riuso automatico del prefisso.

### 7.2 Engram: cache dell'embedding n-gram (RAM + disco)
Qwen4 ha una tabella **Engram** di 20B parametri (bigrammi/trigrammi hashati, 8 head per n-gram)
iniettata al layer 2. È consultata solo per lookup → non serve in VRAM.
- **L2 disco**: il tensore resta nel GGUF su NVMe, letto via `mmap`/`pread` (o `io_uring`).
- **L1 RAM**: cache LRU/LFU delle righe (o delle pagine da 4 KB), budget configurabile
  (`--engram-ram-cache 4G`); statistiche persistite per il warm-up.
- **L0 VRAM** (opzionale): poche righe molto frequenti.
- **Prefetch**: gli indici n-gram del token *t+1* sono noti appena il token è campionato →
  le letture partono subito e si sovrappongono al calcolo dei layer 0–1.
  In prefill gli indici sono tutti noti in anticipo → letture batch ordinate.
- Modalità `--engram-in-ram` per macchine con RAM sufficiente.

### 7.3 N-gram speculative (lookup decoding)
- Tre livelli come in llama.cpp lookup: **contesto** (sessione corrente), **dinamico** (accumulato
  tra richieste, in RAM), **statico** (file su disco costruito da corpus, es. codice del progetto).
- Persistenza su disco a intervalli e allo shutdown.
- Drafter: dato l'ultimo n-gram (n=1..4), propone fino a `draft_max` token.

### 7.3b MTP (multi-token prediction)
- Qwen4 ha 1 layer MTP (full attention + MoE, addestrato multi-step) distribuito come file
  GGUF separato (`mtp-*`): caricamento opzionale con `--mtp <file>` (o dal file principale se presente).
- Il drafter riapplica il layer MTP k volte (multi-step) per proporre 1..k token; i suoi esperti
  seguono lo stesso schema di offload (cache VRAM / CPU).
- Combinabile con n-gram (scelta del draft più lungo / più probabile).

### 7.4 Verifica e rollback
- I token draft vengono verificati in un unico forward batch; accept con sampling coerente
  (greedy esatto; speculative sampling standard per temperatura > 0).
- **KV**: rollback = troncamento logico dei blocchi.
- **Stati ricorrenti** (layer lineari): serve salvare lo stato per ogni posizione draft
  (o ricalcolarlo) → il kernel DeltaNet in modalità verify emette gli stati intermedi;
  si conserva quello dell'ultimo token accettato.
- Con MoE offload, il batch di verifica attiva più esperti: misurare se lo speedup netto è positivo
  e adattare `draft_max` dinamicamente in base al tasso di accettazione.

---

## 8. Server, API e dashboard

### 8.1 API
- OpenAI-compatibile: `/v1/chat/completions` (stream SSE, tools/function-calling via template),
  `/v1/completions`, `/v1/models`.
- Tool calling: con `tools` nella richiesta il server legge la sintassi nativa di Qwen4
  (`<function=…>`) e risponde con `tool_calls` OpenAI, anche in streaming (ADR-007).
- Output strutturato: `response_format` (`json_schema`, `json_object`), `json_schema` e `grammar` GBNF.
- `/v1/embeddings` e `/v1/rerank`; ragionamento (`reasoning_content`, `--reasoning*`).
- llama.cpp-compatibile (sottoinsieme): `/completion`, `/tokenize`, `/detokenize`, `/health`,
  `/props`, `/slots`.
- Sampling: temperature, top-k, top-p, min-p, repeat/presence/frequency penalty, seed,
  logit bias, stop; grammar/JSON schema in milestone successiva.
- Autenticazione opzionale con API key (`--api-key`).

### 8.2 Metriche
- `/metrics` Prometheus: tok/s prefill e decode, TTFT, ITL, coda richieste, VRAM/RAM usate,
  hit rate cache esperti, hit rate prefix cache, acceptance rate speculative, trasferimenti PCIe.
- `/api/stats/stream` SSE per la dashboard (campionamento 1 Hz + eventi per richiesta).

### 8.3 Dashboard web
- Servita dal binario (`rust-embed`), nessuna dipendenza Node a runtime; JS vanilla + una libreria
  grafica leggera vendorizzata (es. uPlot).
- Pannelli: **velocità decode/prefill** (grafici live), TTFT, memoria (VRAM/RAM/pinned),
  **heatmap esperti** (layer × esperto: residenza in cache e frequenza), slot attivi,
  cache hit, speculative acceptance, log richieste.
- **Playground** stile llama.cpp: chat e completion grezza, parametri di sampling, streaming,
  visualizzazione token/s per richiesta, probabilità top-n per token (opzionale), scelta
  del backend di routing.

### 8.4 Router
- Config TOML: lista di `upstreams` (tipo, URL, API key da env, modelli esposti, peso, timeout).
- Regole: per nome modello (`model` nella richiesta), prefisso/alias, fallback ordinato,
  health check periodico, circuit breaker.
- Proxy trasparente per stream SSE; normalizzazione minima delle risposte.
- `/v1/models` aggrega locale + upstream.
- Le metriche distinguono locale vs upstream.

---

## 9. Configurazione e CLI

```
rustico serve  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --ctx 65536 \
               --vram-budget 5.5G --expert-cache 2.3G --cache-type-k q8_0 --cache-type-v q8_0 \
               --engram-ram-cache 4G --cpu-threads auto \
               --spec ngram,mtp --draft-max 8 --kv-disk-cache ~/.cache/rustico/kv \
               --router router.toml --host 0.0.0.0 --port 8080
rustico run    --model … -p "prompt"            # one-shot da terminale
rustico bench  --model … --pp 512,4096 --tg 128  # stile llama-bench, output JSON/markdown
rustico inspect --model … [--ctx N]             # metadata, tensori, piano memoria
rustico perplexity --model … --file wiki.test.raw
rustico hw                                      # dispositivi (CUDA, SYCL, Vulkan) e banda RAM
rustico quantize --src DIR --template GGUF --out FILE   # safetensors/AutoRound → GGUF
rustico tune / profiles                          # profili d'uso e taratura automatica
rustico serve --sycl N | --vulkan N              # GPU Intel (Arc / Xe2)
```
- Config anche da file `rustico.toml`; i flag CLI hanno precedenza; variabili `RUSTICO_*`.
- Logging con `tracing` (JSON opzionale).

---

## 10. Qualità e validazione

- **Correttezza numerica**: confronto con llama.cpp (stesso GGUF, stesso prompt), a due livelli:
  - *blocchi*: ogni blocco (norme, DeltaNet, sparse attention, hyper-connections, Engram, MoE, MTP)
    e ogni layer, partendo dalle attivazioni di llama.cpp, coincide entro tolleranze documentate
    nei test (≈1e-7 emulando l'arrotondamento delle attivazioni di ggml);
  - *logit end to end* sul corpus `tests/golden/logits` contro llama.cpp CPU (KV f32): le soglie
    sono **relative alla variabilità fra due implementazioni corrette**, misurata sullo stesso
    corpus come llama.cpp CUDA contro llama.cpp CPU (D-017): top-1 identico ≥ quello di llama.cpp
    CUDA − 2 punti (e comunque ≥ 90%), KL media ≤ 2× quella di llama.cpp CUDA. Soglie assolute
    (top-1 99%, KL < 0.01) non sono raggiungibili su questo modello nemmeno da llama.cpp contro se
    stesso (94.7% e 0.019 sul corpus, 2026-12-09);
  - perplexity su wikitext-2 entro ±1% di llama.cpp.
  - I backend (CUDA, offload) si confrontano anche con i logit del riferimento CPU, con lo stesso
    criterio relativo.
- **Test unitari** per ogni kernel: confronto con implementazione CPU di riferimento in f32.
- **Benchmark** riproducibili (`rustico bench`) salvati in `docs/bench/` con data e commit.
- Modelli piccoli per test veloci (un MoE piccolo GGUF + modelli sintetici generati dai test).

### Modello di stima del decode (batch 1)

Calibrato su llama.cpp (errore 0.1% su una misura indipendente); dettagli in `docs/budget-decode.md`.

```
t_token ≈ G + ctx(d) + sync + (1 − hit) · W_esperti / BW_cpu
```
- `W_esperti` = **378 MB/token** (GSQ-RCO-IQ3_XXS, layer 0–39); UD-Q4_K_M ~610 MB.
- `G` ≈ 6.1 ms: 1.9 GB di pesi in VRAM a 314 GB/s.
- `ctx(64k)`: 4.5 ms in llama.cpp; obiettivo ~1 ms con sparse attention vera (~60 MB letti).
- `BW_cpu`: 14.6 GB/s in llama.cpp; obiettivo 15–17 GB/s (≥ 80% dei 19 GB/s misurati).
- `hit`: hit rate in byte della cache esperti in VRAM (~2.3 GB a 64k): **78–84% misurato in simulazione**
  con LFU a decadimento (`docs/bench/expert-access.md`); la stima precedente era 25–35%.

Budget per token a 64k (GSQ-RCO-IQ3_XXS, hit 80%, BW_cpu 16 GB/s; la parte CPU e quella GPU degli esperti procedono in parallelo):

| Parte | Stima |
|-------|-------|
| GPU: pesi fissi | ~6.1 ms |
| GPU: KV sparse + indexer | ~1 ms |
| CPU: esperti non in cache (~76 MB) | ~4.7 ms |
| GPU: esperti in cache (~300 MB, in parallelo alla CPU) | ~1.0 ms |
| Sync GPU↔CPU (40 layer) | ~1.2–2.5 ms |
| Lookup Engram | nascosti dal prefetch |
| **Totale** | **~13–15 ms → tetto teorico 68–83 tok/s** (prima della misura dell'hit rate: 37–44) |

### Target di prestazione (RTX 3060 Laptop 6 GB, GSQ-RCO-IQ3_XXS, DDR4-2933, batch 1, profilo Performance)
| Metrica | Minimo | Obiettivo |
|---------|--------|-----------|
| Decode @ 64k, senza speculative | ≥ 35 tok/s | ≥ 40 tok/s |
| **Decode @ 64k, con MTP** | **≥ 40 tok/s** | ≥ 48 tok/s |
| Decode @ 4k | ≥ decode @ 64k | +5% |
| Baseline llama.cpp @ 64k (misurata, miglior config `-ncmoe 34`) | 30.1 tok/s | — |
| Prefill | ≥ llama.cpp equivalente (~430 tok/s @ 64k) | +20% |
| Speculative (codice, n-gram+MTP) | +15% decode | +35% (fino a +50% su testo molto ripetitivo) |
| UD-Q4_K_M (quant di qualità) | ≥ +25% su llama.cpp stesso quant | tetto teorico 35–42 tok/s @ 64k |

Lo speculative rende meno che sui modelli densi: verificare k token attiva quasi k insiemi di
esperti diversi (256 esperti, poca sovrapposizione), quindi la parte CPU cresce quasi linearmente.

---

## 11. Stack tecnologico

| Ambito | Scelta | Note |
|--------|--------|------|
| Linguaggio | Rust stable (edition 2024), MSRV dichiarata | |
| CUDA | `cudarc` (driver API, cuBLAS, NVRTC) + kernel `.cu` compilati con `nvcc` in `build.rs` | CUDA ≥ 12.4, target sm_75+ (default sm_86) |
| Kernel quantizzati | porting dai kernel ggml (licenza MIT, attribuzione in `THIRD_PARTY.md`) | |
| CPU SIMD | `std::arch` (AVX2/FMA/AVX-512/VNNI) con dispatch runtime | |
| Async / HTTP | `tokio`, `axum`, `tower`, `reqwest` (router) | |
| Template | `minijinja` per i chat template Jinja nel GGUF | |
| Serializzazione | `serde`, `serde_json`, `toml` | |
| Metriche/log | `tracing`, `metrics` + exporter Prometheus | |
| Mmap | `memmap2` | |
| Intel Xe2 | SYCL (oneAPI 2025.2+, `icpx`), kernel C++ in `rustico-sycl/cpp`; Vulkan con `shaderc` come ripiego | `--features sycl`; `docs/sycl-setup.md` |
| Asset web | `rust-embed` | |
| Compressione cache | `zstd` | |

Backend futuri: ROCm/HIP (porting dei `.cu` via hipify), Vulkan (`ash` + shader GLSL/Slang),
Metal fuori scope Linux.

---

## 12. Docker

- `docker/Dockerfile` multi-stage:
  1. `nvidia/cuda:<ver>-devel-ubuntu24.04` + rustup → `cargo build --release` (cache di `cargo-chef`).
  2. `nvidia/cuda:<ver>-runtime-ubuntu24.04` con solo il binario + asset.
- `CUDA_ARCHS` come build-arg (default `86;89;90`; fat binary opzionale).
- Volume `/models` (read-only) e `/cache` (KV/n-gram su disco).
- `HEALTHCHECK` su `/health`; utente non root.
- `docker/Dockerfile.intel`: builder oneAPI e runtime con Level Zero/OpenCL (profilo compose `intel`).
- Su Docker Desktop per Windows i modelli vanno su un volume con nome (`docker/compose.models-volume.yaml`):
  il bind mount via 9P blocca l'`mmap`.
- `docker/compose.yaml` d'esempio con `deploy.resources.reservations.devices` per la GPU e un
  upstream llama.cpp opzionale per testare il router.

---

## 13. Rischi principali

| Rischio | Impatto | Mitigazione |
|---------|---------|-------------|
| Componenti nuovi poco documentati (Engram, hyper-connections, indexer sparse attention) | Alto | Porting fedele dall'implementazione di riferimento (transformers / llama.cpp `qwen4exp`), golden test per blocco |
| Modello (14.5 GiB + Engram 20.3 GiB) supera la RAM libera | Alto | Engram su disco con cache RAM |
| Latenza NVMe sui lookup Engram | Medio | Prefetch appena il token è noto, cache RAM, letture parallele |
| Kernel quantizzati lenti rispetto a ggml | Alto | Porting dei kernel ggml come baseline, poi ottimizzazione |
| Rollback stati ricorrenti in speculative | Medio | Salvataggio stati intermedi nel kernel verify |
| PCIe laptop lento | Medio | Calcolo esperti cold su CPU, cache LFU persistente |
| 40 tok/s non raggiunti su DDR4 | Medio | Leve §5.5, MTP di default; hit rate cache esperti da misurare (incertezza principale); stima 37–44 senza speculative |
| Throttling termico del laptop | **Alto** (misurato fino a −55% sul decode) | Profilo Performance; bench con `scripts/bench-llamacpp.sh` (pause, alternanza A/B); thread limitati ai core che saturano la banda |
| Scope creep (router, dashboard) | Medio | Arrivano dopo motore corretto e veloce |

---

## 14. Backend Intel e distribuzione (aggiornato 2026-12-19)

- **SYCL (M13)**: il modello intero gira sulla Arc Pro B60 (24 GB). Misurato con un client in streaming:
  72–75 tok/s in decode con un file a esperti Q4_K (64–67 prima di spostare l'argmax sul dispositivo,
  `docs/bench/2026-12-19-verify-argmax.md`); 72,5 con il checkpoint AutoRound W4A16 convertito in
  GGUF con esperti Q4_0 (`rustico quantize --experts autoround`, D-052). In decode il greedy puro, la
  verifica speculativa e le bozze MTP scelgono l'argmax sul dispositivo senza scaricare i logit.
- **Stato del confronto** con altri motori e piano dei passi successivi (kernel ESIMD, verifica più economica,
  MTP): `docs/piano-xenithium.md`. L'MTP oggi non batte il decode semplice sulla B60 (accettazione 32%).
- **Distribuzione**: `scripts/package-release.sh REF --variant cpu,cuda,sycl --format deb,tar,zip` costruisce
  i pacchetti da un branch o tag di release; il workflow `.github/workflows/release.yml` li produce su tag
  `release-X.Y.Z` e prepara una GitHub Release in bozza. Le librerie oneAPI vengono incluse nei pacchetti sycl.
- **Branch**: `develop` (lavoro), `main` (rilasci), `release/X.Y.Z`, `website` (GitHub Pages, non va mai
  cancellato: vedi AGENTS.md §9).
