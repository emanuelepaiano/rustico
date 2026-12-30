# Piano Vision & Speculative Decoding Multi-Modello (M22–M23)

Questo documento mette a piano l'estensione di **Speculative Decoding** (M22) e **Vision multimodale (`--mmproj`)** (M23) alle architetture supportate da `rustico` (`crates/rustico-model/src/arch.rs`) che oggi ne sono sprovviste.

Invarianti (da `AGENTS.md`):
- **Zero regressioni** sul percorso caldo di `qwen4exp`, `nemochonk`, `minicpm` e `SyclInkling2`.
- **Corretto prima di veloce**: in greedy (`temperature == 0`), l'output con speculative deve essere **bit-identico** a quello senza speculative; ogni proiettore vision parte dall'implementazione di riferimento CPU `f32` in `rustico-vision`, verificata contro `llama.cpp` (`tools/mtmd/`), prima del porting GPU.
- **Niente iperparametri hardcodati**: tutto dai metadati GGUF / `mmproj`.
- **Rispetto di `--vram-budget`**: ogni modello draft e ogni torre vision passa dal planner di memoria.

---

## Quadro obiettivo (prima → dopo)

| Architettura | Vision oggi | Vision a piano (M23) | Speculative oggi | Speculative a piano (M22) |
|---|---|---|---|---|
| `qwen4exp` | ✅ `qwen3vl_merger` (CPU/CUDA/SYCL) | — (già completo) | ✅ MTP + n-gram | — (già completo) |
| `nemochonk` | ❌ (text-only) | N/A (nessun `mmproj` ufficiale) | ✅ n-gram | + Draft-model (S2) |
| `inkling2`, `inkling2_loop` | ✅ `inkling2v` (CPU/SYCL) | + CUDA / Vulkan / `Inkling2Gpu` (V1) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |
| `qwen35moe` | ❌ | ✅ `qwen3vl_merger` + mRoPE 3D (V2) | ❌ | ✅ n-gram (S1) + Draft (S2) + MTP (S3) |
| `qwen3moe`, `qwen3next` | ❌ | ✅ `qwen3vl_merger` + mRoPE 3D (V2) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |
| `deepseek2` | ❌ (text-only) | N/A (nessun `mmproj` ufficiale) | ❌ | ✅ n-gram (S1) + Draft (S2) + MTP (S3) |
| `mixtral`, `gpt-oss` | ❌ (text-only) | N/A (nessun `mmproj` ufficiale) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |
| `lfm2`, `lfm2moe` | ❌ | ✅ `lfm2` / `lfm3vl` (V3) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |
| `minicpm` | ❌ | ✅ `minicpmv` / `resampler` (V4) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |
| `llama` | ❌ | ✅ `pixtral` (V5) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |
| `qwen2` | ❌ | ✅ `qwen2.5vl_merger` + mRoPE 3D (V2) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |
| `qwen3` | ❌ | ✅ `qwen3vl_merger` + mRoPE 3D (V2) | ❌ | ✅ n-gram (S1) + Draft-model (S2) |

---

## M22 — Speculative Decoding universale e MTP multi-modello

Ordine di esecuzione pensato per massimizzare il ritorno immediato: **S1** sblocca la speculazione su **tutte** le 12 architetture universali + `SyclInkling2` con un intervento contenuto.

### S1 — N-gram / Prompt-Lookup su `SyclInklingRunner` e `UniversalRunner`
- **Stato attuale**: `SyclInklingRunner` e `UniversalRunner` implementano già `Forward::checkpoint` e `Forward::rewind` (inclusi gli stati ricorrenti ShortConv / DeltaNet / KV cache).
- **Cosa manca**:
  1. Aggiungere `forward_all_logits(&mut self, st, tokens) -> Result<Vec<f32>>` (restituisce i logits di tutti i `t` token del batch, non solo l'ultimo) su `SyclInkling2`, `UniversalRunner` e `MiniCpmCpu`, collegato al percorso di verifica batch di `rustico-engine::scheduler`.
  2. Abilitare `--spec ngram` in `session_sycl_inkling2`, `session_universal_on` e `session_minicpm` (`crates/rustico-cli/src/serve.rs`) e in `rustico run` / `rustico bench`.
  3. Ottimizzare il rollback di `SyclInkling2State` (copia leggera dei soli `conv_*` + truncation di `pos`, senza clonare i buffer KV VRAM).
- **Verifica**:
  - Test di **bit-identità greedy** (`temp = 0`) con/senza `--spec ngram` su `Inkling-2-Mini-B60-Q4_0`, `MiniCPM4-0.5B`, `MiniCPM4.1-8B` e test sintetici su `qwen35moe`, `qwen3moe`, `deepseek2`, `mixtral`, `lfm2`.
  - Benchmark su prompt con codice/ripetizioni salvato in `docs/bench/`.

### S2 — Draft-Model Speculative universale (`--draft-model <gguf>`)
- **Obiettivo**: consentire a qualsiasi coppia `(target, draft)` con vocabolario compatibile di fare speculative decoding (es. `MiniCPM4-0.5B` → `MiniCPM4.1-8B`, `Qwen3-0.6B` → `Qwen3-Coder-30B-A3B`, `Llama-3.2-1B` → `Llama-3-8B`, `LFM2-350M` → `LFM2-8B-A1B`).
- **Componenti**:
  1. `rustico-spec/src/draft_model.rs`: drafter generico su un secondo runner `Forward` con `k` dinamico (adattato al tasso di accettazione).
  2. Verifica esatta: greedy bit-identico a `temp = 0` e **speculative sampling esatto** a `temp > 0` (riuso della logica già provata in M7).
  3. Rollback sincronizzato degli stati `target` e `draft` ad ogni passo.
  4. Planner VRAM (`--draft-device auto|gpu|cpu`): scelta automatica della collocazione del modello draft nel rispetto di `--vram-budget`.
- **Verifica**:
  - Prova dal vivo `MiniCPM4-0.5B` → `MiniCPM4.1-8B` su CPU e B60 SYCL: bit-identità greedy e benchmark `tok/s` prima/dopo.

### S3 — MTP nativo (Multi-Token Prediction) su `deepseek2` e `qwen35moe`
- **Obiettivo**: sfruttare le teste MTP integrate nei checkpoint GGUF di DeepSeek-V3/R1, GLM-4.5-Air e Qwen3.5/3.6 MoE.
- **Componenti**:
  1. `deepseek2`: caricamento opzionale dei tensori MTP (`blk.{n_layer}.*`: `enorm`, `hnorm`, `eh_proj`, blocco decoder + `shared_head`) in `GeneralMoeGpu<B>` / `GeneralMoeCpu`.
  2. `qwen35moe`: caricamento opzionale della testa MTP in `Qwen35MoeGpu<B>` (riuso del pattern `qwen4exp::MtpHead`).
  3. Integrazione col drafter MTP già esistente in `rustico-engine`.
- **Verifica**: test sintetico di bit-identità greedy + benchmark su checkpoint reali appena disponibili.

---

## M23 — Vision multi-architettura e multi-backend (`--mmproj`)

Ordine basato sul massimo riuso dell'infrastruttura già presente in `rustico-vision`, `rustico-sycl` e `rustico-cuda`.

### V1 — Completamento `inkling2v` su CUDA, Vulkan e motore universale
- **Obiettivo**: portare la vision di Inkling 2 (oggi su CPU + SYCL B60) anche su NVIDIA CUDA e sul motore universale `<B: Backend>`.
- **Componenti**:
  1. `rustico-cuda/kernels/vision.cu` + `rustico-cuda/src/vision.rs`: porting dei 5 kernel (`gelu_erf`, `mul_row`, `pack_qkv`, `rope_norm`, `merge_patches`) e `VitGpu::encode_inkling2v` (stessa semantica di `VitSycl::encode_inkling2v`).
  2. `rustico-model/src/universal/inkling2.rs`: `Inkling2Gpu::forward_embeddings(..., apply_tok_norm: bool)` + wiring in `UniversalRunner::{media_supported, attach_media}`.
  3. `rustico-cli/src/describe.rs` e `serve.rs`: abilitare `--mmproj` per `inkling2` anche su `--cpu`, CUDA e `--vulkan`.
- **Verifica**: parità numerica `VitGpu` vs CPU (`< 4e-3`) e test dal vivo su RTX 3060.

### V2 — Riuso `qwen3vl_merger` + aggiunta `qwen2.5vl_merger` per `qwen35moe`, `qwen3`, `qwen3moe`, `qwen2`
- **Obiettivo**: riutilizzare la torre vision Qwen già implementata (CPU/CUDA/SYCL) per tutta la famiglia Qwen-VL (`Qwen3.5-VL`, `Qwen3.6-VL`, `Qwen3-VL`, `Qwen2.5-VL`).
- **Componenti**:
  1. `rustico-vision`: aggiungere `Projector::Qwen25Vl` (`qwen2.5vl_merger`, attenzione a finestre + 2D RoPE, riferimento `llama.cpp/tools/mtmd/models/qwen2vl.cpp`) e relativo supporto in `VitSycl` e `VitGpu`.
  2. `rustico-model/src/universal/{dense,moe,qwen35moe}.rs`: aggiungere `forward_embeddings` e supporto **mRoPE 3D** `(t, h, w)` per le posizioni dei token immagine.
  3. `rustico-cli/{describe,serve,universal}.rs`: instradare `--mmproj` verso `UniversalRunner` per `qwen2`, `qwen3`, `qwen3moe`, `qwen35moe`.
- **Verifica**: test unitario mRoPE 3D + golden test encoder vs `llama.cpp` + prova dal vivo su un `mmproj` Qwen3-VL / Qwen3.5-VL.

### V3 — Proiettore `lfm2` / `lfm3vl` per Liquid AI LFM2-VL / LFM2.5-VL (`lfm2`, `lfm2moe`)
- **Obiettivo**: supportare le varianti vision di LFM2 / LFM2.5.
- **Componenti**:
  1. `rustico-vision`: aggiungere `Projector::Lfm2V` (SigLIP2 NaFlex + pixel-unshuffle + MLP, riferimento `llama.cpp/tools/mtmd/models/siglip.cpp` / `lfm2`) su CPU, poi accelerazione SYCL e CUDA.
  2. `rustico-model/src/universal/lfm2.rs`: `Lfm2Gpu::forward_embeddings` (nessun mRoPE 3D necessario: posizioni 1D sequenziali).
  3. `rustico-server/src/lib.rs` & `describe.rs`: riconoscimento del placeholder immagine del template LFM2.
- **Verifica**: test di parità numerica CPU/GPU vs `llama.cpp` + prova dal vivo su LFM2-VL.

### V4 — Proiettore `minicpmv` (`resampler` / `minicpmv4_6`) per MiniCPM-V 4.x (`minicpm`)
- **Obiettivo**: supportare MiniCPM-V 4.x su CPU e GPU (ideale anche per macchine senza GPU dedicata).
- **Componenti**:
  1. `rustico-vision`: implementare `Projector::MiniCpmV` (SigLIP + cross-attention Resampler / pixel-shuffle, riferimento `llama.cpp/tools/mtmd/models/minicpmv.cpp`) su CPU, poi SYCL/CUDA.
  2. `rustico-model/src/{minicpm,universal/dense}.rs`: `forward_embeddings` sia in `MiniCpmCpu` che in `DenseGpu<B>`.
  3. Gestione slice/tiling dinamico immagini ad alta risoluzione (`minicpmv` slice).
- **Verifica**: golden test encoder vs `llama.cpp` + prova dal vivo su MiniCPM-V.

### V5 — Proiettore `pixtral` per famiglia `llama` (Pixtral / Mistral-Small-3.1)
- **Obiettivo**: coprire i modelli vision su architettura `llama` con proiettore Pixtral.
- **Componenti**:
  1. `rustico-vision`: `Projector::Pixtral` (ViT 2D RoPE + patch merger + RMSNorm + SwiGLU projector, riferimento `llama.cpp/tools/mtmd/models/pixtral.cpp`) su CPU + SYCL/CUDA.
  2. `rustico-model/src/universal/dense.rs`: `DenseGpu::forward_embeddings` (condiviso con V2/V4) + token `[IMG]` / `[IMG_BREAK]` / `[IMG_END]`.
- **Verifica**: golden test encoder vs `llama.cpp` + prova dal vivo.

---

## Ordine consigliato di implementazione

1. **M22 S1** (N-gram su `SyclInklingRunner` + `UniversalRunner`) — massimo impatto immediato su 12 architetture.
2. **M23 V1** (`inkling2v` su CUDA + `Inkling2Gpu`) — completa Inkling 2 su tutto lo stack.
3. **M23 V2** (`qwen3vl_merger` / `qwen2.5vl_merger` su `qwen35moe`, `qwen3`, `qwen3moe`, `qwen2`) — massimo riuso del codice Qwen4 già pronto.
4. **M22 S2** (Draft-model universale `--draft-model`) — speedup reale su tutti i modelli densi e MoE senza MTP.
5. **M23 V3 → V4 → V5** (`lfm2`, `minicpmv`, `pixtral`) e **M22 S3** (MTP `deepseek2`/`qwen35moe`) in base ai modelli effettivamente usati.
