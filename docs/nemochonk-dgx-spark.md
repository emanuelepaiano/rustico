# Mistral 5 Nano (`NemoChonk-95B-A7B`) in `rustico` — Guida B60, DGX Spark, Vision e Contesti Lunghi (2K–400K)

Questa guida raccoglie tutte le ottimizzazioni integrate in `rustico` per **Mistral 5 Nano / NemoChonk (`nemochonk`, 95B-A7B)** e i comandi completi per **Intel Arc Pro B60 (24 GB, SYCL)** e **NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unificati, CUDA)**.

---

## 1. Ottimizzazioni integrate

| Ottimizzazione | B60 (SYCL) | DGX Spark (CUDA `sm_121`) | Note |
|---|---|---|---|
| **`ReLU²` zero-block skip** (CPU + GPU) | ✅ Sempre attivo | ✅ Sempre attivo | 100% bit-identico; salta blocchi Q8 con `d == 0` dopo `ReLU²` |
| **Hardware `__dp4a` + MXFP4 multi-token grouped** (fino a 8 tok/gruppo) | ✅ `mxfp4.cpp` (`dp4a`) | ✅ `nemochonk.cu` (`__dp4a`) | Decodifica ogni blocco MXFP4 1 sola volta in prefill e `verify` |
| **`route_buf` D2H fuso** | ✅ Sempre attivo | ✅ Sempre attivo | 1 sola `buf_read_at` per layer invece di 2 (56 → 28 sync PCIe/tok, −1.1 ms/tok) |
| **Adaptive Top-K *VRAM-aware*** (`--adaptive-topk`) | ✅ **+86%** (`21.6 → 40.1–41.5 tok/s`) | ✅ | Sui layer ibridi VRAM/RAM tiene gratis tutti gli expert già in VRAM e pota solo gli expert in RAM (`min=5, mass=0.87`, excl. `0,1,27`); 64/64 token bit-identici |
| **Vision Pixtral** (`--vision-only` + `--mmproj`) | ✅ CPU tower (0 MB VRAM tolti agli expert) | ✅ GPU / CPU | Estrattore 276 tensori Pixtral BF16 (3.34 GB in 9.7 s) con permutazione `mm.patch_merger.weight` |
| **MTP `layer 40` + Reduced Draft Head 32K** (`--spec mtp`) | ✅ (67.3% accept, ma DDR4-bound su 1× B60) | ✅ **100% VRAM** (base + 512 expert MTP in GPU) | Include fix `drafter-shortcut` pre-add; 100% lossless |
| **Device-side `argmax_row` / `argmax_rows`** | ✅ | ✅ `nc_argmax_rows` | Zero download D2H di 1 MB di logits per token (262K vocab) |
| **Control Vectors (`--control-vector`)** | ✅ `rsycl_nemo_steer_streams` (100% GPU) | ✅ `nc_steer_streams` (100% GPU) | Modalità `add` e `project` (ortogonalizzazione anti-over-refusal) |
| **Kernel Xe2 ESIMD FP16 MXFP4** (sperimentale) | ⚙️ Opt-in (`RUSTICO_SYCL_ESIMD_MXFP4=1`) | — | Verificato numericamente (0.006% diff vs `dp4a`); su layout GGUF 17B `dp4a` resta ~2× più veloce |

---

## 2. Preparazione dei file (una tantum)

### A. Convertire il modello base (se hai i safetensors)
```bash
./target/release/rustico convert-nemochonk \
  --src /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-safetensors \
  --out /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf
```

### B. Estrarre il vision encoder Pixtral (`mmproj`, 3.34 GB in ~10 s)
```bash
./target/release/rustico convert-nemochonk \
  --src /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-safetensors \
  --out /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mmproj.gguf \
  --vision-only
```

### C. Estrarre il drafter MTP standalone (`layer 40`, 1.78 GB in ~10 s)
Non serve riconvertire il modello base da 50 GB:
```bash
./target/release/rustico convert-nemochonk \
  --src /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-safetensors \
  --out /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mtp-balanced.gguf \
  --mtp-only
```

### D. (Opzionale) Reduced Draft Head 32K
Passando `--draft-vocab draft-vocab-32k.json` (array JSON dei 32.768 token ID più frequenti), `rustico` estrae direttamente le righe quantizzate da `output.weight` (~80 MB invece di ~650 MB), rendendo la LM head del drafter ~8× più veloce (sempre 100% lossless perché la verifica usa il vocabolario completo da 262K).

---

## 3. Intel Arc Pro B60 (24 GB VRAM, SYCL) — Scaling 2K → 400K e Comandi

Su una singola B60 da 24 GB + 38 GB RAM DDR4 (i7-11800H 8 core fisici AVX-512), grazie a KV `Q8_0/Q8_0` + DSA indexer `F16` ogni **+50K** di contesto costa solo **~0.3 GiB** di VRAM:

| Contesto (`--ctx`) | Expert VRAM | Expert RAM | Prefill (32 tok) | Decode (`tg64`) | Expert GPU | Swap | `host+enq` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` (2K) | 19.2 GiB | 25.4 GiB | 72.96 tok/s | **40.11 tok/s** | 78.1% | 35 | 16.46 ms |
| `90112` (90K) | 18.7 GiB | 25.9 GiB | 85.25 tok/s | **41.53 tok/s** | 77.2% | 32 | 15.94 ms |
| `131072` (128K) | 18.4 GiB | 26.2 GiB | 62.69 tok/s | **40.51 tok/s** | 77.4% | 28 | 18.14 ms |
| `153600` (150K) | 18.3 GiB | 26.3 GiB | 71.74 tok/s | **40.76 tok/s** | 77.6% | 25 | 17.15 ms |
| **`204800` (200K)** | **18.0 GiB** | **26.6 GiB** | **83.81 tok/s** | **40.47 tok/s** | **77.9%** | **21** | **17.01 ms** |
| **`256000` (250K)** | **17.7 GiB** | **26.9 GiB** | **45.55 tok/s** | **39.03 tok/s** | **78.0%** | **17** | **21.16 ms** |
| `307200` (300K) | 17.4 GiB | 27.2 GiB | 51.58 tok/s | 28.52 tok/s | 77.6% | 17 | 30.29 ms |
| `409600` (400K) | 16.8 GiB | 27.8 GiB | 48.26 tok/s | 26.19 tok/s | 76.9% | 17 | 33.06 ms |

### Build SYCL
```bash
source /opt/intel/oneapi/setvars.sh
cargo build --release --features sycl
```

### Comandi consigliati su B60 (`rustico serve`)

#### 1. Tuttofare consigliato: **200K + Vision (Pixtral)** (~40.5 tok/s, ~8 GiB RAM liberi)
```bash
source /opt/intel/oneapi/setvars.sh
./target/release/rustico serve \
  --model /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --mmproj /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mmproj.gguf \
  --sycl 0 --ctx 204800 --adaptive-topk \
  --host 0.0.0.0 --port 8080
```

#### 2. Solo testo / coding lungo alla massima velocità: **250K** (~39.0 tok/s)
```bash
source /opt/intel/oneapi/setvars.sh
./target/release/rustico serve \
  --model /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --sycl 0 --ctx 256000 --adaptive-topk \
  --host 0.0.0.0 --port 8080
```

#### 3. Contesto estremo (interi repository): **400K** (~26.2 tok/s, 0 OOM)
```bash
source /opt/intel/oneapi/setvars.sh
./target/release/rustico serve \
  --model /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --sycl 0 --ctx 409600 --adaptive-topk \
  --host 0.0.0.0 --port 8080
```

> **Nota su `--spec mtp` su 1× B60 24 GB**: raggiunge il **67.3% di acceptance rate** (2.30 tok/pass), ma la verifica di 3 token insieme è limitata dalla banda DDR4 sugli expert host (94.8 ms/pass). Su 1× B60 conviene usare `--adaptive-topk` senza `--spec mtp`; MTP conviene su DGX Spark o multi-GPU ≥ 48 GB dove tutti gli expert stanno in VRAM.

---

## 4. NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unificati)

Su DGX Spark tutti i 45 GB di expert del modello base **e** i 512 expert MXFP4 del layer 40 MTP (~1.7 GB) vengono caricati automaticamente **100% in VRAM** (`plan.host_experts == 0 && vram >= 52 GiB`), abilitando:
- `nc_mxfp4_mv_grouped` multi-token in verifica MTP (`k+1` token insieme)
- `nc_argmax_rows` 100% su GPU
- `mtp_draft` 100% su GPU con Reduced Draft Head 32K

### Build nativa per Blackwell GB10 (`sm_121`)
```bash
CUDA_ARCHS=121 cargo build --release
```

### Avvio server (`rustico serve`) — configurazione massima velocità + Vision
```bash
./target/release/rustico serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --mmproj /path/to/NemoChonk-Nano-95B-A7B-mmproj.gguf \
  --ctx 204800 \
  --adaptive-topk \
  --spec mtp \
  --drafter /path/to/NemoChonk-Nano-95B-A7B-mtp-balanced.gguf \
  --draft-vocab /path/to/draft-vocab-32k.json \
  --draft-max 2 \
  --host 0.0.0.0 --port 8080
```

### Varianti utili (sia B60 sia DGX Spark)
- **Massima fedeltà (100% lossless, tutti i 10 expert)**: rimuovi `--adaptive-topk`.
- **Sessioni parallele con Continuous Batching nativo** (`--parallel 2` o `--parallel 4`): condivide le letture degli expert VRAM e host RAM tra tutti gli slot attivi nello stesso pass (**+24.8% overall** a `--parallel 2`, **+44.5% overall** / **41.3 tok/s** decode aggregato a `--parallel 4` su 1× B60, **0% overhead** a singola sessione).
- **Tool Calling & Thinking Tekken**: `[THINK]`/`[/THINK]` separato in `reasoning_content` e `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]{...}` estratto in `tool_calls` con `finish_reason: "tool_calls"` (auto-rilevato).
- **Multi-modello / Dual-GPU (`models.yaml`)**: vedi [models-b60-swap.example.yaml](models-b60-swap.example.yaml) e [models-dual-gpu.example.yaml](models-dual-gpu.example.yaml).
- **Con Control Vector anti-over-refusal** (vedi [control-vectors.md](control-vectors.md)):
  ```bash
  --control-vector nemochonk-refusal.gguf --steering-mode project --control-vector-scale 1.0 --control-vector-layers 14..32
  ```

---

## 5. Riferimenti benchmark
- B60 Continuous Batching (`--parallel 1/2/4`): [2026-12-31-nemochonk-b60-continuous-batching.md](bench/2026-12-31-nemochonk-b60-continuous-batching.md)
- B60 VRAM-aware Adaptive Top-K + scaling 2K–400K: [2026-12-30-nemochonk-b60-vram-aware-topk.md](bench/2026-12-30-nemochonk-b60-vram-aware-topk.md)
- B60 Xe2 ESIMD MXFP4 & `route_buf` fuso: [2026-12-30-nemochonk-b60-esimd.md](bench/2026-12-30-nemochonk-b60-esimd.md)
- B60 Adaptive Top-K + `ReLU²` zero-block skip: [2026-12-30-nemochonk-b60-adaptive-topk.md](bench/2026-12-30-nemochonk-b60-adaptive-topk.md)
- B60 MTP + Reduced Draft Head 32K: [2026-12-30-nemochonk-b60-mtp.md](bench/2026-12-30-nemochonk-b60-mtp.md)
- Guida Control Vectors: [control-vectors.md](control-vectors.md)
