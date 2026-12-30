# Mistral 5 Nano (`NemoChonk-95B-A7B`) in `rustico` — Guida B60 e DGX Spark

Questa guida raccoglie tutte le ottimizzazioni integrate in `rustico` per **Mistral 5 Nano / NemoChonk (`nemochonk`)**, sia su **Intel Arc Pro B60 (24 GB, SYCL)** sia su **NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unificati, CUDA)**.

---

## 1. Ottimizzazioni integrate

| Ottimizzazione | B60 (SYCL) | DGX Spark (CUDA `sm_121`) | Note |
|---|---|---|---|
| **`ReLU²` zero-block skip** (CPU + GPU) | ✅ Sempre attivo | ✅ Sempre attivo | 100% bit-identico; salta blocchi Q8 con `d == 0` dopo `ReLU²` |
| **Hardware `__dp4a` + MXFP4 multi-token grouped** (fino a 8 tok/gruppo) | ✅ `mxfp4.cpp` (`dp4a`) | ✅ `nemochonk.cu` (`__dp4a`) | Decodifica ogni blocco MXFP4 1 sola volta in prefill e `verify` |
| **Device-side `argmax_row` / `argmax_rows`** | ✅ | ✅ `nc_argmax_rows` | Zero download D2H di 1 MB di logits per token (262K vocab) |
| **Adaptive Top-K** (`--adaptive-topk`) | ✅ **+57–61%** (`21.6 → 34.8 tok/s`) | ✅ | Taglia la coda degli expert a basso peso (`min=5, mass=0.87`, excl. `0,1,27`) |
| **MTP `layer 40` + Reduced Draft Head 32K** (`--spec mtp`) | ✅ (67.3% accept, ma DDR4-bound su 1× B60) | ✅ **100% VRAM** (base + 512 expert MTP in GPU) | Include fix `drafter-shortcut` pre-add; 100% lossless |
| **Control Vectors (`--control-vector`)** | ✅ `rsycl_nemo_steer_streams` (100% GPU) | ✅ `nc_steer_streams` (100% GPU) | Modalità `add` e `project` (ortogonalizzazione) |

---

## 2. Preparazione dei file (una tantum)

### A. Convertire il modello base (se hai i safetensors)
```bash
./target/release/rustico convert-nemochonk \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-safetensors \
  --out /path/to/NemoChonk-Nano-95B-A7B-balanced.gguf
```

### B. Estrarre il drafter MTP standalone (`layer 40`, 1.78 GB in ~10 s)
Non serve riconvertire il modello base da 50 GB:
```bash
./target/release/rustico convert-nemochonk \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-safetensors \
  --out /path/to/NemoChonk-Nano-95B-A7B-mtp-balanced.gguf \
  --mtp-only
```

### C. (Opzionale) Reduced Draft Head 32K
Passando `--draft-vocab draft-vocab-32k.json` (array JSON dei 32.768 token ID più frequenti), `rustico` estrae direttamente le righe quantizzate da `output.weight` (~80 MB invece di ~650 MB), rendendo la LM head del drafter ~8× più veloce (sempre 100% lossless perché la verifica usa il vocabolario completo da 262K).

---

## 3. NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unificati)

Su DGX Spark tutti i 45 GB di expert del modello base **e** i 512 expert MXFP4 del layer 40 MTP (~1.7 GB) vengono caricati automaticamente **100% in VRAM** (`plan.host_experts == 0 && vram >= 52 GiB`), abilitando:
- `nc_mxfp4_mv_grouped` multi-token in verifica MTP (`k+1` token insieme)
- `nc_argmax_rows` 100% su GPU
- `mtp_draft` 100% su GPU con Reduced Draft Head 32K

### Build nativa per Blackwell GB10 (`sm_121`)
```bash
CUDA_ARCHS=121 cargo build --release
```

### Avvio server (`rustico serve`) — configurazione massima velocità
```bash
./target/release/rustico serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --adaptive-topk \
  --spec mtp \
  --drafter /path/to/NemoChonk-Nano-95B-A7B-mtp-balanced.gguf \
  --draft-vocab /path/to/draft-vocab-32k.json \
  --draft-max 2 \
  --host 0.0.0.0 --port 8080
```

### Varianti utili su DGX Spark
- **Massima fedeltà (100% lossless, tutti i 10 expert)**: rimuovi `--adaptive-topk`.
- **Adaptive Top-K conservativo**: `--adaptive-topk --adaptive-topk-min 6 --adaptive-topk-mass 0.90`.
- **Con Control Vector anti-over-refusal** (vedi [control-vectors.md](control-vectors.md)):
  ```bash
  --control-vector nemochonk-refusal.gguf --steering-mode project --control-vector-scale 1.0 --control-vector-layers 14..32
  ```

---

## 4. Intel Arc Pro B60 (24 GB VRAM, SYCL)

Su una singola B60 da 24 GB, ~19.2 GB di expert stanno in VRAM e ~25.4 GB in RAM DDR4:
- **Configurazione ottimale misurata**: `--adaptive-topk` **senza** `--spec mtp` → **33.9 – 34.8 tok/s** (+57–61% rispetto ai 21.6 tok/s standard, output identico su 64/64 token in greedy).
- `--spec mtp` raggiunge il **67.3% di acceptance rate** (2.30 tok/pass), ma su 1× B60 24 GB la verifica di 3 token insieme è limitata dalla banda DDR4 RAM sugli expert host (94.8 ms/pass), quindi conviene solo su configurazioni dove tutti gli expert entrano in VRAM (DGX Spark o GPU ≥ 48 GB).

### Build SYCL
```bash
source /opt/intel/oneapi/setvars.sh
cargo build --release --features sycl
```

### Avvio server (`rustico serve`) su B60
```bash
source /opt/intel/oneapi/setvars.sh
./target/release/rustico serve \
  --model /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf \
  --sycl 0 \
  --adaptive-topk --adaptive-topk-min 6 --adaptive-topk-mass 0.90 \
  --host 0.0.0.0 --port 8080
```

---

## 5. Riferimenti benchmark
- B60 Adaptive Top-K + `ReLU²` zero-block skip: [2026-12-30-nemochonk-b60-adaptive-topk.md](bench/2026-12-30-nemochonk-b60-adaptive-topk.md)
- B60 MTP + Reduced Draft Head 32K: [2026-12-30-nemochonk-b60-mtp.md](bench/2026-12-30-nemochonk-b60-mtp.md)
- Guida Control Vectors: [control-vectors.md](control-vectors.md)
