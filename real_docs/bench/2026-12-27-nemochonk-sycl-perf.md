# NemoChonk su Arc Pro B60 (SYCL): ottimizzazioni decode, pipeline CPU e `rustico bench` — 2026-12-27

Modello: `NemoChonk-Nano-95B-A7B-balanced.gguf` (51,9 GB), Intel Arc Pro B60 24 GB (Thunderbolt, ReBAR 32G, `--sycl 0`), i7-11800H (8 core fisici, 38 GB RAM). Branch `feature/nemochonk-perf`.

## Modifiche

1. **Condivisione `q8_1` (`NemoDevice::keep_input`/`release_input`)**: riusa le attivazioni quantizzate su `SyclDevice` per i matvec sullo stesso vettore in `gdp` (6 matvec), `attention` (4–5 matvec) e `route` (2 matvec): ~212 lanci `quantize_q8_1` in meno per token.
2. **Fusione `stream_read + rms_norm`** (`rsycl_nc_stream_read_rms_norm` in `crates/rustico-sycl/cpp/nemo.cpp`): elimina 101 lanci/token e le scritture/letture del buffer temporaneo `w.sum`.
3. **Riduzione esperti residenti su GPU (`rsycl_nc_combine_experts`)**: in `combine()` l'host somma solo gli esperti CPU, carica il vettore asincrono in `w.latent` e la GPU somma in-place `experts_out` pesati. Azzera i 28 D2H sincroni di `experts_out` per token.
4. **`argmax` su dispositivo (`NemoDevice::argmax_row` + `Forward::forward_argmax`)**: in decode greedy usa `rsycl_argmax_rows` (8 byte D2H invece di 1 MiB di logit `f32`).
5. **Esperti CPU MXFP4 (`crates/rustico-cpu/src/kernels/mxfp4.rs`)**:
   - Fusione di `relu_sqr + quantize_q8 + correction` in L1/registri per ogni tile `TILE = BLOCK = 32` nello stage `up` (eliminati il buffer intermedio `h` e il passo seriale di quantizzazione).
   - Pipeline `up → down` a **barriera singola** dentro `ThreadPool::run_beside`: i worker iniziano `down` appena terminano i tile `up` di un esperto, senza attendere la fine di `enqueue()` sul thread chiamante (28 barriere del pool in meno per token).
6. **Supporto CLI/server**:
   - Default thread CPU per NemoChonk in `run` e `serve` portato ai core fisici (`physical_cores().len()`, 8 su questa macchina invece di 16) con pinning dei worker nel `ThreadPool`.
   - Zero-copy in `attention()` quando `t == 1` (evita 2 copie GPU per layer MQA).
   - Margine RAM raddoppiato (`2 * WARM_MARGIN = 6 GiB`) per il pre-warming adattivo degli esperti in uscita, per evitare evizioni dalla page cache degli esperti host su macchine da 32–38 GB.
   - Aggiunto il supporto di `rustico bench` per NemoChonk (`--pp`, `--tg`, `--depth`, `--json`).
   - Aggiunto il profiler a fasi `RUSTICO_NEMO_PROFILE=1` e la stampa del profilo SYCL (`print_profile()`) allo shutdown del `Runner`.

## Misure (`--sycl 0 -t 8 --ctx 4096 --temp 0 --expert-cache 0 -n 64`, stesso prompt)

| fase | baseline (`develop`) | + blocco 1 (SYCL + fusione q8) | + blocco 2 (CPU single-barrier + attn) |
|---|---:|---:|---:|
| decode (`tok/s` dopo il primo) | 23,18 | 27,61 | **31,96** |
| prompt 23 tok (`tok/s`) | 36,82 | 37,90 | 39,02 |
| `total` (63 decode + 1 prefill) | 3.187,9 ms | 2.882,5 ms | **2.547,4 ms** |
| `host+enq` (`ms/call`) | 37,42 | 34,02 | **28,39** |
| `combine` (`ms/call` / `d2h`) | 3,35 / 1,73 | 2,77 / **0,00** | **2,55 / 0,00** |
| `head` (`ms/call`) | 2,90 | 2,20 | **2,17** |
| quota esperti su scheda | 57,6% | 60,3% | 68,0% |

*Nota*: il file `.usage` si è aggiornato fra le tre corse (quota su scheda da 57,6% a 68,0%), quindi parte del salto tra blocco 1 e blocco 2 include la maggiore quota su GPU; le riduzioni su `combine d2h` (`1,73 → 0,00 ms`), `head` (`2,90 → 2,17 ms`) e barriere CPU sono invece indipendenti dalla quota.

### `rustico bench` (token casuali uniformi, 34,2% esperti su scheda)

```
| depth | pp | pp tok/s | tg | tg tok/s | depth fill s |
|--:|--:|--:|--:|--:|--:|
| 0 | 256 | 26.4 | 64 | 17.16 | 0.0 |
```

## KV cache quantizzata (`f16` / `q8_0`, indexer `f16`)

Aggiunto supporto a `--cache-type-k` / `--cache-type-v` (`f32`, `f16`, `q8_0`; default `q8_0` su SYCL, fallback automatico a `f32` su CUDA/Vulkan finché non implementato) con chiavi indexer in `f16` e percorso denso `ids = NULL` (zero upload tabella indici quando `cells <= 2048`).

### Risparmio VRAM (`rustico inspect --vram-budget 22G`)

| contesto | KV / indexer | stato (GiB) | esperti residenti | RAM esperti (GiB) |
|---:|---|---:|---:|---:|
| 65.536 | `F32/F32` / `F32` | 1,30 | 5.331 (16,59 GiB) | 28,03 |
| 65.536 | **`Q8_0/Q8_0` / `F16`** | **0,44** (−0,86 GiB) | **5.607** (**+276**, 17,45 GiB) | 27,17 |
| 131.072 | **`Q8_0/Q8_0` / `F16`** | **0,83** (−1,72 GiB vs F32) | **5.482** (17,06 GiB) | 27,56 |

### Verifica end-to-end B60 a `--ctx 65536` (`KV Q8_0/Q8_0`, `--expert-cache 0`, default 8 thread)

- 18,8 GiB di esperti residenti sulla scheda a 64k, caricamento 39,9 s.
- Prompt 23 token: **54,62 tok/s** (0,4 s); generazione 64 token: **33,67 tok/s** (66,4% esperti su scheda).
- Accuratezza kernel MQA (`dim = 256`, `tests/mqa.rs`): indexer `F16` `2,20e-4`, MQA `F16` `1,92e-4` (denso) / `2,19e-4` (sparso), MQA `Q8_0` `3,21e-3` (denso) / `4,29e-3` (sparso); `toy_model` `F16` `2,29e-3` con `checkpoint`/`export_rows`/`import_rows` bit-identici.

## Ottimizzazione prefill (`feature/nemochonk-prefill`)

Modifiche:
1. **Kernel CPU MXFP4 multi-token AVX-512 (`dot4_multi_avx512`)** in `crates/rustico-cpu/src/kernels/mxfp4.rs`: decodifica ogni blocco di 4 righe una sola volta per 2–4 token dello stesso esperto (sia `up` che `down`), bit-identico allo scalare.
2. **`MAX_CHUNK = 256`** su GPU ≥ 8 GiB (64 sotto 8 GiB) per aumentare il riuso degli esperti per chunk.
3. **Indexer a batch (`rsycl_indexer_scores_kv_batch`)**: calcola fino a 16 token per lancio/sync nel prefill sparso (`> 2048`).
4. **Kernel SYCL MXFP4 raggruppato (`rsycl_mxfp4_experts_grouped`)** in `crates/rustico-sycl/cpp/mxfp4.cpp`: raggruppa le coppie `(esperto, token)` fino a 4 token per esperto e decodifica ogni blocco MXFP4 una volta sola in registri.

### Misure `rustico bench --sycl 0 --ctx 4096 --expert-cache 0 --depth 0,2200 --pp 256 --tg 0`

| versione | `pp256 @0` (tok/s) | `pp256 @2200` (tok/s) | `fill 2200` (s) | totale 2.712 tok (ms) | `host+enq` (ms) | `route` (ms) |
|---|---:|---:|---:|---:|---:|---:|
| baseline (`develop`, chunk 64) | 60,0 | 49,9 | 39,8 | 49.208 | 43.208 | 4.354 |
| + CPU multi-token + chunk 256 + indexer batch | 121,5 | 76,5 | 21,7 | 27.118 | 10.978 | 14.128 |
| + SYCL MXFP4 raggruppato (`decode-once`, M=4) | 127,8 (2,13×) | 88,4 (1,77×) | 18,8 (2,12×) | 23.665 (2,08×) | 8.758 | 13.076 |
| + `mqa_attend_prefill` batched + MXFP4 M=8 + fusioni GDP/nemo | 180,7 (3,01×) | 127,6 (2,56×) | 14,2 (2,80×) | 17.660 (2,79×) | 6.205 | 9.754 |
| + **XMX/DPAS dense (`repack_i8` + `dpas_i8_prefill`, warm)** | **202,1** (**3,37×**) | **152,6** (**3,06×**) | **10,8** (**3,69×**) | ~13.500 (**3,6×**) | — | **6.142** |

### Decode 64k adattivo (con margine RAM 6 GiB + XMX/DPAS + fusioni)

- Stesso prompt codice, `--ctx 65536`, `KV Q8_0/Q8_0`, 128 token generati: **`28,10 tok/s`** (vs `13,13 tok/s` prima del fix margine RAM, **2,14×**; prompt 23 tok `37,25` vs `6,79 tok/s`, 66,6% esperti su scheda, 242 swap, `combine 2,23 ms/call`, `host+enq 27,10 ms/call`).
- Testo greedy identico parola per parola prima e dopo `repack_i8` XMX/DPAS.
- Shortlist `W4G128` per `output.weight` (`262k × 3072`) valutata e **non adottata** per ora: richiederebbe ~402 MiB di VRAM (~126 esperti residenti in meno sulla B60) per ~1,2–1,4 ms/token su `head` (`2,69 ms`), guadagno netto trascurabile su 24 GB.

## Correttezza e test

- `cargo test --release -p rustico-cpu --lib`: 58 verdi, 0 falliti (inclusi i 7 test MXFP4 bit-identici, con `dot8_avx512`).
- `cargo test --release -p rustico-nemochonk --lib`: 4 verdi, 0 falliti.
- `cargo test --release -p rustico-sycl --test nemochonk`: 2/2 verdi (errore max `1.8e-6` su 0/7/16 residenti, split multipli, checkpoint/restore, `verify`/keep bit-identico con matvec `output` batched, `verify_argmax` su dispositivo identico a `verify`, esperti adattivi, `KV F16` `2.29e-3`).
- `cargo clippy -p rustico-cpu -p rustico-moe -p rustico-nemochonk -p rustico-sycl -p rustico-cuda -p rustico-vulkan -p rustico-cli --features sycl --all-targets -- -D warnings` e `--no-default-features`: puliti.

## Ottimizzazione decode v3 e analisi speculative (`feature/nemochonk-decode-v3`)

Modifiche:
1. **Kernel CPU MXFP4 (`crates/rustico-cpu/src/kernels/mxfp4.rs`)**: `Correction` pre-negata come accumulatore diretto di `vpdpbusd` (elimina `_mm512_sub_epi32`), nuovo kernel `dot8_avx512` (8 righe/iterazione, 4 accumulatori `__m512`, bit-identico allo scalare), `TILE_UP = 128` (4× meno contesa atomica in `up`), `PREFETCH_ROWS = 8`.
2. **Esperti adattivi (`crates/rustico-nemochonk/src/adapt.rs`)**: `HALF_LIFE = 200.0`, `MARGIN = 12.0` (uno swap su Thunderbolt costa ~1,5–2 ms), `SWAPS_PER_DECODE = 2` (nasconde i trasferimenti dietro gli esperti CPU senza fermare il decode).
3. **`verify` veloce + `bench --verify`**: `NemoDevice::argmax_rows` + `NemoChonk::verify_argmax` (zero D2H dei logit in greedy), matvec `output` batched in `Logits::All`/`AllDevice`, supporto `--verify` / `--verify-text` / `--verify-reps` in `rustico bench` per NemoChonk.
4. **Fix `repack_matrix` (`crates/rustico-sycl/src/nemochonk.rs`)**: escluso `GgmlType::F32` dal repacking `int8` per mantenere esatti i router e le proiezioni `F32`.

### Micro-benchmark CPU MXFP4 (`mxfp4_latent_bench`, i7-11800H a macchina scarica)

| configurazione | banda | latenza |
|---|---:|---:|
| 8 thread, 2 esperti/call | **18,8 GB/s** | 0,36 ms/call |
| 8 thread, 6 esperti/call | **17,9 GB/s** (da ~12,6 GB/s, **+42%**) | 1,12 ms/call |
| 8 thread, 128 usi / 32 esperti | **27,5 GB/s** | — |
| 8 thread, 128 usi / 8 esperti | **31,9 GB/s** | — |

### Decode 64k su B60 (`--ctx 65536`, `KV Q8_0/Q8_0`, 128 tok, prompt codice Rust 32 tok)

| modalità | prompt (tok/s) | decode (tok/s) | quota su scheda | swap | `host+enq` (ms/call) | `follow` (ms/call) |
|---|---:|---:|---:|---:|---:|---:|
| fisso (`--expert-cache 0`) | 47,55 | 23,61 | 63,7% | 0 | 34,63 | 0,00 |
| **adattivo (nuovo tuning)** | **48,88** | **27,05** (**+14,6%**) | **69,4%** | 113 | **29,19** | **0,41** |
| adattivo warm (`--spec ngram`, 0 match) | 43,26 | **28,23** | 67,0% | 0 | 29,53 | 0,00 |

### Curva `verify k=1..4` (`rustico bench --ctx 4096 --expert-cache 0 --verify 1,2,3,4 --verify-text adapt.rs`, 50,3% su scheda)

| `k` | `ms/pass` | moltiplicatore vs `k=1` | `ms/token` (tetto accettazione 100%) |
|---:|---:|---:|---:|
| 1 | 61,12 | 1,00× | 61,12 |
| 2 | 93,58 | **1,53×** | **46,79** (tetto 1,31×) |
| 3 | 157,79 | 2,58× | 52,60 (tetto 1,16×) |
| 4 | 197,95 | 3,24× | 49,49 (tetto 1,24×) |

**Conclusione MTP**: su MoE offloaded in RAM (128 esperti, top-10), `k` token attivano quasi `k×` esperti host distinti in DDR4 (`verify k=4` costa `3,24×`, non `1,1×` come su modello intero in VRAM). Anche con `k=2` (`1,53×`) il tetto teorico è `1,31×` prima del costo di draft della testa MTP (`mtp_layers.0` è a sua volta un layer MoE da 128 esperti): implementare MTP su 24 GB non paga il costo. Il miglioramento reale sul decode viene dall'adattivo (+14,6%) e dalla banda CPU MXFP4 (+42%).
