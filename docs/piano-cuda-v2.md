# Piano CUDA v2 (`K0`–`K6`): prestazioni livello Strata su RTX 3060 Laptop 6 GB (e 12 GB)

Scritto il 2026-12-20 come continuazione e revisione di [`piano-cuda.md`](piano-cuda.md) (`C0`–`C9`, 2026-12-18), dopo:
1. l'esecuzione e la misura di `C0`, `C1`, `C1b`, `C2`, `C3`, `C5`, `C7`, `C8`, `C9` su questa RTX 3060 Laptop 6 GB (`docs/bench/2026-12-18-c*.md`);
2. i risultati raggiunti sul backend SYCL (`docs/piano-xenithium.md` §8 e `docs/piano-sycl-spec-v3.md`: `plain` 64 → 98 tok/s, `MTP` 66 → 122–166 tok/s, prefill 392 → 2.233 tok/s), che hanno già introdotto nei trait condivisi (`rustico-backend`, `rustico-model`, `rustico-engine`) astrazioni chiave **non ancora implementate su `CudaBackend`**;
3. l'ispezione diretta dei sorgenti di **Strata** (`../Strata`, MIT: `engine/src/kernels/cpu/iq_avx512.cpp`, `engine/src/kernels/cuda/{iq_kernels.cu,native_mmvq.cu}`, `engine/src/core/nv_defaults.cpp`, `engine/src/inkling2/hybrid_doorbell.cu`, `engine/src/q4lite/{q4_specmoeoff.hpp,q4_vhead_bw.hpp}`) confrontati riga per riga con `crates/rustico-cuda/` e `crates/rustico-cpu/`.

**Regole di lavoro (`AGENTS.md` §2):**
- **Una voce alla volta, in ordine.** Branch di sviluppo: `feature/cuda-strata-perf` staccato da `develop`.
- **Corretto prima di veloce:** ogni kernel nuovo ha test di parità (bit-identico dove previsto) contro il riferimento CPU / kernel precedente e passa i golden CUDA.
- **Misura, non indovinare:** i guadagni stimati sotto sono ipotesi da confermare con A/B alternati e protocollo termico annotato (D-029), salvati in `docs/bench/`.
- **Attribuzione:** Strata è MIT. Ogni kernel o tabella portata richiede commento di provenienza nel file e voce in `THIRD_PARTY.md` / `THIRD_PARTY.it.md` (`AGENTS.md` §5).

---

## 1. Hardware di riferimento e confronto onesto con Strata

| Risorsa | Macchina locale (verificata) | Note operative |
|---|---|---|
| GPU | **NVIDIA GeForce RTX 3060 Laptop 6 GB** (`GA106M`, `sm_86`, 95 W TGP, 314 GB/s VRAM) | Modello target di riferimento: `GSQ-RCO-IQ3_XXS` (~58–75 slot/layer in VRAM = 23–30% degli esperti) |
| CPU | **Intel Core i7-11800H** (Tiger Lake-H, 8 core fisici / 16 thread, **AVX-512 F/BW/VL/VNNI/VBMI**, 24 MB L3) | Ha AVX-512 completo + VNNI + VBMI |
| RAM | ~38 GB DDR4-2933 (~19 GB/s lettura misurata, `docs/bench/hw.md`) | Tutti gli esperti `IQ3_XXS` (11,3 GiB) stanno in RAM; Engram (20,3 GiB) su NVMe |
| Bus PCIe | **6,3–6,8 GB/s** H2D pinned misurati con IOMMU `DMA-FQ` | Su link x16 dovrebbe fare 10–13+ GB/s: **`iommu=pt` va testato in K0** (anche Strata `DETAILS.md` §NUMA segnala il dimezzamento con `DMA-FQ`) |
| Modelli già presenti su disco | `~/Modelli/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (+ shard 2 Engram), `/mnt/data/ai/models/llm/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-*` (+ pack Strata), `/mnt/data/ai/models/llm/qwen4-dflash2-bf16.gguf`, `/home/lele/models/Qwen4-35B-A3B-Q4_0/` | Permettono A/B diretto contro Strata sulla stessa scheda |

> [!IMPORTANT]
> **Nota metodologica (6 GB vs 12 GB):** i numeri pubblicati da Strata (~60–66 tok/s decode, ~2.000 tok/s prefill, MTP ×1,6) sono misurati su **RTX 3060 12 GB** desktop (dove la cache esperti ha 2,5–3× più slot) o RTX 5070 12 GB DDR5. Per avere un bersaglio rigoroso su **6 GB**, **K0** compila e misura Strata *su questa identica RTX 3060 Laptop 6 GB* sugli stessi prompt e modelli, esattamente come fatto con `X0` su Xenithium/B60.

---

## 2. Stato già acquisito da `piano-cuda.md` (`C0`–`C9`)

| Voce vecchia | Stato in `develop` | Esito misurato (RTX 3060 6 GB, `IQ3_XXS`) |
|---|---|---|
| **C0** Baseline | ✅ Misurata (`2026-12-18-c0-baseline.md`) | `pp512` 340–390, `tg128` 28–38 (cool @64k 37,5–40); **verify `k=1 → 2` salta da 44–50 ms a 136–142 ms (`r ≈ 0,90`)** |
| **C1 + C1b** Idle batch 4096 + cache lend | ✅ In `develop` (`c1`, `c1b`) | `pp4096` **250 → 625–645 tok/s** senza OOM; però svuota la cache (hit 20,7% → decode 37 → 23 tok/s dopo un prompt lungo) |
| **C2** Prefill CPU share | ✅ In `develop` (`c2`) | `pp128` +43%, `pp256` +29%, `pp512` +7%; **spento sopra 768 token** perché scaricava tutto `x` e usava CPU 1-token |
| **C3** Decode PCIe share | ⚠️ Flag opt-in (`--decode-pcie-share`, off) | **Negativo (−6%…−22%)** perché usava `stream_group` sincrono (spawn 4 thread/layer + attesa main stream, 0 overlap) |
| **C4** Verifica GPU economica | ❌ **Mai implementata** | È il prerequisito mancante per tutto lo speculative su CUDA |
| **C5** MTP `--spec-min-p` | ⚠️ Flag presente, off su 6 GB (`c5`) | **Negativo su 6 GB** (37 → 20 tok/s): `r ≈ 0,90`, nessun `snapshots_supported()`, `lm_head` pieno + 1 MB D2H per bozza |
| **C6** DFlash2 su CUDA | ❌ **Mai implementata** | Dipende da `r ≤ 0,45` e budget VRAM |
| **C7** Profilo esperti warm-start | ⚠️ Flag `--expert-stats` presente (`c7`) | Nessun guadagno robusto su 6 GB a freddo (la cache si adatta in ~60 token) |
| **C8** CUDA Graphs | ⚠️ Solo profilo `nsys` (`c8`) | Misurati **~1.600 lanci/token**: 47% kernel GPU (15,7 ms), **39% attese CPU (12,9 ms)**, **14% gap fra lanci (4,7 ms)** |
| **C9** Switch `sm_86` | ⚠️ 2 già presenti (`GU_SWIGLU`, `QSA_SPLIT_ATTN`) | Gli altri bloccati da rumore termico o dipendenza da verify |

---

## 3. Diagnosi dei 9 colli di bottiglia reali trovati nel codice

Ispezionando `crates/rustico-cuda/` e `crates/rustico-cpu/`, il divario rispetto a Strata si spiega interamente con **9 cause concrete**:

1. **`CudaBackend` non implementa NESSUNA delle 6 estensioni di `Backend` introdotte per SYCL v2/v3** (`crates/rustico-backend/src/backend.rs`):
   - `top_k_rows`, `matmul_argmax`, `matmul_top_k`, `matmul_draft_top_k` → **assenti**: ogni decode, ogni riga di verify e ogni bozza MTP scarica **1 MB di logit (`248.320 × 4 B`) via PCIe** e fa argmax/sort sulla CPU!
   - `snapshots_supported() == false` (`delta_net_capture/restore`, `engram_capture/restore`, `truncate_attention`) → **assenti**: ogni passo speculativo copia **30 × 2 MB = 60 MB** di stati `DeltaNet` + 10 D2H bloccanti in `spec_begin`, e ad ogni accettazione parziale (`m < k`) **riavvolge tutto e riesegue gli `m+1` token accettati**!
   - `hc_combine_mix` → **assente**: 80 mixer × 6 lanci + 40 `hc_combine` non fusi.
2. **`stream_group` nel prefill SERIALIZZA compute e DMA e crea 1.920 thread OS per chunk** (`crates/rustico-cuda/src/experts.rs:305–382`):
   - Righe 349–352: `main.record(&ev); upload_stream.wait(&ev);` obbliga `upload_stream` ad attendere il completamento di tutto il lavoro già accodato su `main` (compreso il gruppo `k`!) prima di iniziare il DMA del gruppo `k+1`, **annullando il double-buffering**; inoltre `st.last.synchronize()` (riga 327) blocca la CPU prima del `memcpy` in pinned; e `std::thread::scope` (riga 335) crea e distrugge 4 thread OS per ogni gruppo di 16 esperti (12 gruppi × 40 layer = 1.920 spawn per chunk), senza overlap tra layer `L` e layer `L+1`.
   - Risultato: `pp4096` fa 645 tok/s contro un tetto PCIe di ~2.900 tok/s (a 6,3 GB/s) o ~5.500 tok/s (a 12 GB/s con `iommu=pt`) — sfruttiamo solo il **~22%** del bus!
3. **`mmvq_grouped` su CUDA NON condivide i pesi fra token dello stesso esperto** (`crates/rustico-cuda/kernels/mmvq.cu:540–567`, `backend.rs:2972`):
   - Lancia `mmvq_impl<T, 1>` separatamente per ogni coppia `(esperto, token)`: se 4 token di verify scelgono lo stesso esperto in VRAM, lo legge **4 volte** dalla VRAM invece di 1 (`EXPDEC` / `native_gu_multi_kernel` in Strata).
4. **`mmvq_impl<T, NC>` sui pesi densi decodifica i pesi `NC` volte in verify** (`crates/rustico-cuda/kernels/mmvq.cu:415–421`):
   - Chiama `vec_dot<T>(wr[i] + kbx * ts, ...)` *dentro* il loop `for (int j = 0; j < NC; ++j)` su attivazioni `q8_1` non interlacciate! In Strata `native_mmvq_il` legge `q8_1` interlacciato e decodifica i pesi **1 sola volta** per tutti i `2..8` token usando la tabella `kIlRowsShared` per `sm_86`.
5. **`CpuExperts::run` decodifica le righe IQ `cnt` volte, esegue SwiGLU+Q8_K in single-thread e usa 2 barriere per layer** (`crates/rustico-cpu/src/kernels/experts.rs:208–270`, `threads.rs:55`):
   - Riga 230–235: `for p in pairs { f(row, &xq[tok]) }` re-decodifica la riga IQ (compute-bound!) per ogni token invece di decodificare 64 valori una volta in AVX-512 e fare `maddubs + vpdpwssd` su `cnt` token (`iq_avx512.cpp` di Strata).
   - Riga 240–246: SwiGLU + `quantize_q8k` gira **single-thread** tra fase 1 e fase 2 (2 barriere `ThreadPool::run` per layer = 80 barriere/token!).
   - `part(total, t, n)` assegna blocchi statici di righe: con `cnt` disomogenei (verify / prefill CPU share) crea sbilanciamento tra core; inoltre `spin = 200 µs` può far parcheggiare i worker tra layer e l'host thread non è pinnato su un core dedicato (core 0) separato dai worker (core 1..7).
   - Mancano `Q4_0` e `IQ1_S` in `rustico-cpu` (e `Q4_0` / `IQ1_S` in `mmvq.cu`).
6. **Ammissioni cache bloccanti sul percorso critico di `moe_ffn`** (`crates/rustico-cuda/src/experts.rs:244–275`, `backend.rs:3239–3246`):
   - `start_upload` gira *dopo* gli esperti CPU sul thread critico, fa `old.ready.synchronize()` + `st.last.synchronize()` + `copy_from_slice` da mmap a pinned + `pool.alloc` per 3 matrici ad ogni ammissione (ritardando `moe_combine` e il layer successivo).
7. **~1.600 lanci GPU/token (~4,7 ms di gap) e `q8_1` ricalcolato 4× sullo stesso `x`**:
   - In `moe_ffn`, `router` + `shared.up` + `shared.gate` + `shared.gate_inp` quantizzano `x` in `q8_1` 4 volte; `shared` fa `swiglu_f32` separato invece di `swiglu_q8_1`; `delta_net` fa 5 lanci/layer (30 × 5 = 150); `sparse_attention` fa 10+ lanci/layer + `upload_new(&starts)` per blocco; `hc_mix` + `hc_combine` fanno 6+1 lanci/mixer.
8. **VRAM sprecata su 6 GB (~150–400 MiB = +130–350 slot esperti persi!)**:
   - `Blas::scratch` (`quant.rs:943`) blocca **64 MiB permanenti** anche in decode; `admit_room` lascia 64+ MiB inutilizzati; manca la modalità KV `k8v4` (`Q8_0` K / `Q4_0` V, −170 MiB @ 64k con KL 0,010); manca `IQ1_S` per `GSQ-RCO-IQ2_S` (+19% slot esperti a parità di VRAM).
9. **Calibrazione `prefill_gpu_min_tokens` instabile sotto carico termico**:
   - In C5 sotto carico la calibrazione scendeva a `prefill_gpu_min_tokens = 2`, dirottando la verifica `k=2..4` nello streaming PCIe di tutti gli esperti mancanti (catastrofe da 115+ ms!).

---

## 4. Roofline e obiettivi realistici su RTX 3060 Laptop 6 GB

### Bilancio di un passo di decode `plain` (`M=1`, `GSQ-RCO-IQ3_XXS`, 58–75 slot/layer ≈ 75–84% hit rate)

| Componente | Oggi (`nsys` C8 / `budget-decode`) | Dopo `K1`–`K4` (stima) | Dopo `K6` (stima) |
|---|---:|---:|---:|
| GPU: pesi fissi + attenzione + DeltaNet + HC + `lm_head` | ~15,7 ms | ~9,5–11,5 ms | ~9,0–10,5 ms |
| Gap lanci GPU (~1.600 → ~650 → graph/doorbell) | ~4,7 ms | ~1,8–2,2 ms | ~0,5–1,0 ms |
| CPU: esperti mancanti (~65–85 MB/tok, sovrapposti in parte alla GPU) | ~12,9 ms di stall esposto | ~5,5–8,0 ms (AVX-512 fuso + L3 PF + cache più ampia) | ~4,5–7,0 ms (con PCIe share async se `iommu=pt`) |
| **Totale `plain` (`M=1`, cool)** | **~25–28 ms (35–40 tok/s)** | **~18–21 ms (~48–55 tok/s)** | **~16–19 ms (~52–62 tok/s)** |

### Obiettivi misurabili (tarati su **Strata 0.1.77 reale misurato in K0** su questa stessa RTX 3060 6 GB)

| Metrica (`GSQ-RCO-IQ3_XXS`, RTX 3060 Laptop 6 GB, `--ctx 8192`, PCIe 6,3–6,6 GB/s) | `rustico` oggi (`K0`) | **Strata reale (`K0`)** | Target `K1`–`K5` | Target `K6` / Parità Strata |
|---|---:|---:|---:|---:|
| **Decode `plain` mediana** (`stream_bench.py --runs 2`) | **31,0 tok/s** (bench warm: 49,4) | **64,8 tok/s** (`nomtp`, 0 draft) | **52–60 tok/s** | **≥ 62–65 tok/s** |
| **Decode speculativo `MTP`** (`stream_bench.py`, `code` / mediana) | < plain (spento, D-040) | **69,3 (71,8) / 68,5 tok/s** | **62–72 tok/s** | **≥ 68–75 tok/s** |
| **Prompt lungo 7.305 token** (`serve`) | **253,7 tok/s** (28,80 s) | **1.131–1.195 tok/s** (6,11–6,46 s) | **1.100–1.300 tok/s** | **≥ 1.200 tok/s** (`2.200+` con `iommu=pt`) |
| **Prefill `pp4096` (`bench --batch 4096`)** | **580,4 tok/s** | ~1.100+ tok/s | **1.100–1.400 tok/s** | **≥ 1.200 tok/s** |
| **Rapporto verifica `r`** (`k=1..4`, testo reale) | salto `2,24×` a `k=2` (`35,9→80,5 ms`) | — | **≤ 0,35–0,45** (6 GB) | **≤ 0,35** |
| **Memoria @ 64k** | ≤ 5,8 GB senza OOM | ≤ 5,5 GB (@8k) | ≤ 5,8 GB senza OOM | ≤ 5,8 GB senza OOM |

---

## 5. Piano operativo per fasi (`K0`–`K6`)

### K0 — Baseline pulita, benchmark di Strata su 6 GB e verifica PCIe `iommu=pt` — **COMPLETATA (2026-12-20)**
- Report completo salvato in [`docs/bench/2026-12-20-cuda-strata-baseline.md`](bench/2026-12-20-cuda-strata-baseline.md).
- **Esito chiave:** sulla stessa RTX 3060 Laptop 6 GB (`GSQ-RCO-IQ3_XXS`, PCIe 6,3–6,6 GB/s, IOMMU `DMA-FQ`), `Strata 0.1.77` raggiunge **`64,8 tok/s` senza MTP** (hit rate **82,9–84,6%** con soli 1.937 slot!) e **`68,5 tok/s` con MTP** (`code` 71,8, `essay3` 73,0), e **`1.194,7 tok/s`** sul prompt da 7.305 token via prefill **layer-major** (vs `rustico` `31,0 tok/s` e `253,7 tok/s`).
- Scoperte di `K0` incorporate nelle fasi sotto:
  1. **Cache esperti lenta ad adattarsi** in `rustico` (`half_life=256`, `admit_margin=1.0`, `max_uploads_per_layer=1`) → portata in **K1.5** (impatto enorme e immediato su `stream_bench.py`: 31 → ~48+ tok/s!).
  2. **Host thread inattivo in `ThreadPool::run`** (`7` core invece di `8` come Strata `host draining too`) → portata in **K3.2** (+14% CPU gratis!).
  3. **Prefill `layer-major` con `R` in RAM pinned** + `--prefix-block` che spezzava i chunk da 4096 a 1024 → aggiunti in **K2.1 / K2.4** (è ciò che porta `7K prompt` da 254 a **~1.200 tok/s** anche a 6,3 GB/s!).
  4. **`nsys` mostra `matvec_bf16` + `matvec_f32` = 10% del tempo GPU e `quantize_q8_1` = 9.835 chiamate (4%)** → aggiunti in **K4.3**.
  5. **`rustico serve` su laptop usa già `q8_0 / q4_0` (`k8v4`) di default** (non serve aggiungerlo come preset).

---

### K1 — Quick Wins & Infrastruttura Zero-Overhead (parità SYCL Fase 0 + Cache adattiva rapida)
Obiettivo: sbloccare le feature già pronte nei crate condivisi con **0 MB di VRAM extra**, fissare la politica della cache esperti (scoperta #1 di `K0`) e recuperare VRAM.

- **K1.1 — GPU `argmax_rows` e `top_k_rows` + `matmul_argmax` / `matmul_top_k` su `CudaBackend`** (`crates/rustico-cuda/kernels/basic.cu`, `src/{ops.rs,backend.rs}`):
  - Portare il kernel a 2 stadi (`argmax_rows` / `topk_rows`, 2 KB shared memory, `8 B/riga` D2H in greedy e `~8×k B/riga` per `top_k ≤ 64`) implementando `Backend::top_k_rows`, `matmul_argmax` e `matmul_top_k`.
  - Elimina il D2H da **1 MB/riga** e il sort CPU in decode greedy, Playground (`temp=0,7, top_k=40`), verify e MTP.
  - **Nota VRAM 6 GB**: *non* duplicare `lm_head` in `W4G128` (+262 MB) di default su ≤ 8 GB perché toglierebbe ~230 slot esperti; lasciarlo opzionale (`--fast-lm-head` / auto solo con VRAM ≥ 12 GB, oppure dopo misura A/B su 6 GB).
- **K1.2 — `snapshots_supported() == true` su `CudaBackend` (DeltaNet lazy replay + Engram/Attention O(1))** (`crates/rustico-cuda/kernels/blocks.cu`, `src/backend.rs`):
  - Portare esattamente il meccanismo `S0.4` già validato su SYCL: log compatto `(conv, g, beta)` da ~32 KB/token invece di copiare 30 × 2 MB = 60 MB di `ssm` in `spec_begin`, replay lazy in `dn_delta` (con flush su `save_delta_net`/`copy_delta_net`), `engram_capture/restore`, `truncate_attention` `O(1)` senza D2H (tenendo `idx_raw` per finestra).
  - Test bit-identico `delta_net_lazy_replay_matches_sequential_bit_for_bit` in `crates/rustico-cuda/tests/`.
  - Abbatte `spec_begin` + rollback da **~25–40 ms → < 0,1 ms**.
- **K1.3 — Calibrazione `prefill_gpu_min_tokens` robusta** (`crates/rustico-moe/src/lib.rs`, `crates/rustico-cli/src/gpu.rs`):
  - Imporre un floor sensato (`>= 16` o `>= 24`) per i batch di verify così che un picco termico all'avvio non mandi mai `k=2..8` sullo streaming PCIe (il bug osservato in `2026-12-18-c5-mtp-min-p.md`).
- **K1.4 — Recupero VRAM per la cache esperti su 6 GB**:
  - `Blas::scratch` (`quant.rs:943`): allocare il tile da 64 MiB **on-demand solo quando entra nell'SGEMM dequantizzato** (e rilasciarlo al pool finito il prefill) → **+64 MiB subito (+55 slot esperti)**.
  - Ridurre il margine morto `64 << 20` in `admit_room` (`backend.rs:2799`) al minimo misurato (~16 MiB) → **+48 MiB (+42 slot)**.
  - Aggiungere `mmvq_iq1_s` + `cpu::iq1_s` per abilitare `GSQ-RCO-IQ2_S` (esperti −16% byte → **+19% slot in VRAM** a parità di 6 GB).
- **K1.5 — Adattamento rapido della cache esperti (scoperta #1 di `K0`)** (`crates/rustico-moe/src/cache.rs`, `crates/rustico-cuda/src/{experts.rs,backend.rs}`):
  - Oggi su 6 GB (`half_life = 256`, `admit_margin = 1,0`, `max_uploads_per_layer = 1`) la cache impiega centinaia di token ad adattarsi al cambio di prompt (`31,0 tok/s` su `stream_bench.py` vs `49,4 tok/s` a cache calda!).
  - Tarare la politica per cache a bassa/media copertura (≤ 30% degli esperti): decadimento rapido stile Strata (`half_life ≈ 16–32` token, `admit_margin = 0,5`, fino a `2–4` ammissioni/layer senza blocco), slot VRAM pre-allocati per layer e staging ring più ampio (8 buffer, senza `synchronize()` bloccante sul thread critico!).
  - Target: hit rate su `stream_bench.py` verso **80–85%** (come Strata 82,9–84,6%) → **`stream_bench.py` da `31,0` verso `~46–52 tok/s` già a fine K1!**
- **Accettazione K1**: test unitari `argmax`/`topk`/`dn_lazy` bit-identici; golden CUDA invariati; `stream_bench.py` ≥ **45 tok/s** (da 31,0), rollback speculative < 0,2 ms, +95 slot esperti extra.

---

### K2 — Prefill livello Strata (645 → 1.500–2.200+ tok/s)
Obiettivo: colmare il divario più ampio rispetto a Strata (2–3× sul prefill) eliminando le serializzazioni di `stream_group`.

- **K2.1 — Anello VRAM di prefill in byte + stager persistente + overlap reale DMA/Compute** (`crates/rustico-cuda/src/experts.rs`, `src/backend.rs`):
  - **Rimuovere il bug di serializzazione** (`experts.rs:349–352`): mai fare `upload_stream.wait(main_stream_all)`; associare a ciascuno slot dell'anello di prefill (es. 4–8 slot dimensionati in **byte**, ~96–192 MiB totali presi via `C1b` lend) il proprio `Event` `compute_done` (atteso da `upload_stream` solo quando *quello specifico slot* viene riutilizzato) e `upload_done` (atteso da `main` solo prima di lanciare `experts_mmq` su quello slot).
  - **Thread pool stager persistente** (4 thread, come `strata-stage`): elimina i 1.920 `std::thread::scope` spawn per chunk!
  - **Overlap layer `L` / `L+1` + `PREFILL_ROUTED_STREAM`**: appena il router del layer `L` produce gli ID mancanti, il thread stager inizia immediatamente il flusso nell'anello senza aspettare la fine dei kernel densi/shared; a fine layer `L`, il `main` stream esegue subito attenzione/DeltaNet/HC del layer `L+1` mentre eventuali upload residui o i primi esperti prefetched di `L+1` viaggiano su `upload_stream`.
  - **Prefill scratch compaction (`PF_GROUP_SCRATCH`)**: in `experts_mmq` allocare `gu`/`aq` per la dimensione di un singolo gruppo dell'anello invece che per tutti gli `n_gpu` pair → riduce la VRAM prestata da `C1b` (meno slot sfrattati!).
- **K2.2 — Prefill CPU share v2 (`PREFILL_CPU_SHARE_NT`) fino a 2.048–3.072 token** (`crates/rustico-cuda/src/backend.rs`):
  - Scaricare verso la CPU **solo i token effettivamente usati** dagli esperti assegnati alla CPU (gather/download selettivo invece di scaricare l'intero `x` `n × 2048` ad ogni layer!).
  - Abbinare i kernel CPU multi-token AVX-512 di `K3.1` + misura online per layer dei tempi CPU vs DMA (`auto` come Strata `STRATA_PREFILL_CPU_SHARE=auto`, `NT=8..32`, cap `3072`).
- **K2.3 — Ottimizzazioni prefill GPU (`sm_86`) & Bulk Refill post-lend**:
  - `DEQUANT_WIDE` per i pesi densi K-quant/IQ4_XS quando non su MMQ; verifica `qsa_flash` con KV `q8_0`/`k8v4` su Tensor Core (`mma.sync` / `f16`).
  - **Bulk async refill post-`lend`** (`C1b`): dopo un chunk lungo che ha prestato slot esperti, accodare su `upload_stream` il ricaricamento asincrono in background dei top-N esperti (dai punteggi LFU già in memoria), evitando il crollo post-prefill (37 → 23 tok/s) misurato in `2026-12-18-c1b-lend.md`.
- **K2.4 — Prefill `layer-major` con residual stream `R` in RAM pinned & fix `--prefix-block` (scoperta #3 di `K0`)**:
  - In `K0` è emerso che su un prompt da 7.305 token, `rustico serve` faceva 8 chunk da 1.024 (`--prefix-block 1024`) trasferendo 11,2 GB di esperti **8 volte** (253,7 tok/s), mentre Strata usa un **walk `layer-major`** con il residual stream `R` in RAM pinned (~120 MB per 8K token): esegue attenzione/DeltaNet in sub-chunk da 2.048 token per restare in 6 GB e streama gli esperti di ogni layer **1 sola volta** per tutto il super-chunk da 8K (**1.195 tok/s** sullo stesso PCIe 6,3 GB/s!).
  - (a) Non troncare `idle_chunk` su `--prefix-block` per prompt lunghi quando non si è su un checkpoint da salvare (o salvare checkpoint a multipli del chunk su 6 GB); (b) implementare il pass `layer-major` per prompt > `idle_chunk` su GPU con cache parziale (≤ 30% degli esperti).
- **Accettazione K2**: prompt 7.305 tok ≥ **1.100–1.250 tok/s** (parità Strata sullo stesso PCIe 6,3 GB/s; ≥ 2.000 con `iommu=pt`), `pp512` ≥ **600 tok/s**, nessuna regressione su golden CUDA, nessun OOM a 64k con cache calda.

---

### K3 — Esperti CPU AVX-512 Multi-Token, Fusione Barriere, L3 Prefetch & Cache Async
Obiettivo: attaccare il **39–55% del tempo di decode** (gli esperti CPU mancanti su i7-11800H + DDR4).

- **K3.1 — Kernel CPU AVX-512 multi-token decode-once** (`crates/rustico-cpu/src/kernels/{avx512.rs,experts.rs}`):
  - Portare il pattern di `../Strata/engine/src/kernels/cpu/iq_avx512.cpp` (MIT) per `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_M` (+ aggiungere `Q4_0` e `IQ1_S` su AVX2/AVX-512):
    - Decodifica ogni chunk di 64 pesi **una sola volta** in `(g: __m512i, m: __mmask64, sc: __m512i)` (usando `_mm512_i32gather_epi64/32` che su Tiger Lake è veloce, con switch A/B `RUSTICO_CPU_GATHER=0|1`) e lo applica a **`1..8` token in parallelo** (`_mm512_mask_sub_epi8` + `_mm512_maddubs_epi16` + `_mm512_dpwssd_epi32` in registri ZMM distinti per token).
    - Bit-identico al percorso 1-token per ogni singolo token (test `multi_token_matches_single_bit_for_bit`).
    - Effetto atteso: a `M=1` +5–15% (prefetch distance 2048 B + riduzione overhead), a `k=2..8` (verify e prefill CPU share) **2–3,5× più veloce** sugli esperti condivisi da più token!
- **K3.2 — Fusione 2-fasi → 1-barriera + Work-Stealing Atomico + Pinning Host/Worker** (`crates/rustico-cpu/src/{threads.rs,kernels/experts.rs}`):
  - **Eliminare il loop seriale SwiGLU + `quantize_q8k`** (`experts.rs:240–246`) e la doppia barriera `ThreadPool::run`: per ogni esperto (o sotto-blocco di righe), calcolare gate+up e SwiGLU+Q8_K in parallelo dentro i worker (oppure in una singola `ThreadPool::run` con barriera spin leggera tra fase 1 e fase 2 e quantizzazione Q8_K parallela AVX-512!).
  - Sostituire `part(total, t, n)` con **contatore atomico di task** (~3–4 task/thread, tipo `--pool-tasks` di Strata) per eliminare il tail latency quando gli esperti hanno `cnt` diversi in verify/prefill.
  - **Pinning pulito + host thread che partecipa al calcolo (`pool_affinity_linux.hpp`, scoperta #2 di `K0`)**: pinnare esplicitamente il thread host sul core fisico 0 e i 7 worker sui core fisici `1..7` (mai SMT sibling!), e **far partecipare il thread host (`draining too`) al contatore atomico dei task** invece di tenerlo in `spin_loop()` inattivo (**8 core fisici invece di 7 = +14% throughput CPU gratuito!**); aumentare `spin` a `800–1500 µs` (copre il tempo del mixer GPU tra due layer MoE così i worker non vanno mai in `futex_wait` durante la generazione!).
- **K3.3 — L3 Prefetch speculativo sui worker inattivi (`STRATA_L3_PF`)** (`crates/rustico-cpu/src/kernels/experts.rs`, `crates/rustico-cuda/src/backend.rs`):
  - Durante il mixer GPU del layer `L+1` (~0,35 ms/layer), i 7 worker CPU sono inattivi. Con i router tenuti anche in RAM (~80 MiB totali) o usando i top-4 esperti non residenti predetti in `moe_prefetch`, i worker prefetchano le proprie righe (con assegnazione statica delle righe per worker, `POOL_STATIC`) nella **L3 da 24 MB** dell'i7-11800H, interrompendosi immediatamente appena arrivano i veri routing ID del layer `L+1`.
  - **0 cambio di bit**, +4–6% decode atteso (Strata misura +5,8–6,0% su DDR4).
- **K3.4 — Ammissioni cache non bloccanti (`ADAPT_LAG=2` + slot pre-allocati + copy thread ausiliario) e rivalutazione PCIe Share async (`C3` v2 + `ADAPT_FETCH`)** (`crates/rustico-cuda/src/experts.rs`, `src/backend.rs`):
  - Pre-allocare gli `slots_per_layer` buffer VRAM a dimensione fissa per layer (elimina `pool.alloc` / `drop` continui e frammentazione).
  - Spostare `copy_from_slice` (mmap → staging pinned) e la sottomissione del DMA di ammissione su un **thread ausiliario** (su core SMT sibling dell'host, come `--aux-cpus` di Strata), con politica `ADAPT_LAG=2` (mai `old.ready.synchronize()` o `st.last.synchronize()` sul thread critico!).
  - **Solo se K0 conferma PCIe ≥ 10 GB/s (con `iommu=pt`)**: implementare PCIe share **realmente sovrapposto** (il thread ausiliario copia gli esperti PCIe in pinned appena arrivano gli ID di routing *mentre* il pool CPU parte sugli altri mancanti; lancio GPU separato per gli esperti arrivati via PCIe, e con `ADAPT_FETCH=2` l'esperto portato via PCIe con punteggio alto viene scritto direttamente in uno slot della cache come ammissione gratuita!).
- **Accettazione K3**: micro-benchmark CPU `rustico-cpu` (+20–30% a 1 tok, ≥ 2,5× a 4 tok condivisi); decode `plain` end-to-end verso **45–52 tok/s** su RTX 3060 6 GB; bit-identico con `K3.3` acceso/spento.

---

### K4 — Verifica Multi-Token GPU Economica (`r`: 0,90 → ≤ 0,40) & Fusioni GPU Decode
Obiettivo: eliminare il collo GPU del verify (C4) e dimezzare i ~1.600 lanci/token del decode (`C8`).

- **K4.1 — `mmvq_grouped_sorted` per-esperto + `EXPDEC`** (`crates/rustico-cuda/kernels/mmvq.cu`, `src/{quant.rs,backend.rs}`):
  - Raggruppare i token GPU per esperto (`segments` è già ordinato per esperto in `backend.rs:2900`!).
  - Nuovo kernel `mmvq_expert_multi_<T>` (porting di `native_gu_multi_kernel` + `expdec_gu_kernel` di Strata `iq_kernels.cu`, `EXPERTDEC.md`):
    - Un blocco legge i pesi di 1 esperto **una sola volta** e li applica a tutti i suoi `1..8` token (a gruppi di 4);
    - Le attivazioni `q8_1` dei token del gruppo sono copiate in **shared memory** senza conflitti di banco (`EXPDEC`), e i codebook `iq2`/`iq3` in shared memory;
    - Stesso albero di riduzione del singolo token → **bit-identico** al percorso `n=1` (test `sorted_expert_slots_match_single_bit_for_bit`).
- **K4.2 — `mmvq_il` denso multi-colonna interlacciato con tabella `sm_86`** (`crates/rustico-cuda/kernels/mmvq.cu`, `src/quant.rs`):
  - Correggere il difetto critico di `mmvq_impl<T, NC>` (`mmvq.cu:416`): decodificare ogni blocco peso (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q4_0`) **una sola volta** e moltiplicarlo contro tutti i `2..8` token usando attivazioni `q8_1` interlacciate (`q8_1_il.cuh` di Strata) e la tabella di righe-per-warp `kIlRowsShared` misurata su RTX 3060 (`MMVQ_IL_TABLE.md`).
  - Stesso ordine di somma di `NC=1` → **bit-identico**!
- **K4.3 — Fusioni GPU del percorso decode (~1.600 → ~650 lanci/token, −2,5 / −3,5 ms/tok)** (`crates/rustico-cuda/kernels/blocks.cu`, `src/backend.rs`):
  - **`hc_combine_mix` fuso** (`HC_UPMIX` + `GR_UP75`): `hc_combine` + `rms_norm` fuso + `hc_up` fuso con `hc_gated_mean` → da 7 lanci a **3 lanci/mixer** (−240 lanci/tok).
  - **`delta_net` fuso** (come SYCL `S2.1`): `dn_conv_l2` (conv1d + SiLU + L2 norm) + `dn_delta_norm_gate` (ricorrenza + gated RMSNorm `silu(z)` in un solo kernel, `float4`-coalesced su `ssm`) → −90 lanci/tok.
  - **`sparse_attention` fuso** (come SYCL `S2.2` + `QSAROWS.md`):
    - `qsa_prep` (split Q/gate + norm Q/K + RoPE in-kernel con `pos0 + t` senza `upload_new(&pos)` + `kv_store` K/V + `qsa_pool` + RoPE pool);
    - `qsa_scores_rows` con query nei registri per `k=2..8` (`QSAROWS.md`, ~20 µs in meno per riga/chiamata a contesto lungo);
    - `qsa_attend` `dense_pos0` che salta `qsa_scores`/`qsa_select` finché `st.len <= top_k` (già parzialmente presente, eliminare allocazioni inutili).
  - **`q8_1` condiviso in `moe_ffn` + `swiglu_q8_1` sullo shared expert + accelerazione `matvec_f32`/`matvec_bf16` (10% del tempo GPU in `K0` `nsys`!)**: quantizza `x` in `q8_1` **1 sola volta** e lo riusa per `router`, `shared.up`, `shared.gate`, `shared.gate_inp` (−160 quantizzazioni `q8_1`/tok!), fonde `shared.up`+`shared.gate` con `swiglu_q8_1` (−40 lanci/tok), e ottimizza i piccoli matvec `F32`/`BF16` (`router` `256×2048`, `beta_alpha`, `hc`, `shared.gate_inp`) con caricamenti `float4`/`bfloat162` coalesced e multi-riga warp (o `bf16` repacked).
  - **Zero `upload_new` per-layer**: usare `upload_ring` (pinned già esistente in `CudaBackend`!) per i metadata di `moe_ffn` (`ptrs`, `ids`, `slot_of`, `wts`) e `engram`, eliminando 40+ allocazioni/copie pageable per token.
- **K4.4 — `Q4_0` in `mmvq.cu`**: aggiungere `mmvq_q4_0` (così anche `AutoRound-Q4_0` e `Qwen4-35B-A3B-Q4_0` girano veloci su CUDA oltre che su SYCL).
- **Accettazione K4**: test unitari bit-identici per `mmvq_expert_multi`, `mmvq_il`, `hc_combine_mix`, `dn_conv_l2`, `dn_delta_norm_gate`, `qsa_prep`; `rustico bench --verify 1,2,3,4,5,6,7 --verify-text ...` → **`r ≤ 0,50` su 6 GB** (eliminato il salto 3× a `k=2`!); `plain` decode ≥ **48–55 tok/s**.

---

### K5 — Speculative Decoding veloce su CUDA (MTP + Prompt-Lookup + `temp > 0` + DFlash2)
Dipende da `K1.2` (`snapshots_supported`), `K3.1` (CPU multi-token) e `K4.1–K4.2` (`r ≤ 0,50`).

- **K5.1 — Fast MTP Draft Head su CUDA (`Backend::matmul_draft_top_k`)** (`crates/rustico-cuda/kernels/mmvq.cu`, `src/{quant.rs,backend.rs}`):
  - Implementare `matmul_draft_top_k` su `CudaBackend` eseguendo `mmvq` + `argmax`/`topk` **solo sul sub-vocab `0..draft_vocab` (es. `65536` o `131072`) + finestra 128 speciali** (**0 MB di VRAM extra**!): taglia il costo del `lm_head` del drafter di **2–3,8×** (`~2,0 ms → ~0,55–0,8 ms` per draft step) senza MAI alterare la distribuzione target (che verifica sempre sull'intero vocabolario `248.320`!).
  - Verificare `blk.40` (esperti Q4_K / Q8_0): se gli esperti di `blk.40` stanno in RAM (hybrid), assicurarsi che il costo del singolo draft step resti **< 1,5 ms** (eventuale cache dedicata piccola o alta priorità per gli slot caldi di `blk.40`, oppure verifica A/B tenendolo hybrid vs CPU AVX2 Q4_K).
- **K5.2 — Prompt-Lookup (`6..3` / `6..4`) + MTP su CUDA (greedy e `temp = 0,7`)**:
  - Lo scheduler v3 (`V3`–`V4` in `crates/rustico-engine/src/scheduler.rs` e `model.rs`) ha già:
    - Prompt-Lookup a suffisso variabile (`6..3` greedy, `6..4` sampled) a **costo draft 0 ms**;
    - MTP con confidence early-exit (`cum_q < 0,25` in sampled, `--spec-min-p` in greedy);
    - Speculative sampling matematicamente esatto (Leviathan et al. 2023) per `temperature > 0` (Playground default `temp=0,7, top_p=0,95, top_k=40`);
    - `SpecCosts` online che sceglie `k*` ottimo e spegne automaticamente la speculazione se `r` non paga.
  - Misurare su RTX 3060 6 GB con `stream_bench.py` e Playground (`temp=0,0` e `temp=0,7`) e verificare MD5 greedy bit-identico (`--expert-cache 0` / deterministico) e TVD esatto a `temp > 0`. Aggiornare **D-040** in `PROGRESS.md` in base ai numeri reali!
- **K5.3 — Valutazione DFlash2 su CUDA (opzionale, condizionata a K5.2)**:
  - Solo se `K5.2` conferma `r ≤ 0,45` **e** c'è margine VRAM (su 12 GB sicuramente sì; su 6 GB un DFlash2 `Q4_0` da ~220 MB toglie ~195 slot esperti, quindi va misurato il saldo netto contro MTP!).
  - Riferimento MIT: `../Strata/engine/src/kernels/cuda/dflash2.cu` + `q4_dflash2_bw.cu`.
- **Accettazione K5**: bench salvato in `docs/bench/` con `plain`, `ngram`/lookup, `mtp` (auto e force) a `temp=0,0` e `temp=0,7`; guadagno netto positivo su codice/chat/agent (almeno ≥ +20–50% su codice, ≥ +10–25% su prosa/chat, mai peggio di `plain` in `auto`).

---

### K6 — CUDA Graphs con Hybrid Doorbell (`D-035`) & Validazione Finale A/B vs Strata
- **K6.1 — Rivalutazione `nsys` post-K4 e CUDA Graphs ibridi**:
  - Dopo `K4.3` (650 lanci/token invece di 1.600), rieseguire il profilo `nsys` di `C8` per misurare quanti ms di gap fra lanci restano.
  - Se i gap superano ancora **1,5 ms/token** (≥ 8% del passo):
    1. Introdurre **workspace a indirizzi stabili** per il decode/verify (`M <= 8`, pochi MB fissi dal pool) per gli scratch dei blocchi GPU.
    2. Catturare un **CUDA Graph per larghezza `M ∈ {1, 2, 3, 4}`** per i segmenti fissi (o single-graph con **mapped-memory doorbell** GPU↔CPU come `../Strata/engine/src/inkling2/hybrid_doorbell.cu`: la GPU scrive il flag `A` in memoria pinned quando i router logits sono pronti, il thread host serve il pool CPU senza uscire dal loop e scrive il flag `B`, e il grafo GPU riparte con `cuStreamWaitValue32` senza mai sincronizzare il driver!).
    3. Tenere il grafo solo se il guadagno netto A/B supera almeno il +5% al netto del rumore termico; altrimenti chiudere definitivamente `D-035` con la misura.
- **K6.2 — Validazione finale A/B contro Strata su RTX 3060 6 GB**:
  - Suite completa alternata A/B (`rustico` vs `Strata` sullo stesso modello e stessi prompt, stato termico controllato):
    - `pp512`, `pp4096`, `pp16k`, `pp32k`;
    - `tg128` @ `depth 0, 4096, 32768, 65536`;
    - `stream_bench.py` (codice, prosa, chat, `temp=0,0` e `temp=0,7`);
    - picco VRAM @ 64k (≤ 5,8 GB senza OOM) e needle-in-a-haystack;
    - golden CUDA (`--features golden -- --ignored`) + MD5 greedy speculative identico;
    - `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, `cargo test --workspace --release`.
  - Report finale in `docs/bench/AAAA-MM-GG-cuda-strata-v2.md`, aggiornamento `PROGRESS.md`, `MILESTONES.md`, `THIRD_PARTY.md`, e merge di `feature/cuda-strata-perf` in `develop` (senza push).

---

## 6. Dipendenze, stime di impatto e rischi

| Fase | Dipende da | Impatto atteso (ipotesi da misurare) | Rischio principale |
|---|---|---|---|
| **K0** Baseline + Strata 6 GB + `iommu=pt` | — | Fissa il target vero; `iommu=pt` può raddoppiare PCIe (6,3 → ~12 GB/s) | Richiede consenso utente per eventuale parametro kernel `iommu=pt` |
| **K1** GPU argmax/topk + `dn_lazy` + VRAM | K0 | +5–10% plain; rollback −99%; +95–250 slot esperti | Correttezza bit-esatta di `dn_lazy` su partial accept / checkpoint |
| **K2** Prefill ring + stager + CPU share v2 | K1 | **Prefill 2,5–3,5×** (`pp4096` 645 → 1.500–2.200+ tok/s) | Race condition eventi DMA/compute su `upload_stream` (mitigare con test stress + `compute-sanitizer`) |
| **K3** CPU AVX-512 multi-token + 1-barriera + L3 PF + Cache async | K1 | **Decode plain +15–30%**; CPU verify **2–3,5×** | Contesa banda DDR4 tra worker CPU e DMA; rumore termico CPU/GPU sul laptop |
| **K4** `mmvq_expert_multi` (`EXPDEC`) + `mmvq_il` + fusioni GPU | K1 | **`r` da ~0,90 → ≤ 0,40–0,50**; decode plain +10–15% | Bit-identità tra `n=1` e `n=2..8` (obbligatorio test bit-for-bit) |
| **K5** Fast MTP draft head + Prompt-Lookup + `temp > 0` | K1, K3, K4 | **+20–60% decode** su codice/chat/agent (sia greedy che `temp=0,7`) | Su 6 GB i miss CPU di `blk.40` possono alzare `draft_ms` se non mitigati |
| **K6** CUDA Graphs + Doorbell & Validazione A/B | K4, K5 | +5–10% decode residuo (se i gap restano > 1,5 ms) | Complessità indirizzi stabili su `CudaBackend` (solo se giustificato da `nsys`) |

---

## 7. Cosa NON fare (lezioni già misurate da non ripetere)

- **Non** introdurre `STRATA_ROUTE_TAIL_SKIP` o `STRATA_ROUTE_PRIOR` di default: degradano la qualità sulle sessioni lunghe (Strata stesso li ha spenti dai default in 0.2.8 / 0.2.17).
- **Non** rifare il `C3` ingenuo con `stream_group` sincrono (già misurato a −6%…−22% in `2026-12-18-c3-decode-pcie-share.md`): il PCIe share in decode ha senso *solo* con copia asincrona realmente sovrapposta alla CPU e con PCIe ≥ 10 GB/s (`iommu=pt`).
- **Non** duplicare `lm_head` in `W4G128` (+262 MB) di default su GPU da 6 GB: su 6 GB ogni 262 MB vale ~230 slot esperti nella cache VRAM; usare invece `argmax_rows`/`topk_rows` (0 MB extra) e sub-vocab solo sul drafter MTP (`K5.1`, 0 MB extra).
- **Non** usare `STRATA_STAGE_PIN=1` su mmap in-place senza sincronizzazione rigorosa (Strata segnala corruzione dopo prompt 4096 in `DETAILS.md`).
- **Non** fare ottimizzazioni da 1–2% (`SIDE_MIXER`, piccoli switch `C9`) prima di aver chiuso `K1`–`K5`: sotto il rumore termico del laptop non sono nemmeno misurabili.
- **Non** cambiare il formato GGUF o introdurre file `.strata` proprietari: tutto legge GGUF standard (`APP.md`, `AGENTS.md` §5).

---

## 8. Verifiche obbligatorie a fine di ogni voce

1. `cargo test -p rustico-cuda --release` e `cargo test -p rustico-cpu --release`.
2. Golden CUDA: `RUSTICO_MODELS=$HOME/Modelli cargo test --workspace --release --features golden -- --ignored`.
3. `cargo clippy --workspace --all-targets -- -D warnings` e `cargo fmt --all -- --check`.
4. **Identità greedy dello speculative (`AGENTS.md` §6)**: stessi prompt greedy con e senza `--spec mtp --spec-force` a percorsi fissati (`--prefill-gpu-min-tokens 64 --no-prefill-cpu-share --cpu-threads 7 --expert-cache 0`) → MD5 bit-identico.
5. Bench A/B alternati (almeno 2 ripetizioni, stato termico e `calibration:` annotati, D-029) salvati in `docs/bench/` e registrati in `PROGRESS.md`.
