# 2026-12-20 — K0: Baseline CUDA `rustico` vs `Strata` su RTX 3060 Laptop 6 GB

Voce `K0` di [`docs/piano-cuda-v2.md`](../piano-cuda-v2.md). Branch `feature/cuda-strata-perf` (staccato da `develop` @ `1054a68`).

## Ambiente e hardware misurato

- **GPU:** NVIDIA GeForce RTX 3060 Laptop GPU (`GA106M`, `sm_86`, 5,67 GiB / 5.806 MiB totali, 5,55 GiB liberi), driver `595.104.02`, CUDA `13.2`.
- **CPU:** Intel Core i7-11800H (8 core fisici / 16 thread, AVX-512 F/BW/VL/VNNI/VBMI, 24 MB L3), governor `powersave`.
- **RAM:** 38 GiB DDR4 (~29 GiB disponibili); `rustico hw`: lettura **23,2–24,2 GB/s** (2 thread), **22,7–22,9 GB/s** (6–8 thread).
- **Bus PCIe (`rustico hw`):** H2D pinned **6,6 GB/s**, D2H pinned **6,5 GB/s**, H2D pageable **5,1 GB/s**, D2D **313,2 GB/s**. IOMMU attivo (`21 DMA-FQ`, nessun `iommu=pt` in `/proc/cmdline`).
- **Stato termico (D-029):** GPU fresca e senza thermal throttling durante tutte le prove (`40→76 °C`, clock `1.702–1.987 MHz`, `clocks_event_reasons = 0x0` o `0x4` sw power cap).
- **Modello:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (2 split: 14,47 GiB + Engram Q8_0 20,27 GiB), identico per entrambi i motori (per Strata preparato con `qwen4_split_gguf.py` + `iq_pack.py --compat-bf16` + `qwen4_mtp_rt.py --experts native` + `make_profile.py` uniforme).
- **Binari:**
  - `rustico` (`develop` @ `1054a68`, `CUDA_ARCHS=86 cargo build --release -p rustico-cli`);
  - `Strata` ufficiale `0.1.77-linux-x86_64-cuda-cuda13` (`strata`, server `0.1.78`).

---

## 1. Confronto diretto client-side (`scripts/stream_bench.py --runs 2 --max-tokens 256` + prompt 7.305 token)

Stessi identici 4 prompt (`code`, `essay1`, `essay2`, `essay3`, `temperature=0`, `enable_thinking=False`, 2 ripetizioni) + prompt lungo da `PROGRESS.md[:18000]` (**7.305 token**, 16 token in uscita), `--ctx 8192`:

| Metrica | `rustico` CUDA (`develop`) | `Strata` no-MTP (`--spec 2`, 0 draft) | `Strata` MTP (`--spec 3 --spec-min-p 0.5`) | Strata / rustico |
|---|---:|---:|---:|---:|
| **Decode mediana (8 risposte)** | **31,0 tok/s** | **64,8 tok/s** | **68,5 tok/s** | **2,09× / 2,21×** |
| `code` (run 0 / run 1) | 35,2 / 39,3 (**37,3**) | 60,4 / 60,3 (**60,3**) | 66,7 / 71,8 (**69,3**) | **1,86×** |
| `essay1` (run 0 / run 1) | 27,8 / 29,6 (**28,7**) | 63,6 / 62,3 (**63,0**) | 66,7 / 66,4 (**66,5**) | **2,32×** |
| `essay2` (run 0 / run 1) | 30,4 / 31,0 (**30,7**) | 66,3 / 66,0 (**66,1**) | 70,3 / 65,7 (**68,0**) | **2,21×** |
| `essay3` (run 0 / run 1) | 31,0 / 31,1 (**31,0**) | 68,4 / 66,9 (**67,6**) | 73,0 / 71,2 (**72,1**) | **2,33×** |
| TTFT corto (run 0 / run 1) | 0,82–1,73 s / 0,85–1,01 s | 0,47–0,71 s / 0,18 s | 0,51–0,92 s / 0,19–0,20 s | **~2–5×** |
| **Prompt lungo 7.305 tok** | **253,7 tok/s** (28,80 s) | **1.131,0 tok/s** (6,46 s) | **1.194,7 tok/s** (6,11 s) | **4,71×** |
| Slot esperti VRAM | **2.360** (59/layer, 23,2%) | **1.937** (18,9%) | **1.322** (12,9% + 512 MiB MTP) | — |
| Expert cache hit rate (su testo) | adattamento lento (`half_life=256`) | **82,9% – 84,6%** (+0,9–1,3% PCIe) | **79,6% – 83,5%** (+6,0–8,3% PCIe) | — |
| Drafts accettati (MTP) | n/a | 0 / 0 | 91/138 (65,9%) · 94/145 (64,8%) | — |
| VRAM picco / temp fine | 3.541 MiB / 71 °C (`0x0`) | 5.327 MiB / 74 °C (`0x4`) | 5.343 MiB / 76 °C (`0x0`) | — |

---

## 2. `rustico bench` CUDA (pp512, pp4096, tg128, verify `k=1..7` su testo reale)

Comando: `rustico bench --ctx 8192 --pp 512 --tg 128 --depth 0,4096 --batch 512 --cpu-threads 7 --prefill-gpu-min-tokens 64 --verify 1,2,3,4,5,6,7 --verify-reps 4 --verify-text scripts/data/verify_text.txt` (calibration `72,7 µs/pair`, `6,68 GB/s`, 58 slot/layer = 23,0%):

| depth | pp | pp tok/s | tg | tg tok/s | device used GB |
|--:|--:|--:|--:|--:|--:|
| 0 (cache fredda) | 512 | 125,0 | 128 | 18,84 | 5,38 |
| 4096 (cache calda, hit 88,1%) | 512 | 352,2 | 128 | **49,36** | 5,42 |
| 0 (`--pp 4096 --batch 4096`) | 4096 | **580,4** | 0 | — | 3,91 |

Curva di verifica a `depth = 4096` (testo reale `verify_text.txt`, cache calda):

| `k` | ms/passo | × `k=1` | ms/token | incremento Δ vs `k-1` |
|--:|--:|--:|--:|--:|
| 1 | **35,94** | 1,00× | 35,94 | — |
| 2 | **80,49** | **2,24×** | 40,25 | **+44,55 ms** (salto anomalo!) |
| 3 | **89,83** | 2,50× | 29,94 | +9,34 ms (`r = 0,26`) |
| 4 | **100,60** | 2,80× | 25,15 | +10,77 ms (`r = 0,30`) |
| 5 | 129,82 | 3,61× | 25,96 | +29,22 ms |
| 6 | 119,60 | 3,33× | 19,93 | −10,22 ms |
| 7 | 162,86 | 4,53× | 23,27 | +43,26 ms |

Contatori `MoE host time`:
- Bench `depth 0,4096 + verify`: `router wait 6,48 s`, **`CPU experts 20,55 s`**, `other 6,80 s` (13.440 chiamate).
- Bench `pp 4096 --batch 4096` (7,06 s totali): `router wait 2,61 s`, `other 3,08 s` (5,69 s = 81% spesi in `moe_ffn` / `stream_group` serializzato).

---

## 3. Profilo `nsys` (`verify k=1,2,4`, `rustico bench`)

Top kernel GPU e trasferimenti da `nsys profile --trace cuda --stats=true`:

| Kernel / Operazione | Quota GPU | Chiamate | Avg / Max | Nota |
|---|--:|--:|--:|---|
| `mmvq_q6_k_1/2/4` | 12% | 250 | `k=1` max 1,37 ms · `k=2` 1,81 ms · `k=4` **3,45 ms** | `lm_head` 248320×2048 decodifica i pesi `NC` volte |
| `mmvq_q8_0_*` (`1`/`1w`/`1w2`/`2`/`4`) | **18%** | 7.000 | `k=1` 7,3 µs → `k=4` 20,1 µs (2,75×) | HC + DeltaNet + QSA; `mmvq_il` lo taglia 2× |
| `mmvq_q5_k_1/2/4` | 11% | 925 | `k=1` 39,8 µs → `k=4` 104,0 µs (2,6×) | Pesi densi Q5_K |
| `matvec_bf16` + `matvec_f32` | **10%** | 3.600 | 12,4 µs / 9,7 µs | Router, `shared.gate_inp`, proiezioni F32/BF16 lente |
| `quantize_q8_1` | **4%** | **9.835** | 1,59 µs | ~390 chiamate/passo (input `x` riquantizzato 4× in `moe_ffn`) |
| `rms_norm_f32` + `hc_*` + `dn_*` | ~11% | ~9.100 | 1,5–15,9 µs | Kernel piccoli non fusi (~1.600 lanci/token) |
| `mmvq_grouped_iq*` | ~10% | ~1.700 | 12–25 µs | 1 chiamata per coppia `(esperto, token)`, nessun grouping per esperto |
| `[CUDA memcpy D2H]` | 3% | 2.029 | **318,8 MB** (max 67,1 MB / 11,1 ms) | Logit 1 MB/riga + copie stati DeltaNet |

---

## 4. Le 5 scoperte chiave di K0 (perché Strata fa 2,1–2,2× in decode e 4,7× in prefill)

1. **Adattamento rapido della cache esperti (+30 punti di hit rate con meno slot!):**
   Strata raggiunge **82,9–84,6% di hit rate** con soli **1.937 slot** (18,9%) usando `decay = 0,92` ogni 2 finestre (half-life ~16 token, contro `half_life = 256` di `rustico`!), `admit_margin = 0,50`, fino a 192 swap/round e `STRATA_ADAPT_FETCH=2`. Su `rustico bench @4096` quando la cache raggiunge 88,1% `rustico` gira già a **49,4 tok/s**, ma su `stream_bench.py` (prompt diversi da 256 token) l'adattamento lento lo frena a **31,0 tok/s**.
2. **Thread host che calcola gli esperti insieme ai 7 worker (8 core fisici invece di 7 = +14% CPU):**
   Strata gira con `7 pool workers (core 1–7) + host on core 0 (draining too)` e 24 task atomici per fase; `rustico` tiene il thread host in `spin_loop()` inattivo!
3. **Prefill `layer-major` con residual stream in RAM pinned (`1.195` vs `254 tok/s` = 4,71× sullo stesso PCIe 6,3 GB/s!):**
   `rustico serve` spezzava i 7.305 token in 8 chunk da 1.024 (`--prefix-block 1024`), trasferendo 11,2 GB di esperti **8 volte** (89,6 GB sul PCIe!); Strata tiene `R` in RAM pinned (~120 MB) e streama i 9.464 esperti **1 sola volta** (11,18 GB in 5,73 s) per tutti i 7.305 token!
4. **CUDA Graph + Hybrid Doorbell + fusioni GPU `sm_86`:**
   Spiega lo stacco finale tra `49,4 tok/s` (rustico a 88% hit) e `64,8 tok/s` (Strata `nomtp` a 84% hit): ~4,7 ms di gap lanci + `matvec_f32`/`bf16` (10% GPU) + 9.835 `quantize_q8_1` + 1 MB D2H `lm_head`.
5. **MTP vince anche su 6 GB (`64,8 → 68,5 tok/s`, `code 60,3 → 71,8 tok/s`):**
   Strata tiene `blk.40` (512 MiB) + draft head 106k token (170 MiB), ottenendo 65% di accettazione con `--spec 3 --spec-min-p 0.5`. In `rustico` possiamo riusare `lm_head` sul sub-vocab a **0 MiB extra**, tenendo ~150 slot esperti in più di Strata!
