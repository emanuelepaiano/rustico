# 2026-12-17 — Matvec degli esperti SYCL a prodotti interi per i tipi IQ: decode 55,1 → 59,4 tok/s

*Italiano · [English](2026-12-17-sycl-iq-experts.md)*

Stessa macchina e stesso modello di `2026-12-17-sycl-q8-rows.it.md` (Arc Pro B60, Qwen4-35B-A3B
GSQ-RCO-IQ3_XXS, modello intero sul dispositivo). Branch `feature/sycl-iq-experts` (sopra
`feature/sycl-short-rows`). Voce P5 di `docs/piano-prestazioni-b60.md`.

## Tempo del dispositivo per chiamata

Profilo del decode (`RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1 rustico bench --sycl 0 --pp 64 --tg 64`),
µs per chiamata (8 slot, gli esperti di un token), quantizzazione delle attivazioni compresa.

| matrice (`matvec_ids`) | chiamate/token | float (prima) | prodotto intero | GB/s dopo |
|---|--:|--:|--:|--:|
| IQ3_S 512×2048 (gate/up) | 36 | 28,8 | **24,2** | 149 |
| IQ3_S 2048×512 (down) | 30 | 33,8 | **26,6** | 135 |
| IQ2_XXS 512×2048 | 10 | 68,3 | **20,0** | 108 |
| IQ3_XXS 512×2048 | 6 | 67,2 | **24,1** | 133 |
| IQ3_XXS 2048×512 | 4 | 67,4 | **28,2** | 114 |
| IQ2_S 512×2048 | 18 | 26,2 | **20,9** | 127 |
| IQ2_XS 512×2048 | 8 | 24,3 | **20,7** | 115 |
| IQ1_M 512×2048 | 2 | 25,3 | **18,0** | 102 |

Su 64 token: 276,6 → 178 ms, **−1,5 ms per token**. Le soglie del piano (IQ2_XXS e IQ3_XXS ≥ 150 GB/s,
IQ3_S ≥ 200) non sono raggiunte; il guadagno per token è circa la stima del piano (−1,5 ms).

Provati e scartati:
- **Griglie in memoria locale**, l'idea originale di P5. Copiate per work-group di 4 o 8 sub-group (32 o
  64 righe), danno 181–182 ms contro 178: le letture passano dalla cache e non sono il collo di bottiglia.
- **Lane per riga.** 4/8/16/32 × 1 e 32 × 2: 8 è il migliore per gate/up e per down, 4 perde ~2 µs sul
  down, 16–32 fino a 10–20 µs.

## Modello

`rustico bench --pp 512 --tg 128 --depth 0,4096,16384 --ctx 20000`, dopo un run di riscaldamento.

| build | dispositivo | pp512 tok/s (0 / 4k / 16k) | tg128 tok/s (0 / 4k / 16k) |
|---|---|--:|--:|
| P4 (`c1898ed`) | 0 (OpenCL) | 510,1 / 447,8 / 429,9 | 55,06 / 52,88 / 51,19 |
| **P5** | 0 (OpenCL) | 509,5 / 447,1 / 428,5 | **59,37 / 56,33 / 54,73** |
| P4 | 2 (Level Zero) | 519,6 / 454,0 / 435,2 | 52,28 / 50,09 / 48,50 |
| **P5** | 2 (Level Zero) | 519,9 / 454,2 / 435,7 | **56,23 / 53,80 / 52,05** |

Decode +7–8% su entrambi. Prefill invariato (gli esperti di un prompt passano dal GEMM a tile).

## Cosa è cambiato

- `crates/rustico-sycl/cpp/rsycl.cpp`:
  - `vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m`, porting da `crates/rustico-cuda/kernels/mmvq.cu`
    (`vecdotq.cuh` di ggml-cuda). Le intrinseche SIMD a byte del CUDA sono scritte in aritmetica a 32 bit;
    le griglie vengono dal buffer delle tabelle già esistente.
  - Il template `mmvq` ha una forma `IDS`: lo slot s moltiplica l'esperto ids[s] per la riga s / xdiv di
    x, uno slot per riga del work-group.
  - `rsycl_mmvq_ids` è il punto d'ingresso chiamato da `rsycl_matvec_ids` (`blocks.cpp`). Restituisce −1
    per gli altri tipi, che restano sul matvec float.
  - La regola della forma conta 8 slot, mai il numero reale, quindi uno slot ha gli stessi bit in
    qualunque batch.
  - Il minimo è 8 lane per riga. Per le forme dense di P4 non cambia nulla.
- Il percorso float resta con `RUSTICO_SYCL_NO_MMVQ=1` o `SyclDevice::set_integer_matvec(false)`.

## Verifiche

- Nuovo `tests/matvec.rs::matvec_ids_matches_the_reference_for_every_type`: tutti i tipi, 3 esperti, forme
  gate/up e down, contro il prodotto f64 dequantizzato (attivazioni q8_1 per i tipi a prodotto intero).
  - IQ3_S e IQ1_M ≤ 1e-7.
  - IQ2_* e IQ3_XXS 3e-6 … 4e-5, per il troncamento delle somme parziali intere di ggml
    (`sumi * ls / 8`; CUDA, righe più lunghe: 7e-6). La soglia è 1e-4: un errore di decodifica sarebbe
    ~1e-1.
  - Lo slot 0 da solo dà gli stessi bit che nel batch.
- matvec 5/5, qsa 2/2. Golden SYCL 5/5. La prova su wikitext (8 blocchi, batch da 8 token, modello intero)
  confronta intero e float, esperti compresi: perplexity 7,2638 → **7,2639 (+0,00%)**, stesso top-1 nel
  93,7%, KL medio 2,3e-2.
- Clippy `-D warnings` pulito.
- Identità dello speculative (`scripts/spec_check.py`, 3 prompt × 160 token): testi identici senza
  speculazione, con `--spec ngram --spec-force` e con `--spec ngram,mtp --spec-force`.
