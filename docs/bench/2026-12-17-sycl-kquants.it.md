# 2026-12-17 — Matvec Q4_K / Q5_K / IQ4_XS SYCL a prodotti interi: decode 59,4 → 65,3 tok/s

*Italiano · [English](2026-12-17-sycl-kquants.md)*

Stessa macchina e stesso modello di `2026-12-17-sycl-iq-experts.it.md` (Arc Pro B60, Qwen4-35B-A3B
GSQ-RCO-IQ3_XXS, modello intero sul dispositivo). Branch `feature/sycl-iq-experts`. Voce P6 di
`docs/piano-prestazioni-b60.md`.

## Tempo del dispositivo per chiamata

Profilo del decode (`RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1 rustico bench --sycl 0 --pp 64 --tg 64`),
µs per chiamata, quantizzazione delle attivazioni compresa.

| matrice | chiamate/token | float (prima) | prodotto intero | GB/s dopo |
|---|--:|--:|--:|--:|
| Q5_K 12288×2048 | 14 | 86,9 | **58,3** | 297 |
| IQ4_XS 12288×2048 | 10 | 111,7 | **79,3** | 169 |
| Q5_K 2048×4096 | 20 | 32,7 | **22,0** | 262 |
| Q4_K 12288×2048 | 6 | 79,4 | **46,7** | 303 |
| IQ4_XS 8192×2048 | 6 | 76,9 | **56,8** | 157 |
| Q4_K 2048×4096 | 7 | 30,3 | **18,9** | 250 |
| IQ4_XS 2048×4096 | 4 | 45,2 | **33,7** | 132 |
| Q5_K 8192×2048 | 3 | 59,3 | **40,7** | 283 |
| Q4_K 8192×2048 | 1 | 54,3 | **33,2** | 284 |

Su 64 token: 291 → 198 ms, **−1,46 ms per token** (il piano stimava −1,2). La soglia del piano (≥ 300 GB/s
per forma) è raggiunta da Q4_K 12288×2048 e quasi da Q5_K (283–297). IQ4_XS resta a 132–169 GB/s.

Provato, su IQ4_XS 12288×2048:
- **Tabella nibble → valore.** La lettura `rd::kv` 92 µs, una scelta fra due costanti a 64 bit 105, una
  tabella costante di 256 coppie di nibble 100. Tenuta `rd::kv`.
- **Lane per riga.** 8 lane 92,5, 16 83,6, 32 **79,5**; 8192×2048 64,7 → 56,9. Q4_K con 32 lane:
  52,3 → 46,8 e 36,5 → 33,4. Q5_K: entro ±2 µs.
- Da qui un minimo di lane per riga secondo il tipo: 32 per IQ4_XS e Q4_K, 8 per gli altri.

## Una correzione: la quantizzazione q8_1 sul dispositivo

Verificando i nuovi tipi, un caso IQ3_XXS denso (9×768, 5 token) era a 2,4e-4 dal riferimento contro
≤ 7e-6 ovunque altrove.
- **Causa.** Con una matrice Q8_0 identità, la q8_1 delle attivazioni calcolata dalla GPU differiva da
  quella di ggml in un valore su 3840 (un passo q8). La divisione `x / d` sul dispositivo non è
  arrotondata correttamente (OpenCL ammette 2,5 ulp), quindi `round()` prendeva l'altro lato di un .5.
- **Cosa non l'ha cambiato:** `-fp-model=precise` e `#pragma float_control(precise, on)`;
  `-fsycl-fp32-prec-div` non è un'opzione di icpx.
- **Correzione.** Un passo di correzione col residuo esatto (`fma`), che dà il quoziente IEEE.
- Presente da P3 (Q6_K), innocuo per il modello (un .5 arrotondato dall'altra parte). Con la correzione la
  quantizzazione della GPU coincide col riferimento su tutti i valori provati.

## Modello

`rustico bench --pp 512 --tg 128 --depth 0,4096,16384 --ctx 20000`, dopo un run di riscaldamento.

| build | dispositivo | pp512 tok/s (0 / 4k / 16k) | tg128 tok/s (0 / 4k / 16k) |
|---|---|--:|--:|
| P5 (`1d62198`) | 0 (OpenCL) | 509,5 / 447,1 / 428,5 | 59,37 / 56,33 / 54,73 |
| **P6** | 0 (OpenCL) | 509,9 / 447,3 / 429,4 | **65,27 / 62,29 / 60,25** |
| P5 | 2 (Level Zero) | 519,9 / 454,2 / 435,7 | 56,23 / 53,80 / 52,05 |
| **P6** | 2 (Level Zero) | 519,7 / 453,6 / 434,9 | **62,22 / 59,47 / 57,18** |

Decode +10% su entrambi. Prefill invariato.

## Verifiche

- **Test unitari.**
  - `tests/matvec.rs`: tutti i tipi quantizzati tranne IQ1_S passano dal prodotto intero (un solo elenco,
    `MMVQ_TYPES` in `rsycl.cpp` e `integer_dot` nel test), sia nel percorso denso sia in quello degli
    esperti.
  - Q4_K, Q5_K e IQ4_XS sono ≤ 2,2e-7 dal riferimento q8_1.
  - Bit per bit fra un token e più token, e fra uno slot da solo e un batch.
  - matvec 5/5, qsa 2/2.
- **Golden SYCL 5/5.**
  - Sul modello troncato il percorso q8_1 è a 2,8e-1, il valore che il golden CUDA misura con la stessa
    numerica; stesso top-1 in 44–45 righe su 48.
  - Wikitext (8 blocchi, batch da 8 token): perplexity float 7,2638, intero 7,2957 (**+0,44%**, soglia
    1%); stesso top-1 nel 93,4%, KL medio 2,5e-2.
- **Clippy** `-D warnings`: pulito.
- **Identità dello speculative** (`scripts/spec_check.py`, 3 prompt × 160 token): testi identici senza
  speculazione, con `--spec ngram --spec-force` e con `--spec ngram,mtp --spec-force`.
