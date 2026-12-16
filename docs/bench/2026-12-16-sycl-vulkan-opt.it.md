# 2026-12-16 — SYCL e Vulkan sulla B60: cosa ha reso l'ottimizzazione

*Italiano · [English](2026-12-16-sycl-vulkan-opt.md)*

Intel Arc Pro B60, oneAPI 2026.2, Vulkan 1.3 (Mesa, dispositivo 2 di `rustico hw`), Qwen4-35B-A3B
IQ3_XXS, modello intero sul dispositivo, page cache calda. `rustico bench --depth 0 --pp 512 --tg 128`,
tre esecuzioni ciascuno (dispersione sotto lo 0.2%). Punto di partenza: `2026-12-16-sycl-model-b60.md`
(primo run corretto su SYCL).

## Risultato

| backend | pp512 tok/s | tg128 tok/s | profondità 4096: pp / tg |
|---|--:|--:|--:|
| SYCL, primo run | 25.8 | 17.2 | – |
| **SYCL, ora** | **468** | **39.7** | 182 / 23.3 |
| Vulkan, prima | 183 | 25.9 | – |
| **Vulkan, ora** | **267** | **29.5** | 183 / 17.9 |

Correttezza invariata: golden SYCL (4 layer contro `CpuBackend`) 6.6e-6 / 8.1e-6, golden Vulkan ok,
24 token greedy e un prompt di 116 token danno gli stessi id su SYCL, Vulkan e riferimento CPU
(`--temp 0`). SYCL è deterministico (due run di 40 token forzati, logit identici bit per bit).

## Cosa è stato fatto, con la misura che lo ha giustificato

`RUSTICO_SYCL_PROFILE=1` (ogni chiamata viene svuotata, ~14 µs di pavimento per chiamata) e
`RUSTICO_VK_PROFILE=1`.

1. **Matvec SYCL: tutte le 32 lane su ogni blocco** (prima una lane per blocco da 256 valori, quindi
   una riga da 2048 colonne usava 8 lane): decode 17.2 → 24.4 tok/s, prefill 25 → 65. K-quant e IQ4_XS con
   lane contigue (scale uniformi, load di x e pesi contigui): decode → 34.4.
2. **GEMM a tile SYCL** (tile 64×64, pesi decodificati una volta in memoria locale) per batch ≥ 16 token,
   e **GEMM per esperto su slot ordinati per esperto** (counting sort, `moe_sort`) per la MoE: pp 92 → 279.
3. **Tile 64×128, memoria locale con padding, x letto come float4, decodifica a gruppi di 8** (i byte
   del blocco IQ si leggono una volta per gruppo invece che per valore): pp → 350.
4. **Salto delle moltiplicazioni dei sub-group i cui token sono oltre la fine della lista
   dell'esperto** (un esperto riceve ~16 dei 512 token, il tile è largo 128; le lane ora differiscono
   per riga, i sub-group per token): pp 350 → 479. Il GEMM MoE è sceso da 6 ms a 3 ms per chiamata.
5. **Vulkan**: lo stesso raggruppamento (`moe_sort` + `gemm_<tipo>_ids`), lo stesso salto dei subgroup
   inattivi e la decodifica IQ a gruppi di 8 nel GEMM: pp 183 → 267.

## Provato e scartato

- **XMX (`joint_matrix`, operandi f16, accumulo f32)** per il GEMM: compila e gira sulla B60 ed è
  accurato a ~3e-4 per prodotto, ma a parità di tile è **più lento** (250 contro 281 tok/s: il ciclo è
  limitato dalla decodifica dei pesi in memoria locale, non dalle moltiplicazioni) e **non passa il
  golden del modello** (top-1 diverso). Non tenuto (D-043).
- `#pragma unroll 4` sul ciclo dei blocchi del matvec: decode 39.9 → 25.6 tok/s.
- Otto lane × quattro valori per blocco Q8_0: decode 39.9 → 34.1 (il ciclo semplice con un valore per lane è migliore).
- Decodifica a gruppi di 8 dentro il *matvec* (nel GEMM aiuta): decode 39.9 → 34.5.

## Dove va il tempo ora (decode SYCL, 25 ms/token)

Al netto del pavimento per chiamata del profilo: matvec Q8_0 6.4 ms (280 chiamate piccole da ~23 µs,
limitate dalla latenza), le Q6_K 2.8 ms, Q5_K 2.0, IQ4_XS 1.7, matvec degli esperti ~4, il resto sono
kernel minuscoli. Un lancio costa 2.5 µs sull'host (misurato), quindi i ~1500 lanci per token sono ~4 ms:
la fusione aiuterebbe ma non è il costo principale. A 4096 token di profondità il decode scende a
23 tok/s (SYCL) e 18 (Vulkan): attenzione e ricorrenza DeltaNet non sono ancora ottimizzate.

## Non misurato / ancora aperto

- llama.cpp SYCL e llama.cpp Vulkan sulla stessa macchina: le loro build richiedono oneMKL (SYCL) e
  SPIRV-Headers + glslang (Vulkan), non installati qui.
- L'immagine Docker Intel (`docker/Dockerfile.intel`) è scritta ma non è stata costruita.
