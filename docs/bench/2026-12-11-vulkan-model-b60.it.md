# Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11

*Italiano · [English](2026-12-11-vulkan-model-b60.md)*

Modello completo (15.5 GB di pesi in VRAM, tabella Engram e embedding sull'host), `rustico run --vulkan <i>`, greedy. Dispositivi: [0] Intel UHD (iGPU Tiger Lake), [2] Arc Pro B60 24 GB.
Tutti i blocchi (HC, DeltaNet, attenzione sparsa con KV su GPU, MoE, Engram) girano su shader; l'embedding e l'hashing/gather dell'Engram sono sull'host.

| dispositivo | prefill (601 token) | decode | note |
|---|---|---|---|
| B60 (`--vulkan 2`) | 98 tok/s (batch da 32) | **17–26 tok/s** | submission raggruppate (≈ 30 per token), ~1500 comandi per token |
| iGPU UHD (`--vulkan 0`) | — | 2.4 tok/s | memoria condivisa; non ottimizzata |

## Prefill con GEMM a tile e `rustico bench --vulkan` (stessa giornata, dopo il primo numero)

I matmul densi con ≥ 16 token (e ≥ 64 workgroup) usano `gemm_<tipo>`: tile 64×64, K=32, f32, con la dequantizzazione del blocco fusa nel caricamento del tile (stessa funzione `val` dei shader `dequant_*`, verificata esatta). I matvec MoE per esperto restano per token.

`rustico bench --model … --vulkan <i> --pp 512 --tg 64 --ctx 2048`, token casuali, profondità 0:

| dispositivo | batch | pp512 tok/s | tg64 tok/s |
|---|--:|--:|--:|
| B60 | 128 | 123.6 | 22.4 |
| B60 | 512 | **188.0** | **29.2** |
| iGPU UHD | 128 | 3.4 (pp128) | 2.46 |

`run --vulkan` con prompt di 601 token: 98 → 116 tok/s (batch 32) → 166 tok/s (batch 128, ora il default di `run` su Vulkan).
Riferimento CPU (`run --cpu`, backend di riferimento scalare, non il percorso ottimizzato): 0.65 tok/s prompt / 0.60 tok/s decode contro 3.05 / 2.49 della iGPU sullo stesso prompt (61 token).

Non misurato: llama.cpp SYCL sulla B60 (nessun oneAPI installato) e llama.cpp Vulkan (manca `glslc`).

## Esperimento MoE per esperto nel prefill (scartato)

Provati, a batch 512: (a) ordinamento degli slot per esperto prima dei matvec `_ids` (counting sort su GPU + gather/scatter delle righe): 181.7 tok/s contro 188.0; (b) GEMM raggruppato per esperto con dequantizzazione una volta per tile (`gemmx_*`, corretto: golden ≤ 2.6e-6): 177 tok/s; (c) (b) con 8 valori consecutivi per thread: 149 tok/s. Il collo non è la rilettura dei pesi ma il costo della dequantizzazione IQ per elemento (≈ 25 G valori/s); servirebbero kernel che decodificano una griglia da 8 valori per volta o le matrici cooperative. Codice rimosso.

## Correttezza

`cargo test --release -p rustico-vulkan --features golden --test golden_vk -- --ignored` (con `RUSTICO_MODELS` e `RUSTICO_VK_DEVICE=<i>`): modello troncato a 4 layer (Engram, 3 DeltaNet, 1 attenzione), 52 righe di logit contro `CpuBackend`:
errore massimo / max |logit| ≤ 1.9e-6, stesso top-1 su ogni riga; secondo test con `top_k` ridotto a 2 blocchi per esercitare la selezione sparsa. Verificato su B60 e su iGPU.

## Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch)

- Decode: dominato dal numero di dispatch (~1500 per token, 10–30 µs ciascuno anche se banali), non dalla banda: i matvec MoE per esperto-indice costano ~33 µs, la lm_head Q6_K (248k righe) 1.5 ms.
- Prefill: il matvec per token rilegge i pesi a ogni token (nessun riuso): serve un matmul a tile (matrici cooperative/XMX) — non ancora fatto.

Strumenti: `RUSTICO_VK_STATS=1` (sottomissioni/comandi/attesa), `RUSTICO_VK_PROFILE=1|batch` (tempo per shader).
Nota di metodo: i primi numeri di questa sessione (0.8–2.6 tok/s) erano misurati sull'iGPU per un errore di indice del dispositivo, non sulla B60.
