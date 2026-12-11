# Qwen4-35B-A3B (IQ3_XXS) sul backend Vulkan — 2026-12-11

Modello completo (15.5 GB di pesi in VRAM, tabella Engram e embedding sull'host), `rustico run --vulkan <i>`, greedy. Dispositivi: [0] Intel UHD (iGPU Tiger Lake), [2] Arc Pro B60 24 GB.
Tutti i blocchi (HC, DeltaNet, attenzione sparsa con KV su GPU, MoE, Engram) girano su shader; l'embedding e l'hashing/gather dell'Engram sono sull'host.

| dispositivo | prefill (601 token) | decode | note |
|---|---|---|---|
| B60 (`--vulkan 2`) | 98 tok/s (batch da 32) | **17–26 tok/s** | submission raggruppate (≈ 30 per token), ~1500 comandi per token |
| iGPU UHD (`--vulkan 0`) | — | 2.4 tok/s | memoria condivisa; non ottimizzata |

## Correttezza

`cargo test --release -p rustico-vulkan --features golden --test golden_vk -- --ignored` (con `RUSTICO_MODELS` e `RUSTICO_VK_DEVICE=<i>`): modello troncato a 4 layer (Engram, 3 DeltaNet, 1 attenzione), 52 righe di logit contro `CpuBackend`:
errore massimo / max |logit| ≤ 1.9e-6, stesso top-1 su ogni riga; secondo test con `top_k` ridotto a 2 blocchi per esercitare la selezione sparsa. Verificato su B60 e su iGPU.

## Dove va il tempo (B60, `RUSTICO_VK_PROFILE=batch`, timestamp GPU per dispatch)

- Decode: dominato dal numero di dispatch (~1500 per token, 10–30 µs ciascuno anche se banali), non dalla banda: i matvec MoE per esperto-indice costano ~33 µs, la lm_head Q6_K (248k righe) 1.5 ms.
- Prefill: il matvec per token rilegge i pesi a ogni token (nessun riuso): serve un matmul a tile (matrici cooperative/XMX) — non ancora fatto.

Strumenti: `RUSTICO_VK_STATS=1` (sottomissioni/comandi/attesa), `RUSTICO_VK_PROFILE=1|batch` (tempo per shader).
Nota di metodo: i primi numeri di questa sessione (0.8–2.6 tok/s) erano misurati sull'iGPU per un errore di indice del dispositivo, non sulla B60.
