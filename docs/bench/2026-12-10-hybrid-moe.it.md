# 2026-12-10 — Primo run del modello intero con il MoE ibrido

*Italiano · [English](2026-12-10-hybrid-moe.md)*

Comando (stessa macchina, CPU calda ~85–95 °C, profilo Balanced):

```bash
rustico run --model …/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    -p "Write a short story about a robot learning to paint." --chat -n 200 --temp 0 \
    --cpu-threads 8 --ctx 4096 --expert-stats stats.bin
```

Piano: budget 5.8 GiB, KV f32 a 4096 token → **65 slot per layer** (2944 MiB, 25.5% dei byte
degli esperti); pool VRAM pieno a 5.14 GB dopo il warm-up.

| run | warm-up | hit rate (byte) | upload | prompt | decode |
|---|---|---:|---:|---:|---:|
| 1 ("The capital of France is", 48 token) | nessuno | 56.6% | 1546 (1734 MiB) | 11.9 tok/s | 15.2 tok/s |
| 2 (storia, 200 token) | 2260 esperti dalle statistiche del run 1 | 78.7% | 1911 | 19.1 tok/s | 17.3 tok/s |
| 3 (stesso prompt) | 2600 esperti | **87.5%** | 535 | 40.4 tok/s | **18.8 tok/s** |

Output corretto e coerente (greedy).

## Dove va il tempo (run 3, contatori di `CudaBackend::moe_profile`, ~53 ms per token)

| parte | s totali | ms/token |
|---|---:|---:|
| attesa dei logit del router (tutto il lavoro GPU accodato prima: attention, DeltaNet, esperti in cache, …) | 3.90 | ~19 |
| esperti mancati su CPU (8 thread) | 1.62 | ~8 |
| resto di `moe_ffn` sull'host (upload pageable di id/pesi, download di x, allocazioni, upload in cache) | 1.98 | ~10 |
| fuori da `moe_ffn` (lancio dei kernel degli altri blocchi, lm_head, campionamento) | — | ~16 |

## Conclusioni

- Il percorso ibrido funziona sul modello intero in ≤ 6 GB; la cache con statistiche persistite
  arriva all'87.5% di hit rate in byte (simulazione di `expert-access.it.md`: 78–84%).
- Il collo di bottiglia ora è il **decode GPU non ottimizzato** (matvec f32 senza mmvq, uno scratch
  dal pool e un `Vec` per op, sync del router) e l'overhead sull'host: sono le voci M4 "Matvec GPU
  a banda piena" e "CUDA graphs / sync < 30 µs". La CPU (8 ms) pesa meno della metà.
