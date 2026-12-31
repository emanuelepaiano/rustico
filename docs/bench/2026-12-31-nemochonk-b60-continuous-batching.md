# Benchmark — NemoChonk Continuous Batching (`forward_batch`) su Intel Arc Pro B60

- **Data**: 2026-12-31
- **Hardware**: 1× Intel Arc Pro B60 (24 GiB VRAM, SYCL OpenCL `--sycl 0`), Intel Core i7-11800H (16 thread), ~38 GiB DDR4 RAM
- **Modello**: `NemoChonk-Nano-95B-A7B-balanced.gguf` (44.6 GiB expert MXFP4, ~19.1 GiB in VRAM + ~25.5 GiB in RAM), `--adaptive-topk --chat --temp 0 -n 64`, KV `Q8_0/Q8_0`
- **Commit**: `feature/nemochonk-forward-batch` (poi mergiato in `develop`)

## Risultati misurati

| Configurazione | Prompt | Slot (`--parallel`) | Tempo totale | Overall (prefill+decode) | Decode per slot | Decode aggregato | Queue wait | Expert su GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1× singola sessione | 1 | 1 | — | — | 22.44 tok/s (cold) / ~33–40 warm | — | 0.0 s | 70.5% |
| 2× sequenziale (`--parallel 1`) | 2 | 1 | 5.3 s | **24.29 tok/s** | 33.08 / 25.35 tok/s | 24.29 tok/s | 2.4 s (slot 1) | 69.3% |
| **2× continuous batching (`--parallel 2`)** | 2 | 2 | **4.2 s** | **30.31 tok/s (+24.8%)** | 17.94 tok/s × 2 | **35.88 tok/s** | **0.0 s** | 71.1% |
| **4× continuous batching (`--parallel 4`)** | 4 | 4 | **7.3 s** | **35.09 tok/s (+44.5%)** | 10.32 tok/s × 4 | **41.30 tok/s** | **0.0 s** | 74.9% |

## Note
- Quando `items.len() == 1`, `NemoChonk::forward_batch` delega direttamente a `NemoChonk::forward` con **0% overhead**.
- Con `items.len() > 1`, router, expert MoE (sia residenti in VRAM sia host in RAM), proiezioni stream, shared FFN e `head_read` vengono eseguiti in un unico pass condiviso; solo il mixer (`GDP` / `Attention`) itera per sequenza con copie D2D su buffer workspace già allocati (`w.y` / `w.shared`), senza allocazioni VRAM aggiuntive.
- Correttezza greedy verificata: il prompt `[1]` in `--parallel 2` è identico parola per parola al run sequenziale `--parallel 1`.
