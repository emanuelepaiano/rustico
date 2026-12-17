# Vulkan su Intel Arc Pro B60 — matvec Q8_0 (M12, primo kernel) — 2026-12-11

*Italiano · [English](2026-12-11-vulkan-b60-matvec-q8_0.md)*

Macchina: Arc Pro B60 (BMG G21, 24 GB, driver kernel `xe`), Mesa 26.1.6 (ANV), Vulkan 1.3; la stessa macchina ha RTX 3060 Laptop e iGPU UHD.
Shader `crates/rustico-vulkan/shaders/matvec_q8_0.comp`: una workgroup = un subgroup da 32 lane per riga; 16 lane leggono i 16 `u16` di un
blocco GGUF Q8_0 (34 byte, layout originale, nessun repacking), le due metà prendono blocchi consecutivi; riduzione con `subgroupAdd`.
Tempi dalle query timestamp della GPU, 50 dispatch consecutivi con barriera, dopo un riscaldamento.

## Correttezza

`cargo test --release -p rustico-vulkan -- --ignored --nocapture` (riferimento: `rustico_quant::dequantize` + somma in f64):
errore relativo massimo 6e-8 … 2.2e-7 su 1×32, 7×64, 64×4096, 2048×2048, 513×800.

## Banda dei pesi (subgroup fissato a 32)

| matrice | pesi | tempo | banda |
|---|---|---|---|
| 4096×4096 | 17.8 MB | 53 µs | 335 GB/s |
| 8192×8192 | 71.3 MB | 214 µs | 334 GB/s |
| 32768×8192 | 285.2 MB | 769 µs | 371 GB/s |

Prima versione, senza ottimizzazioni: ~80% dei ~456 GB/s dichiarati per la scheda (valore di scheda, non misurato qui con una copia pura).
Subgroup 16 non è valido per questo shader (assume 32 lane). Non misurato: altri tipi, prefill (matmul), cooperative matrix, consumo, throttling.
