# Vulkan on Intel Arc Pro B60 — Q8_0 matvec (M12, first kernel) — 2026-12-11

*[Italiano](2026-12-11-vulkan-b60-matvec-q8_0.it.md) · English*

Machine: Arc Pro B60 (BMG G21, 24 GB, kernel driver `xe`), Mesa 26.1.6 (ANV), Vulkan 1.3; the same machine has an RTX 3060 Laptop and a UHD iGPU.
Shader `crates/rustico-vulkan/shaders/matvec_q8_0.comp`: one workgroup = one 32-lane subgroup per row; 16 lanes read the 16 `u16` of a
GGUF Q8_0 block (34 bytes, original layout, no repacking), the two halves take consecutive blocks; reduction with `subgroupAdd`.
Timings from the GPU's timestamp queries, 50 consecutive dispatches with a barrier, after a warm-up.

## Correctness

`cargo test --release -p rustico-vulkan -- --ignored --nocapture` (reference: `rustico_quant::dequantize` + sum in f64):
maximum relative error 6e-8 … 2.2e-7 on 1×32, 7×64, 64×4096, 2048×2048, 513×800.

## Weight bandwidth (subgroup fixed at 32)

| matrix | weights | time | bandwidth |
|---|---|---|---|
| 4096×4096 | 17.8 MB | 53 µs | 335 GB/s |
| 8192×8192 | 71.3 MB | 214 µs | 334 GB/s |
| 32768×8192 | 285.2 MB | 769 µs | 371 GB/s |

First version, without optimizations: ~80% of the ~456 GB/s declared for the card (card figure, not measured here with a pure copy).
Subgroup 16 is not valid for this shader (it assumes 32 lanes). Not measured: other types, prefill (matmul), cooperative matrix, power draw, throttling.
