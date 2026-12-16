# Vision encoder on GPU (M15 item 3) — 2026-12-11

*[Italiano](2026-12-11-vision-encoder-gpu.it.md) · English*

Reference machine: RTX 3060 Laptop 6 GB, UD-Q4_K_M model, `mmproj-BF16.gguf` (27 blocks, hidden 1152).
Tower in f32 on GPU: cuBLAS SGEMM (full f32 math, no TF32) + `vision.cu` kernels; the weights (BF16 in the file) are
loaded per tensor, converted to f32 on the device and released at the end of the block (dedicated pool, 1 GiB cap).

## Correctness (GPU against the reference CPU encoder)

`RUSTICO_MMPROJ=… cargo test --release -p rustico-cli gpu_matches_cpu -- --ignored --nocapture`

| synthetic image | tokens | max abs diff GPU − CPU |
|---|---|---|
| gray 128 | 16 | 1.1e-6 |
| rainbow 320 | 100 | 1.2e-5 |
| cb 480 | 225 | 1.3e-6 |

## Timings

| test | CPU | GPU |
|---|---|---|
| 225 tokens, tower only (includes the first loading of the weights from the file) | ~14 s (192 tokens) | 0.9 s |
| chat request with an image (192 tokens, 230 prompt tokens), real server | 20.0 s total | 8.4 s the first time, 6.9 s the second (of which prefill 3.4–4.0 s and ~86 decode tokens) |

The bottleneck moved from the tower to the LLM's prefill. Limits: up to 10 000 patches (attention with the scores in shared
memory); beyond that, or if VRAM is not enough, it falls back to the CPU for that image (with a warning).
Not measured: large photos (≥1000 tokens), peak VRAM, effect on the decode of a concurrent request.
