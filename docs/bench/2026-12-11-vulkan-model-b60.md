# Qwen4-35B-A3B (IQ3_XXS) on the Vulkan backend — 2026-12-11

*[Italiano](2026-12-11-vulkan-model-b60.it.md) · English*

Full model (15.5 GB of weights in VRAM, Engram table and embedding on the host), `rustico run --vulkan <i>`, greedy. Devices: [0] Intel UHD (Tiger Lake iGPU), [2] Arc Pro B60 24 GB.
All blocks (HC, DeltaNet, sparse attention with KV on GPU, MoE, Engram) run on shaders; the embedding and the Engram hashing/gather are on the host.

| device | prefill (601 tokens) | decode | notes |
|---|---|---|---|
| B60 (`--vulkan 2`) | 98 tok/s (batch of 32) | **17–26 tok/s** | grouped submissions (≈ 30 per token), ~1500 commands per token |
| UHD iGPU (`--vulkan 0`) | — | 2.4 tok/s | shared memory; not optimized |

## Prefill with tiled GEMM and `rustico bench --vulkan` (same day, after the first figure)

Dense matmuls with ≥ 16 tokens (and ≥ 64 workgroups) use `gemm_<type>`: 64×64 tile, K=32, f32, with the block's dequantization fused into the tile load (same `val` function as the `dequant_*` shaders, verified exact). The per-expert MoE matvecs stay per token.

`rustico bench --model … --vulkan <i> --pp 512 --tg 64 --ctx 2048`, random tokens, depth 0:

| device | batch | pp512 tok/s | tg64 tok/s |
|---|--:|--:|--:|
| B60 | 128 | 123.6 | 22.4 |
| B60 | 512 | **188.0** | **29.2** |
| UHD iGPU | 128 | 3.4 (pp128) | 2.46 |

`run --vulkan` with a 601-token prompt: 98 → 116 tok/s (batch 32) → 166 tok/s (batch 128, now `run`'s default on Vulkan).
CPU reference (`run --cpu`, scalar reference backend, not the optimized path): 0.65 tok/s prompt / 0.60 tok/s decode against 3.05 / 2.49 for the iGPU on the same prompt (61 tokens).

Not measured: llama.cpp SYCL on the B60 (no oneAPI installed) and llama.cpp Vulkan (`glslc` missing).

## Per-expert MoE experiment in prefill (discarded)

Tried, at batch 512: (a) sorting slots by expert before the `_ids` matvecs (counting sort on GPU + row gather/scatter): 181.7 tok/s against 188.0; (b) GEMM grouped by expert with dequantization once per tile (`gemmx_*`, correct: golden ≤ 2.6e-6): 177 tok/s; (c) (b) with 8 consecutive values per thread: 149 tok/s. The bottleneck is not re-reading the weights but the per-element cost of IQ dequantization (≈ 25 G values/s); it would take kernels that decode an 8-value grid at a time, or cooperative matrices. Code removed.

## Correctness

`cargo test --release -p rustico-vulkan --features golden --test golden_vk -- --ignored` (with `RUSTICO_MODELS` and `RUSTICO_VK_DEVICE=<i>`): model truncated to 4 layers (Engram, 3 DeltaNet, 1 attention), 52 logit rows against `CpuBackend`:
maximum error / max |logit| ≤ 1.9e-6, same top-1 on every row; a second test with `top_k` reduced to 2 blocks to exercise sparse selection. Verified on the B60 and on the iGPU.

## Where the time goes (B60, `RUSTICO_VK_PROFILE=batch`, GPU timestamps per dispatch)

- Decode: dominated by the number of dispatches (~1500 per token, 10–30 µs each even if trivial), not by bandwidth: the per-expert-index MoE matvecs cost ~33 µs, the Q6_K lm_head (248k rows) 1.5 ms.
- Prefill: the per-token matvec re-reads the weights at every token (no reuse): a tiled matmul (cooperative matrices/XMX) is needed — not done yet.

Tools: `RUSTICO_VK_STATS=1` (submissions/commands/wait), `RUSTICO_VK_PROFILE=1|batch` (time per shader).
Method note: the first figures of this session (0.8–2.6 tok/s) were measured on the iGPU because of a device index error, not on the B60.
