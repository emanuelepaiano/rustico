# 2026-12-16 — SYCL and Vulkan on the B60: what the optimization bought

*[Italiano](2026-12-16-sycl-vulkan-opt.it.md) · English*

Intel Arc Pro B60, oneAPI 2026.2, Vulkan 1.3 (Mesa, device 2 of `rustico hw`), Qwen4-35B-A3B IQ3_XXS,
whole model on the device, warm page cache. `rustico bench --depth 0 --pp 512 --tg 128`, three runs each
(spread under 0.2%). Starting point: `2026-12-16-sycl-model-b60.md` (first correct SYCL run).

## Result

| backend | pp512 tok/s | tg128 tok/s | depth 4096: pp / tg |
|---|--:|--:|--:|
| SYCL, first run | 25.8 | 17.2 | – |
| **SYCL, now** | **468** | **39.7** | 182 / 23.3 |
| Vulkan, before | 183 | 25.9 | – |
| **Vulkan, now** | **267** | **29.5** | 183 / 17.9 |

Correctness unchanged: SYCL golden (4 layers vs `CpuBackend`) 6.6e-6 / 8.1e-6, Vulkan golden passes,
24 greedy tokens and a 116-token prompt give the same ids on SYCL, Vulkan and the CPU reference
(`--temp 0`). SYCL is deterministic (two runs of 40 forced tokens, bit-identical logits).

## What was done, with the measurement that justified it

`RUSTICO_SYCL_PROFILE=1` (every kernel call drained, ~14 µs floor per call) and `RUSTICO_VK_PROFILE=1`.

1. **SYCL matvec: all 32 lanes on every block** (was one lane per 256-value block, so a 2048-column
   row used 8 lanes): decode 17.2 → 24.4 tok/s, prefill 25 → 65. K-quants and IQ4_XS with
   lane-contiguous layout (scales uniform, x and weight loads contiguous): decode → 34.4.
2. **SYCL tiled GEMM** (64×64 tile, weights decoded once into local memory) for batches ≥ 16 tokens,
   and **per-expert GEMM on slots counting-sorted by expert** for the MoE (`moe_sort`): pp 92 → 279.
3. **Tile 64×128, local memory padded, x loaded as float4, 8-value group decode** (the IQ block
   bytes are read once per group instead of once per value): pp → 350.
4. **Skip the multiply-adds of sub-groups whose tokens are past the end of the expert's list** (an
   expert gets ~16 of the 512 tokens, the tile is 128 wide; lanes now differ in the row, sub-groups in
   the tokens): pp 350 → 479. The MoE GEMM went from 6 ms to 3 ms per call.
5. **Vulkan**: the same grouping (`moe_sort` + `gemm_<type>_ids`), the same idle-subgroup skip and
   8-value IQ group decode in the GEMM: pp 183 → 267.

## Tried and dropped

- **XMX (`joint_matrix`, f16 operands, f32 accumulation)** for the GEMM: it compiles and runs on the
  B60 and is accurate to ~3e-4 per product, but at the same tile it is **slower** (250 vs 281 tok/s:
  the loop is bound by decoding the weights into local memory, not by the multiplications) and
  **fails the model golden** (top-1 differs). Not kept (D-043).
- `#pragma unroll 4` on the block loop of the matvec: decode 39.9 → 25.6 tok/s.
- Eight lanes × four values per Q8_0 block: decode 39.9 → 34.1 (the simple one-value-per-lane loop is better).
- 8-value group decode inside the *matvec* (it helps the GEMM): decode 39.9 → 34.5.

## Where the time is now (SYCL decode, 25 ms/token)

Net of the profile's per-call floor: Q8_0 matvecs 6.4 ms (280 small calls of ~23 µs, latency-bound),
the Q6_K ones 2.8 ms, Q5_K 2.0, IQ4_XS 1.7, expert matvecs ~4, the rest are tiny kernels. A kernel
launch costs 2.5 µs on the host (measured), so the ~1500 launches per token are ~4 ms: fusion would
help but is not the main cost. At 4096 tokens of depth the decode drops to 23 tok/s (SYCL) and
18 (Vulkan): attention and the DeltaNet recurrence are not optimized yet.

## Not measured / still open

- llama.cpp SYCL and llama.cpp Vulkan on the same machine: their builds need oneMKL (SYCL) and
  SPIRV-Headers + glslang (Vulkan), not installed here.
- The Intel Docker image (`docker/Dockerfile.intel`) is written but was not built.
