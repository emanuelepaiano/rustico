# Vision tower on the Arc Pro B60 (SYCL, plan V1), 2026-12-19

*[Italiano](2026-12-19-vision-sycl.it.md) · English*

Qwen4 `mmproj-BF16.gguf` (27 blocks, 1152 wide, 903 MB), OpenCL device `--sycl 2`, f32 kernels (`cpp/vision.cpp`),
test `sycl_matches_cpu` (`rustico-cli`, `RUSTICO_MMPROJ=… RUSTICO_SYCL_DEVICE=2`). Warm run (second call of each image).

| image | tokens | patches | SYCL | max |sycl − cpu| |
|---|--:|--:|--:|--:|
| gray 128 | 16 | 64 | 52 ms | 2.6e-6 |
| rainbow 320 | 100 | 400 | 197 ms | 2.2e-5 |
| cb 480 | 225 | 900 | 481 ms | 2.1e-6 |

CPU reference: ~1.2 s per 100 patches (about 12 s for a photo). Steps that mattered (225 tokens): naive 16×16 tile GEMM 1.79 s →
64×64 tile with 4×4 per thread 1.33 s → weights kept resident on the device as stored (BF16, 0.9 GB; uploading them for
every image cost ~0.4 s and, because freeing a buffer drains the queue, serialized with the compute) 0.95 s →
flash-form attention (online softmax, 32 queries per tile: 625 → 168 ms) 0.50 s → k step of 32 in the GEMM 0.48 s.
Now: linear 291 ms (≈2.5 TFLOP/s in f32), attention 168 ms (`RUSTICO_VIT_TIMING=1`).
Plan target (< 0.3 s for 225 tokens) not reached: what is left is the f32 GEMM; next is an f16 GEMM on the matrix engine
(joint_matrix), to be checked for accuracy (today 2e-5 against the CPU). Already faster than the CUDA version (0.9 s for 225 tokens).

## f16 on the matrix engine (`RUSTICO_VIT_XMX=1`): not faster, off by default
`joint_matrix` fp16 → fp32 (16×16×16, the B60 offers it) for the GEMMs of the blocks and the projector, activations and weights
converted to f16 on the device. It works, but: accuracy is relative 4e-4 to 7e-3 of the largest value against the CPU (f32: 2e-5),
and the time did not improve (225 tokens: linear 280–314 ms against 291 ms in f32, with one 16×16 tile per sub-group and
with 32×32 per sub-group). The cost is not the MMA but feeding it: the weight tile is packed from global memory with one 32-bit
load per lane at a stride of `k`, plus an f32→f16 copy of the activations and a BF16→f16 copy of every weight at each use.
To make it pay: keep the weights resident in f16 in the packed (VNNI) layout, convert the activations once per block, and
stage the A and B tiles in local memory with coalesced loads. Reopen with that design.
