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
