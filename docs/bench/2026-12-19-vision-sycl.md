# Vision tower on the Arc Pro B60 (SYCL, plan V1), 2026-12-19

*[Italiano](2026-12-19-vision-sycl.it.md) · English*

Qwen4 `mmproj-BF16.gguf` (27 blocks, 1152 wide, 903 MB), OpenCL device `--sycl 2`, f32 kernels (`cpp/vision.cpp`),
test `sycl_matches_cpu` (`rustico-cli`, `RUSTICO_MMPROJ=… RUSTICO_SYCL_DEVICE=2`). Warm run (second call of each image).

| image | tokens | patches | SYCL | max |sycl − cpu| |
|---|--:|--:|--:|--:|
| gray 128 | 16 | 64 | 49 ms | 2.6e-6 |
| rainbow 320 | 100 | 400 | 250 ms | 2.2e-5 |
| cb 480 | 225 | 900 | 948 ms | 2.1e-6 |

CPU reference: ~1.2 s per 100 patches (about 12 s for a photo). Steps that mattered (225 tokens): naive 16×16 tile GEMM 1.79 s →
64×64 tile with 4×4 per thread 1.33 s → weights kept resident on the device as stored (BF16, 0.9 GB; uploading them for
every image cost ~0.4 s and, because freeing a buffer drains the queue, serialized with the compute) 0.95 s.
Not yet at the plan's target (< 0.3 s for 225 tokens): what is left is compute, the attention kernel (one work-group per
query and head, scalar) and the f32 GEMM (≈0.9 TFLOP/s); next: tiled attention, f16 GEMM with the matrix engine.
