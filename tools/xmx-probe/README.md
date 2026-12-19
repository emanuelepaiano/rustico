# XMX probe (X2, 2026-12-19)

Standalone SYCL programs, not part of the build.
- `matrix_combinations.cpp`: prints the `joint_matrix` combinations of the GPU (the B60 offers int8: M ≤ 8, N 16, K 32 → int32).
- `q5xmx.cpp`: a Q5_K matvec (12288×2048, 1–8 tokens, q8_1 activations) on `joint_matrix`, checked against a double reference.
  Result: correct (relative error ~1e-6) but 312–344 µs at 1 token and 172–186 µs at 8, against 61 and 163 µs for the
  integer-dot kernel of the engine. See `docs/bench/2026-12-19-xmx-probe.md`.

    icpx -fsycl -O2 -std=c++20 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 q5xmx.cpp -o q5xmx
    ONEAPI_DEVICE_SELECTOR=opencl:gpu ./q5xmx
