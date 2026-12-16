# ADR-004 — Second backend: Vulkan first, ROCm later

*[Italiano](ADR-004-second-backend.it.md) · English*

- Status: **accepted** (2026-12-11, confirmed by the user)
- References: APP.md O3 and §4.2, MILESTONES M11, ADR-002

## Context

M11 asks for an audit of the `Backend` trait, two spikes (ROCm/HIP and Vulkan) and a decision on the second
backend. Tools available on this machine: nvcc 13.2 and an NVIDIA GPU; **no** `hipcc`,
`hipify`, ROCm or AMD GPU; Vulkan yes (loader + Mesa driver) but no `glslc`. So: Vulkan was
run, ROCm is only code analysis.

## Audit of the `Backend` trait

- The public signatures **contain no CUDA types**: buffers, prepared weights and states are associated
  types. `rustico-backend` and `rustico-model` do not depend on `rustico-cuda`; only
  `rustico-cli` (behind the `cuda` feature) and `rustico-moe/plan.rs` (in comments and in the memory
  estimation formulas) mention the CUDA backend.
- The trait is **coarse-grained** (per-block ops: `delta_net`, `sparse_attention`, `moe_ffn`, `engram`,
  …, ≈ 40 methods): a new backend must implement all of them, not just matvec. The real work is there,
  not in translating the base kernels.
- Hidden assumptions in the `.cu` kernels, not in the trait: `RUSTICO_WARP = 32` and `__shfl_*_sync(0xffffffff…)`
  (24 places: on AMD CDNA the wave is 64); `mma.sync.m16n8k16` in inline PTX in `mmq.cu` (s8) and
  `blocks.cu` (f16) — to be rewritten with MFMA/rocWMMA, or with `VK_KHR_cooperative_matrix`/dot-product;
  `cvt.f32.f16` in asm (in HIP `__half` is enough); cuBLAS for the dense matmuls.
- The **memory planner** (`rustico-moe/plan.rs`) models the CUDA allocator (pool, arena, context
  reserve): for another backend it must be parametrized, not rewritten.
- Streams, events and pinned memory are not in the trait (ADR-002): the CUDA backend manages them itself. That is
  fine as long as the second backend can do the same; the expert copy/compute overlap remains
  backend-specific.

## Spikes

- **CPU-only**: `cargo build/test --workspace --no-default-features` green (no nvcc); added
  `.github/workflows/ci.yml` which runs it (not yet tried on GitHub).
- **Vulkan** (`tools/vulkan-spike`, wgpu + WGSL shader): matvec `y = W x` with W in the GGUF Q8_0 layout
  (34-byte blocks, no repacking), 4096×2048, reduction in shared memory (no subgroups).
  Run on Intel UHD (Vulkan): max relative error 1.7e-5 against the f32 reference. Performance:
  1.7 GB/s of weights — **not representative** (byte reads, 32 threads per row, iGPU): the kernel
  demonstrates correctness and feasibility, not speed.
- **ROCm/HIP**: not run (no toolchain or AMD GPU). From the audit: mechanical translation
  (hipify) covers almost everything except the two `mma.sync` points and the warp = 32 assumption.

## Decision

1. **Second backend: Vulkan**, because it runs on AMD, Intel and NVIDIA with a single codebase, and it is the
   only one I could try here. Implementation: hand-written shaders (WGSL/GLSL→SPIR-V); `wgpu`
   is fine for prototyping, `ash` if we need memory control, async queues and pinned memory as in CUDA.
2. **ROCm/HIP** remains an option for datacenter-class AMD GPUs, when there is hardware to measure it on;
   it requires parametrizing the warp size and rewriting the two `mma` kernels.
3. Before the second backend: parametrize `plan.rs` per backend and turn `RUSTICO_WARP` into a
   per-backend compile-time constant.

## Consequences

- A complete Vulkan backend is a big project (≈ 40 per-block ops, quantized kernels for ~15
  GGUF types, expert cache, paged KV); the honest estimate is a whole milestone, not a single item.
- CPU-only in CI protects the trait from CUDA-only drift in the rest of the code.
