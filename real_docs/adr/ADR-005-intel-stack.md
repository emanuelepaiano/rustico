# ADR-005 — Intel stack (future plan)

*[Italiano](ADR-005-intel-stack.it.md) · English*

- Status: **proposal**, revised on 2026-12-11 after the user said they have an Arc Pro B60 and want to use SYCL as well; no Intel-specific code written
- References: ADR-004 (Vulkan as the second backend), MILESTONES M11/M12

## Context

The development computer has an Intel UHD iGPU (TGL GT1) with the Mesa ANV driver and a Vulkan loader; there
is no oneAPI, `icpx`, Level Zero or Arc GPU. The M11 spike already ran a Q8_0 matvec on
that iGPU via Vulkan. What follows is a plan, not a measurement: performance on Arc has not been
tried anywhere.

## Update: available hardware

The user owns an **Intel Arc Pro B60** (Battlemage / Xe2, XMX, 24 GB; it is not installed in the current
development computer, where `lspci` shows only the Intel iGPU and the RTX 3060). I read "BattleImage/XE
SYCL" as *Battlemage / Xe with SYCL*: if something else was meant, correct this line. Consequences:
the hardware to measure on exists, so the threshold in decision 4 is no longer a gate but a
comparison to be made; SYCL enters the plan as a second Intel path, next to Vulkan. The order
the user wants: Intel backend **before** ROCm.

## Update 2026-12-11: B60 connected, first measurements

The B60 is now in the development machine (`xe` driver, Mesa 26.1.6 ANV, Vulkan 1.3): 24 GB, subgroup 16..32, fp16/int8/dot product, 6 cooperative matrix shapes
(fp16 and sint8). A hand-written Q8_0 matvec in GLSL, in the original GGUF layout and without optimizations, reaches 335–371 GB/s of weights
(`docs/bench/2026-12-11-vulkan-b60-matvec-q8_0.md`): Vulkan is a credible path on the B60, so we proceed with M12. SYCL (M13) is still to be decided with the comparison
in decision 3. Tools not present: oneAPI, Level Zero, `glslc`; GLSL is compiled with `shaderc` (a Rust crate).

## Hardware tiers

| Tier | Memory | Matrices | Notes for rustico |
|------|--------|----------|-------------------|
| iGPU (UHD, Iris Xe) | shared with system RAM | no XMX; `dp4a` yes | MoE experts are already in RAM: zero-copy, but the bandwidth is the CPU's |
| Discrete Arc (Alchemist, Battlemage) | 8–16 GB dedicated | XMX | the interesting case: more VRAM than the 6 GB 3060 |
| Data Center GPU / Gaudi | — | — | out of scope |

## Stack options

| Option | Pros | Cons |
|--------|------|------|
| **Vulkan** (already chosen in ADR-004) | a single backend for AMD/Intel/NVIDIA; works today on the development iGPU; `VK_KHR_shader_integer_dot_product` (dp4a) and `VK_KHR_cooperative_matrix` (XMX) where the driver exposes them | performance depends on the driver; optimizing for XMX requires cooperative-matrix code |
| **SYCL / oneAPI (DPC++, oneMKL)** | Intel's official stack, llama.cpp has a SYCL backend as a comparison reference | heavy toolchain (oneAPI) as a build dependency; Rust talks to it only via a C++ library + FFI; a third set of kernels |
| **Level Zero directly** | memory and queue control like the CUDA driver API | no kernel compiler included (SPIR-V to be produced elsewhere); yet another backend of its own |
| **OpenVINO** | great for whole models | works on the model graph, not on hand-written kernels over GGUF/MoE with offloading: it does not fit |
| **OpenCL** | portable | declining on recent Intel drivers; no advantages over Vulkan |

## Proposed decision

1. **Two paths on Intel, in this order**, both behind the `Backend` trait:
   1. **Vulkan** (ADR-004): the portable backend, the first to be brought to "correctness = CPU reference".
   2. **SYCL/oneAPI** (DPC++, `joint_matrix` for XMX, oneMKL for dense matmuls): an Intel-only backend,
      meant to exploit Xe2 to the fullest; the comparison reference is llama.cpp's SYCL backend.
2. **Integrating SYCL with Rust**: kernels are compiled with `icpx` into a C++ shared library
   with a flat C interface (alloc, upload, one entry point per op/block), called from a
   `rustico-sycl` crate via FFI; `build.rs` builds it if it finds oneAPI (`sycl` feature, off by
   default, like `cuda`). No SYCL types outside that crate (rule 5 of AGENTS.md, extended).
3. **Sharing work**: the parametrization of `plan.rs`, the block golden tests and the CPU
   reference are common; the kernels are not. Before writing the second path we do a
   comparison to decide how much to invest: same model, same B60, Vulkan against SYCL, in
   `docs/bench/`. If one of the two is clearly behind (proposal: < 70% of the other in decode and
   prefill) we stop there and keep the faster one as the reference Intel path.
4. Intel optimizations inside Vulkan: `dp4a`, cooperative matrices, required subgroup size, chosen at
   runtime from the device's capabilities. Inside SYCL: `joint_matrix` and `reqd_sub_group_size`.
5. **Memory**: the B60 has 24 GB, far more than the 6 GB 3060: the planner must be able to keep many
   more experts in VRAM (and maybe almost all of a small quantized model), so the offload strategy
   changes per backend, not just the numbers. The iGPU remains the unified-memory case.
6. **ROCm comes after** Intel, as requested; ADR-004 applies for its prerequisites.

## Risks

- The iGPU shares bandwidth with the CPU that already serves the cold experts: it may not beat the CPU.
  The first test is this one, before optimizing any kernel.
- Cooperative matrices on ANV depend on the Mesa version and on the GPU generation.
- More backends = more surface to maintain: the constraint is to keep the Intel kernels in just two places
  (`rustico-vulkan`, `rustico-sycl`) and to have identical golden tests for both.
- Decode for this model is bandwidth-bound, not compute-bound (see D-040): XMX matters
  mostly for prefill.
