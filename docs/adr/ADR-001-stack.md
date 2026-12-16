# ADR-001 — Stack: Rust + cudarc + our own `.cu` kernels, no ML framework in the core path

*[Italiano](ADR-001-stack.it.md) · English*

- Status: accepted (2026-12-09)
- References: PROGRESS.md D-001, APP.md §4, §11

## Context

`rustico` must run a 35B-parameter MoE (+20B Engram) on 6 GB of VRAM, with experts in RAM
computed by the CPU and a cache of hot experts in VRAM. The gain over llama.cpp comes from
fine control of: the layout of GGUF quantized blocks (read via mmap with no conversions), CUDA
streams and events (per-layer CPU/GPU overlap), planned VRAM allocation, CUDA graphs.

## Decision

1. **Stable Rust**, a workspace of separate crates (APP.md §4.1).
2. **`cudarc`** (dynamic driver loading) for context, memory, streams, events and cuBLAS.
   All `cudarc` types stay in `rustico-cuda`; the rest uses the `Backend` trait.
3. **Our own CUDA kernels** in `kernels/*.cu`, compiled by `build.rs` with `nvcc` for `CUDA_ARCHS`
   (optional NVRTC fallback). Porting from ggml is allowed with attribution (MIT).
4. **Our own CPU kernels** with runtime dispatch (AVX-512/AVX2/scalar) on the original GGUF blocks.
5. **Our own GGUF parser** (`rustico-gguf`) on `memmap2`: zero-copy, full bounds
   validation, no dependency on ggml.

## Rejected alternatives

- **candle / burn / tch** as a core dependency: quantized formats and layouts not aligned with GGUF
  (they would require repacking), limited control over streams/memory, heavy dependencies. They remain
  allowed as a reference in tests, with a note in PROGRESS.md.
- **Bindings to ggml/llama.cpp**: would defeat the purpose (our own MoE scheduler and placement) and
  tie the project to ggml's C API, which changes often.
- **`cust` / `rustacuda`**: less maintained than `cudarc`.

## Consequences

- More code to write and test (every kernel with a CPU reference and a documented tolerance).
- `nvcc` is needed for the full build; the `--no-default-features` build stays CPU-only.
- `THIRD_PARTY.md` must track every port from ggml/llama.cpp.
