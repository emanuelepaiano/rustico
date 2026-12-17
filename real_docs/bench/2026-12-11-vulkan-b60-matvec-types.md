# Vulkan on Arc Pro B60 — matvec per type and base kernels (M12) — 2026-12-11

*[Italiano](2026-12-11-vulkan-b60-matvec-types.it.md) · English*

Same machine and method as `2026-12-11-vulkan-b60-matvec-q8_0.md`. 16384×8192 matrix, 30 consecutive dispatches, GPU timestamps; subgroup fixed at 32.
Shaders in `crates/rustico-vulkan/shaders/matvec_*.comp` (original GGUF layout, one 32-lane workgroup per row, byte reads).

| type | weights | time | bandwidth | Gweights/s |
|---|---|---|---|---|
| q8_0 | 142.6 MB | 400 µs | 356 GB/s | 335 |
| q4_k | 75.5 MB | 270 µs | 279 GB/s | 497 |
| q5_k | 92.3 MB | 365 µs | 253 GB/s | 367 |
| q6_k | 110.1 MB | 456 µs | 241 GB/s | 294 |
| iq4_xs | 71.3 MB | 432 µs | 165 GB/s | 311 |
| bf16 | 268.4 MB | 831 µs | 323 GB/s | 162 |
| f32 | 536.9 MB | 1250 µs | **430 GB/s** | 107 |

f32 (32-bit aligned reads) gives the card's measurable ceiling with this access pattern: **430 GB/s**. The quantized types sit at 37–83% of the ceiling:
they are instruction-bound (extracting fields from bytes, composed `u8`/`u16`), not bandwidth-bound. First optimization to try: 32-bit `uint` reads and
more values per lane (IQ4_XS and Q6_K furthest behind). No comparison yet with llama.cpp on the same card.

## Correctness

`cargo test --release -p rustico-vulkan -- --ignored --nocapture`: each matvec against `rustico_quant::dequantize` (f64 sum) on 5 shapes each, maximum relative error 2.8e-7.
Base kernels against f64 references: rms_norm (with/without weight shared across groups of rows) ≤ 1.3e-7, softmax ≤ 2e-9, swiglu ≤ 1.4e-7, add_assign exact,
RoPE (NeoX, interleaved and contiguous M-RoPE) ≤ 1.6e-5 — the GPU's sin/cos are not correctly rounded; tolerance documented in the test: 2e-4.
Not covered: IQ3_S, IQ3_XXS, IQ2_*, IQ1_M, Q4_0 (they need the grid tables), embedding gather.

## Optimization: 32-bit reads (same session)

Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS rewritten with weights read as `uint` and x as `vec4` (`shaders/mv32_head.glsl`), blocks unrolled 4 at a time. Same tests, error ≤ 3.8e-7.

| type | before | after |
|---|---|---|
| q8_0 | 356 GB/s (400 µs) | **412 GB/s** (346 µs) |
| q4_k | 279 (270 µs)¹ | 225 GB/s (336 µs)¹ |
| q5_k | 253 (365 µs) | 221 GB/s (417 µs) |
| q6_k | 241 (456 µs) | 268 GB/s (411 µs) |
| iq4_xs | 165 (432 µs) | 174 GB/s (410 µs) |

¹ Q4_K/Q5_K are **slower** than before (the byte version had more parallelism per row): the gain only holds for Q8_0 (+16%, now at 96% of the 430 GB/s ceiling), Q6_K (+11%) and IQ4_XS (+6%). The optimization should not be considered closed: for Q4_K/Q5_K it is better to go back to the byte version or build a variant with more lanes per block.
Tried and discarded: integer product (`dotPacked4x8EXT`, via WGSL/naga because shaderc's glslang lacks the extension) on Q8_0: 419 versus 412 GB/s, not worth the dependency.

**Final outcome:** Q4_K and Q5_K restored to the byte version (274 and 253 GB/s, tests green); the 32-bit reads stay for Q8_0, Q6_K and IQ4_XS. `mv32_head.glsl` serves only these three.
