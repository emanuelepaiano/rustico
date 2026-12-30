# NemoChonk-95B-A7B on Intel Arc Pro B60 — Xe2 ESIMD MXFP4 & Fused `route_buf` Benchmark

- **Date**: 2026-12-30
- **Hardware**: Intel Arc Pro B60 (24 GiB VRAM, Battlemage Xe2), ~38 GiB DDR4 RAM, 16 threads
- **Model**: `NemoChonk-Nano-95B-A7B-balanced.gguf` (44.6 GiB experts: 19.2 GiB VRAM, 25.4 GiB RAM)
- **Settings**: `--sycl 0 --ctx 2048 --chat --temp 0 -n 64 --adaptive-topk` (min=5, cum_mass=0.87, exclude=[0,1,27])
- **Reference**: `wiesion/NemoChonkXe2` (Apache-2.0)

## 1. Isolated Kernel Micro-Benchmark (`mxfp4_esimd_matches_dp4a`, B60)

20 iterations, `n = 2` experts (`latent = 768`, `hidden = 4096`), dense `h`, GGUF native 17-byte MXFP4 layout:

| Kernel | Latency (2 experts) | Relative | Numeric parity (`max_abs / max_ref`) |
|---|---:|---:|---:|
| `rsycl_mxfp4_experts` (subgroup-16 `dp4a`, default) | **85.8 µs** | **1.00×** | ref (`25468.45`) |
| `rsycl_mxfp4_experts_esimd` (Xe2 ESIMD FP16, opt-in) | 183.4 µs | 0.47× | `1.55 / 25468.45` (0.006%) |

**Why `dp4a` wins on GGUF layout**: GGUF stores MXFP4 as interleaved 17-byte blocks (`[u8 scale, 16 nibble bytes]`). In `NemoChonkXe2`, weights are split into 16-byte-aligned packed nibbles + separate scales, enabling single 128-byte OWORD `block_load`s. On GGUF's 17-byte stride, ESIMD must use `element_aligned` loads + per-block bit shifts, while `dp4a` coalesces across 16 subgroup lanes and sustains ~2× higher throughput. Therefore `rsycl_mxfp4_experts_esimd` is kept **opt-in** via `RUSTICO_SYCL_ESIMD_MXFP4=1`.

## 2. End-to-End NemoChonk Decode Profile (`RUSTICO_NEMO_PROFILE=1`, 63 decode + 1 prefill 32 tok)

| Configuration | Decode tok/s | Total (ms/call) | `route` (ms/call) | `host+enq` (ms/call) | `combine` (ms/call) | `head` (ms/call) |
|---|---:|---:|---:|---:|---:|---:|
| Before `route_buf` (2× `buf_read_at`/layer, 31 dec) | 31.23 | 49.26 | 7.14 | 34.44 | 2.39 | 3.82 |
| `dp4a` + fused `route_buf` (1× `buf_read_at`/layer) | 25.16–30.16 | 44.87–52.10 | **6.00–6.06** | 31.05–36.86 | 2.84–3.60 | 3.17–3.20 |
| `ESIMD` + fused `route_buf` | 24.46 | 51.02 | 6.90 | 36.01 | 3.70 | 2.72 |

## 3. Takeaways

1. **Fused `route_buf` (kept on by default)**: Cuts PCIe D2H syncs in `route()` from 56 → 28 per token, saving **~1.1 ms/call** (`7.14 → 6.00 ms/call`).
2. **Xe2 ESIMD MXFP4 (kept opt-in via `RUSTICO_SYCL_ESIMD_MXFP4=1`)**: Numerically verified against `dp4a` (0.006% relative diff, with oneAPI 2026.3 `esimd::reduce(..., std::plus<>())` + `esimd::element_aligned` fixes documented), but 0.47× vs `dp4a` without repacking GGUF into split aligned buffers.
3. **Real bottleneck on 1× B60 24 GiB**: With 35% of expert activations running on CPU (`host+enq` ~31–36 ms/call), CPU DDR4 bandwidth completely hides the ~3 ms GPU expert time. Further GPU-only expert speedups only pay off when 100% of experts fit in VRAM (e.g., 2× B60 48 GiB or DGX Spark 128 GiB).
