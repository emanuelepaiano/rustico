# 2026-12-17 — SYCL decode on the B60: where the time goes (device timestamps), async uploads

*[Italiano](2026-12-17-sycl-decode-profile.it.md) · English*

Intel Arc Pro B60 24 GB in a **Thunderbolt 3 enclosure** (bridge JHL6340, PCIe 3.0 x4 tunnelled), i7-11800H,
oneAPI 2026.2, compute-runtime 1.18. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, the whole model on the device, warm
page cache. `rustico bench --pp 512 --tg 128` (depth 0). Branch `feature/sycl-decode-latency`, base
`7ff3765`.

**Device numbering.** `rustico hw` lists the B60 twice: `--sycl 0` is the B60 **through OpenCL**, `--sycl 2`
the same card **through Level Zero** (index 1 and 3 are the integrated UHD). Every SYCL figure in earlier
documents (`--sycl 0`) was measured on OpenCL.

## Result

| build | device | pp512 tok/s | tg128 tok/s |
|---|---|--:|--:|
| `7ff3765` | 0 (OpenCL) | 254.1 / 464.3 | 36.66 / 38.92 / 39.03 |
| `7ff3765` | 2 (Level Zero) | 70.5 | 17.45 |
| this work | 0 (OpenCL) | 423.9 / 464.4 | **39.63 / 39.63** |
| this work | 2 (Level Zero) | **471.9** | **38.49** |

(The first pp figure of each row comes from a cold first run; the tg runs vary by ~2%.) Greedy output
of `rustico run --sycl 0 --temp 0 -n 24` is byte-identical before and after (md5 of the text); SYCL golden
tests (4) pass.

## Device-timestamp profile of the decode

`RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1 rustico bench --sycl 0 --pp 0 --tg 128`: the queue is made with
`enable_profiling`, every command keeps its event and the Rust call that enqueued it, nothing is drained
(the old serialized profile is still there as `RUSTICO_SYCL_PROFILE=drain`).

- **The device is busy 24.3 ms per token** (3113 ms over 128 tokens), against **25.2 ms per token of wall
  time** in a normal run (39.6 tok/s): the GPU is ~95% busy. Host submission, launch latency and the
  blocking uploads together cost at most ~1 ms per token. The idle time reported by the profile run itself
  is not representative: with `enable_profiling` the run slows down to 13.7 tok/s.
- So the bottleneck is **the duration of the kernels**, chiefly matvecs on matrices with **few rows**: the
  matvec gives one 32-lane sub-group to each row, so a 260-row matrix uses 260 sub-groups of a device that
  has room for over a thousand, and each walks 8192 columns alone.

Per token (device ms; bandwidth = weight bytes / time per call):

| kernel, rows × cols | calls/token | ms/token | µs/call | GB/s |
|---|--:|--:|--:|--:|
| matvec Q8_0 260×8192 (hc down_inject) | 80 | **4.30** | 53.7 | 42 |
| matvec Q6_K 248320×2048 (`output`) | 1 | 2.38 | 2384 | 175 |
| matvec Q8_0 8192×256 (hc up) | 80 | 1.31 | 16.4 | 136 |
| matvec Q5_K 12288×2048 (qkv_gate) | 14 | 1.26 | 89.9 | 192 |
| matvec Q8_0 512×2048 (shexp gate/up) | 80 | 1.19 | 14.8 | 75 |
| matvec IQ4_XS 12288×2048 | 10 | 1.11 | 111 | 120 |
| experts IQ3_S 512×2048 (8 slots) | 36 | 1.02 | 28.4 | 127 |
| experts IQ3_S 2048×512 (8 slots) | 30 | 1.02 | 33.9 | 106 |
| experts IQ2_XXS 512×2048 (8 slots) | 10 | 0.69 | 68.6 | **31** |
| matvec F32 1×2048 (shexp gate) | 40 | 0.56 | 13.9 | – (one row) |
| experts IQ3_XXS 512×2048 (8 slots) | 6 | 0.40 | 67.1 | 46 |
| matvec Q8_0 2048×512 (shexp down) | 40 | 0.36 | 9.0 | 124 |

The ~850 small element-wise kernels per token (`hc`, `copy`, `swiglu`, `rope`, `dn_*`) take 0.7–4 µs
each on the device: they are not the problem. The 14.5 uploads per token (RoPE positions of the 10
attention layers, pooled-block positions every 4 tokens, Engram rows, embedding row) cost little on OpenCL
but **halved the decode on Level Zero**: each blocking `memcpy` synchronizes the compute engine with the
copy engine (with `UR_L0_USE_COPY_ENGINE=0` the old build already reached 38.4 tok/s on device 2).

## What was changed

1. **Device-timestamp profile** (`crates/rustico-sycl/src/lib.rs` `prof`, `cpp/ctx.h` `rsycl_rec`,
   `rsycl_prof_tag` / `rsycl_prof_collect`): per call and per matrix shape, device busy time, idle gaps
   between commands, blocking/async transfer counts. `rustico bench` with `RUSTICO_PROFILE_TG=1` profiles
   the generation alone.
2. **Async uploads** (`rsycl_upload_async`): the bytes are copied into an 8 MiB pinned staging ring and the
   device copy is enqueued without waiting; when the ring wraps the queue is drained once (1 wrap in
   128 tokens). Used by every `write_f32` of the backend and by the RoPE position buffers.

## Launch and transfer costs (micro-benchmark, B60 over Thunderbolt 3)

A standalone SYCL program (not part of the repository): 1500 tiny kernels on an in-order queue.

| | OpenCL | Level Zero |
|---|--:|--:|
| eager launch, host-bound (µs/kernel) | 3.8–7.8 | 4.0–4.5 |
| SYCL graph replay (µs/kernel) | – (not supported) | **1.1** |
| tiny kernel + wait (µs) | – | 11 |
| 16 B memcpy + wait (µs) | 24–25 | 14–17 |

With the device already ~95% busy, a SYCL graph of the decode would save at most the ~1 ms of residual
gaps: it is not the next step.

## Next steps (estimated, to be measured)

- **Split-K matvec** for matrices with few rows (several sub-groups per row, local reduction): Q8_0
  260×8192, 512×2048, F32 1×2048, BF16 64/128×2048. Estimated −4 to −5 ms per token.
- `output` Q6_K at 175 GB/s → ≥ 350: about −1.2 ms.
- Expert matvecs IQ2_XXS / IQ3_XXS at 31–46 GB/s: the grid and sign tables are read from global memory for
  every value; put them in local memory.
- llama.cpp on the same card for comparison: the Vulkan build needs `spirv-headers` (not installed).
