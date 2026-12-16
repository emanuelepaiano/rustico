# 2026-12-10 — Decode synchronizations: router, small uploads, launches

*[Italiano](2026-12-10-decode-sync.it.md) · English*

RTX 3060 Laptop (sm_86), CUDA 13.2, i7-11800H. Qwen4-35B-A3B IQ3_XXS,
`rustico bench --depth 0 --pp 8 --tg 128 --ctx 4096 --cpu-threads 8 --prefill-gpu-min-tokens 43`.

## Where the time goes (nsys, 136 forwards)

- Decode 33.4–34.2 tok/s (~29.7 ms/token); GPU time in kernels 2.16 s (~15.9 ms/token).
- `cuLaunchKernel`: 219 489 launches (~1600 per token), 3.0 µs of API each = 4.8 ms/token of
  CPU, largely overlapped with execution.
- `cuMemcpyDtoHAsync`: 10 448 reads (router logits and tokens for the CPU experts), 146 µs
  on average: it is the **wait for the GPU work** already queued, not the cost of the copy.
- Host MoE: "router wait" 1.46 s over 5160 calls (283 µs per layer = waiting on the GPU), CPU experts
  1.20 s, the rest 0.62 s.

## Synchronization round trip (`readback_round_trip`, idle GPU, 2000 trials)

| method | µs |
|---|---|
| blocking copy (`cuMemcpyDtoHAsync` + sync, 1 KB) | **9.5** |
| copy to mapped host memory + kernel that raises a flag + host spin | 21.6 |

Per-layer synchronization is already under the criterion's 30 µs with the blocking copy (the driver
already spins on small copies); spinning on mapped memory costs an extra launch and the
system-wide visibility of the flag. The router stays on the blocking copy; `hostio::Readback` stays
as a measurement tool (`CudaBackend::bench_readback`).

## Small uploads via a pinned ring (`hostio::UploadRing`)

Routing tables, positions and CPU-expert outputs go through a page-locked ring (4
segments of 1 MiB) with asynchronous copies, instead of copies from pageable memory (driver
staging). A/B with HEAD (two alternating runs): 33.41 / 34.19 against 33.78 / 32.82 tok/s —
**no measurable difference** (the 19 130 `cuMemcpyHtoDAsync` averaging 19 µs are dominated by the
2758 expert uploads, 3 GB, on their own stream).

## Not done: CUDA graphs

Decode has a host round trip for every MoE layer (routing on the host, missed experts on the CPU):
a graph could cover only the segments between two synchronizations (~40 launches), with fixed
addresses — it first requires all the decode scratch to come from pre-allocated workspaces instead
of from the pool. The maximum estimated gain is the non-overlapped part of the 4.8 ms/token of launch
API. Postponed (see PROGRESS, D-035).
