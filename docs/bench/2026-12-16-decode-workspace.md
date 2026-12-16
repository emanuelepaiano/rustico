# 2026-12-16 — Decode workspace: what the pool costs per token

*[Italiano](2026-12-16-decode-workspace.it.md) · English*

RTX 3060 Laptop (sm_86), CUDA 13.2. Qwen4-35B-A3B IQ3_XXS,
`rustico bench --depth 0 --pp 8 --tg 128 --ctx 4096 --cpu-threads 8 --prefill-gpu-min-tokens 43`,
warm page cache.

## Baseline today

| run | tg tok/s |
|---|---|
| 1 | 26.7 |
| 2 | 25.8 |
| 3 (with the pool counter) | 28.4 |

Lower than the 33.4–34.2 of `2026-12-10-decode-sync.md` on the same command; the cause was not
investigated (thermal state not recorded). With a cold page cache the same run gives 12.1 tok/s
(experts read from disk), so it is not a baseline.

## Scratch allocations in decode

- `rustico bench` now prints the pool counters: **149 799 hits, 7 553 misses** (the misses are the
  weight upload at load). Over ~136 forwards that is **~1100 pool allocations per token**, all
  served from the cache.
- `cargo test --release -p rustico-cuda --test pool_cost -- --ignored --nocapture`:
  alloc + drop of a cached block = **126 ns**.
- Cost per token: 1100 × 126 ns ≈ **0.14 ms of ~35 ms (0.4%)**.

## Verdict

Pre-allocated workspaces would remove at most ~0.14 ms/token of host time: below the noise of the
runs above (±1.5 tok/s ≈ ±2 ms). Not done (D-041). The only reason left to have them is fixed
addresses for CUDA graphs, whose ceiling is the 4.8 ms of launch API of `2026-12-10-decode-sync.md`,
mostly overlapped with the GPU.
