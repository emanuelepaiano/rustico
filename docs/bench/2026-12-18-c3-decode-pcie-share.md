# 2026-12-18 — C3: part of the missing experts over PCIe in decode — negative result (RTX 3060 Laptop 6 GB)

*[Italiano](2026-12-18-c3-decode-pcie-share.it.md) · English*

Item C3 of `docs/piano-cuda.md`. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, `rustico bench --pp 0 --tg 192 --depth 0
--ctx 4096 --decode-pcie-share F`, alternating runs. GPU 79–84 °C (it drifts down over the series), governor
`powersave` (D-029): compare neighbours only.

## What was tried

`--decode-pcie-share F` (default 0 = off): `round(F × missing)` of a layer's missing experts (not the ones being
admitted to the cache) are copied to pinned memory with `ExpertCache::stream_group` (4 copy threads), uploaded,
and computed by the grouped GPU matvec together with the cached experts; the CPU keeps the rest. `F` is fixed, so
the split depends only on how many experts are missing (deterministic). In `CudaBackend::moe_ffn`.

## Results (decode tok/s)

| F | run A | run B | run C |
|--:|--:|--:|--:|
| 0 | 36.6 | 33.4 | 32.9 / 31.3 |
| 0.1 | | 31.2 | |
| 0.2 | 32.2 / 33.1 | 30.5 | 30.1 |
| 0.35 | 32.2 / 30.8 | | |
| 0.5 | 28.3 / 28.4 | | |

(First run of each series cold, 17.1 tok/s, discarded.) Every share is **slower**, more the higher it is:
about −6…−9% at 0.2 and −22% at 0.5.

## Why (not measured separately)

The model of the plan said ~−0.17 ms per layer (an expert takes ~110 µs on the CPU pool, ~340 µs for two over
PCIe, in parallel). What it left out is on the host thread, before the CPU experts start: four copy threads
spawned per layer (`stream_group`; ~40 spawns of 4 per token), the wait for the previous staging event, the
RAM → pinned copy itself (competing with the CPU pool for RAM bandwidth) and the main stream waiting for the
upload. None of it overlaps the CPU experts. A version that does needs a persistent copy thread started right
after routing and the cached-expert launches split from the streamed ones (two grouped passes) — a larger change
for an estimated ≤ 10%.

## Decision

Kept as an experimental flag, **off by default**, no effect when 0 (decode path unchanged: the tests of C2 and
the baseline of C0 apply). Not worth more work on 6 GB before the other items; with the 12 GB card (fewer
missing experts per layer) it is even less useful.
