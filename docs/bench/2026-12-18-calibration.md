# 2026-12-18 — Start-up CPU calibration: what it decides, how it moves, and what it does to A/B runs (RTX 3060 Laptop 6 GB)

*[Italiano](2026-12-18-calibration.it.md) · English*

Review of the CUDA plan items. `rustico serve`/`bench` time the CPU experts at start-up (µs per expert-token pair,
`time_decode`) and the pinned upload. From the ratio they derive `prefill_gpu_min_tokens` (from how many tokens a
pass uploads its missing experts) and the C2 split (which experts of a pass the CPU takes). i7-11800H, governor
`powersave`, Qwen4-35B-A3B IQ3_XXS, `--cpu-threads 6`.

## How the measure moves

| condition | old measure (best of 2, same 8 experts) | new measure (median, RAM-bound, ≥ 50 ms) | decode tok/s |
|--|--|--|--|
| idle, 6 starts | 60–81 µs | 69–91 µs (threshold 31–53 tokens) | 26–28 |
| 4 busy threads | 117 | 132 | 22 |
| 8 busy threads | 136 | 154 | 18–20 |
| servers of the C5 runs (load not known) | 236–590 (threshold 2) | – | ~20 |

The new measure reads its experts from RAM like a decode (a pool of `4 · n_used` experts per sample layer, ~120 MiB,
above the 24 MiB L3) and takes the median of ≥ 50 ms of steps; the old one timed 8 experts that stayed in the cache.
The new one is closer to what a real pair costs, and it tracks the load. It is **not** much steadier at idle: the
spread there is the machine's (governor, turbo), not the method's.

## Does the decision it takes matter?

`bench --pp 128 --tg 16 --verify 2,4 --verify-text`, threshold 2 (everything multi-row uploads) against 64 (CPU):

| | idle (2 reps) | 8 busy threads (2 reps) |
|--|--|--|
| verify k=2, ms | 60.7 / 61.3 vs 58.1 / 59.8 | 168 / 114 vs 128 / 125 |
| verify k=4, ms | 98.1 / 98.8 vs 95.0 / 98.8 | 160 / 165 vs 235 / 233 |
| pp128 tok/s | 200 / 197 vs 201 / 195 | 115 / 93 vs 96 / 110 |

Idle the threshold does not matter (the C2 split sends the few-token experts to the CPU anyway); under load
uploading is the faster path (k=4: −30%), as the cost model says. So the calibration's choices are right on speed.
The C2 gain stays with the new measure: pp128 126.0 vs 88.4 tok/s without the share, pp512 265.5 vs 243.8.

## What it does to measurements

The choice is made once at start-up, from a noisy measure, so two servers can run different paths, and the paths
round differently. With the paths pinned (`--prefill-gpu-min-tokens 64 --no-prefill-cpu-share --cpu-threads 6`)
two servers gave **identical** greedy text on `spec_check.py`; with `--expert-cache 0` as well, `--spec mtp
--spec-force` was identical to plain decoding (the C5 note said identity could not be checked: corrected there).
With the expert cache on, speculation still changes the text: the same expert rounds differently on the GPU and on
the CPU, and speculation changes which experts are cached when.

The C5 runs were all made at 236–590 µs per pair: under heavy load (the sessions' other work), so their absolute
numbers say little; re-measured cool, the decision (no MTP on 6 GB) stands.

## Change and rules

- `time_decode` (rustico-cpu): RAM-bound pool, median of ≥ 50 ms of steps (at most 256). Test for the median;
  `host_bytes_and_calibration` checks a finite time.
- `docs/piano-cuda.md`, checks 4 and 5: pin the calibrated paths in A/B runs and spec-identity checks, write down the
  `calibration:` line of each start.
- Not done: tracking the load online (it would make a server's output depend on timing); a fixed decision would
  give up the measured −30% under load.
