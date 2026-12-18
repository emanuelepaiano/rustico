# 2026-12-18 — C7: warm start of the expert cache from a profile — no robust gain (RTX 3060 Laptop 6 GB)

*[Italiano](2026-12-18-c7-expert-profile.it.md) · English*

Item C7 of `docs/piano-cuda.md`. The mechanism already exists: `rustico serve --expert-stats FILE` loads the
per-(layer, expert) scores of an earlier run and fills the cache with the hottest experts at start-up
(`warm_up_experts`), and writes the file back at shutdown (SIGINT). A profile is therefore built by serving typical
prompts once with the flag; no new command is needed. (The idea of Strata's `--dump-routing` ranking is the same.)

## Measure

Profile: `spec_check.py --n 300` plus three chat-style prompts (Italian/English, code), 40 976 bytes. Then, with
`--cpu-threads 6 --prefill-gpu-min-tokens 8` fixed (the start-up calibration picks 4–8 threads from run to run
and moves the numbers by more than the effect), three requests on a fresh server: 64, 64 and 200 tokens, on
prompts not in the profile. tok/s, cold start against warm start, alternating:

| run | cold | warm |
|--|--|--|
| 1 | 21.0 / 22.5 / 30.4 | 23.4 / 20.1 / 24.2 |
| 2 | 16.4 / 19.3 / 25.8 | 18.0 / 16.1 / 18.6 |
| 3 | 16.8 / 15.8 / 21.1 | 15.2 / 13.4 / 16.5 |
| (after the room fix below) 1 | 17.7 / 16.7 / 24.3 | 23.2 / 18.4 / 25.8 |
| (after the room fix) 2 | 17.0 / 16.8 / 21.9 | 16.4 / 12.0 / 18.1 |

GPU 70–85 °C and the CPU calibration drifting (60 → 270 µs per pair over the session): within a run the first
request is sometimes better warm (+11…+30%), the later ones worse than cold (the cold cache adapts to the actual
prompts within ~60 tokens, a generic profile does not). No consistent gain.

## What changed

`warm_up_experts` now stops admitting when the pool has less than 384 MiB of budget left: it used to fill the whole
budget, so the first big pass had to lend slots straight away (50 lent slots in the warm runs remain: the first
prefill's scratch is learned only after it ran).

## Decision

Keep the flag as it is (off unless given, as `rustico tune` already sets it up); do not make a profile the
default. Two things would make it pay and are not done: weighting the profile by recency/prompt type, and a bulk
refill after C1b's lending (≈ 0.4 s per long prompt by the numbers above: not worth a new hook).
