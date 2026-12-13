# Speculative decoding with an n-gram drafter (M7, first part)

*[Italiano](2026-12-11-speculative-ngram.it.md) · English*

`rustico serve --ctx 8192 [--spec ngram [--spec-force]]`, GSQ-RCO-IQ3_XXS, RTX 3060 6 GB,
`scripts/spec_check.py` (3 greedy prompts, 160 tokens: code, list, prose). Verifying a draft:
a single pass over `[last, draft…]` with the logits of every position; if the draft is partly wrong
we roll back (copy of the DeltaNet states in VRAM + `rewind` of KV and Engram) and re-run
the kept tokens.

| Configuration | code | list | prose |
|---------------|------|------|-------|
| without speculation                       | 25.5 tok/s | 38.1 | 23.5 |
| `--spec ngram --spec-force` (always)     | 13.9 | 22.7 | 16.0 |
| `--spec ngram` (cost model, default) | 26.7 | 36.0 | 21.1 |

With `--spec-force`: 121 verification passes, 370 tokens proposed, 183 accepted (49%), 67
rollbacks; **149 ms per verification pass** (average ~4 tokens) against ~26 ms for a decode
step, 56 ms per rollback.

## Why it does not pay off on this machine

With the experts partly on CPU, a pass of `n` tokens reads about `n` times the experts of a single
token (the tokens pick different experts: no reuse): ~37 ms per verified token against
26 ms for a decoded token. Even with 100% acceptance the expected gain is < 1.
The cost model (`SpecCosts`, online measurement of decode / verification / rollback / acceptance)
detects this and keeps speculation off (one probe every 128 opportunities): no regression
(25.5 → 26.7, 38.1 → 36.0, 23.5 → 21.1: measurement noise between two starts).

M7 exit criterion (speedup ≥ 15%, O9) **not reached** with the n-gram drafter on this hardware.
Levers: cheaper verification (batch of nearby experts, cached experts for the draft tokens),
MTP (only one extra token, reuse of shared experts), intermediate states from the DeltaNet kernel
to avoid re-running after a rollback.

## Correctness

Deterministic test (fake model): greedy output identical with and without speculation, even with
wrong drafts, stop tokens in the middle of a draft, `max_tokens`, slot reusable after a
stop (`speculative_greedy_output_equals_sequential`, `speculation_respects_stops_…`).
Real model with `--spec-force`: code and list identical to the texts without speculation; prose
differs from character 69 (the base path is not bit-for-bit deterministic, see
`2026-12-10-prefix-cache.md`: a batched verification uses different kernels from single decode).

## Verification cost by batch length (upper bound for MTP)

`--spec ngram --spec-force --draft-max k`, same 3 prompts, `scripts/spec_check.py`:

| k | tokens/pass | ms/pass | ms/token | acceptance | rollback (ms) | tok/s code / list / prose |
|---|-------------|---------|----------|------------|---------------|---------------------------|
| – (decode) | 1 | 26 | 26 | – | – | 25.5 / 38.1 / 23.5 |
| 1 | 2 | 47.9 | 24 | 68% | 32.4 | 24.6 / 43.0 / 21.1 |
| 2 | 3 | 115.4 | 38 | 63% | 49.7 | 13.9 / 20.0 / 12.7 |
| 8 (max) | ~4 | 148.7 | 37 | 49% | 55.7 | 13.9 / 22.7 / 16.0 |

Two tokens cost ~2× one (48 vs 26 ms): the tokens of a batch pick different experts and the
CPU work is proportional. An MTP drafter with k=1 (negligible drafting cost, acceptance `p`)
yields `(1+p)` tokens in `48 + 3 + (1−p)·32` ms against `26·(1+p)` for decode: break-even at
`p ≈ 0.98`, at `p = 1` the gain is +0%. Not even with intermediate kernel states (free
rollback) does it drop below `p ≈ 0.96`. MTP **cannot give a speedup** with this expert
distribution, whatever the drafter's quality: not implemented (D-040).

## MTP implemented (`serve --spec mtp`)

The MTP block (`blk.40`) is loaded by `Model::load_mtp`, has its own attention cache per
sequence and follows every forward (`mtp_advance`: for each token the pair (token, `h` of the previous
position), `h` = the trunk's residual before the final mixer; long forwards only feed the
last 16 tokens). The drafter applies the block step by step (greedy, each step on its own previous
residual) and then rewinds its cache. New backend op `hc_concat` (CPU+CUDA,
comparison test). It only starts if the n-gram has no drafts; the drafts go through the same
verification/rollback as the n-gram (identical greedy output: code and list on real texts).

Alternating A/B on the same machine (laptop hot beforehand: the absolute numbers fluctuate a lot with
temperature, see below), tok/s code / list / prose:

| Configuration | round 1 | round 2 |
|---------------|---------|---------|
| without speculation | 31.0 / 37.7 / 25.7 | 25.9 / 38.5 / 29.0 |
| `--spec mtp --spec-force --draft-max 1` | 13.3 / 16.9 / 15.5 | 22.6 / 42.6 / 19.3 |
| `--spec mtp` (cost model) | 28.8 / 35.2 / 26.7 | 26.1 / 36.7 / 24.6 |

MTP drafter acceptance at k=1: **71–74%** (n-gram at k=1: 67–68%): the MTP graph is correct.
An MTP block costs ~1.6 ms (median), so the draft is almost free; the cost is the 2-token
verification (55 ms in the "good" round, 110 ms in the hot round) plus the rollback (36–43 ms). As
predicted by the calculation in D-040: no aggregate speedup (list +10%, code −13%, prose −33%
forced); with the cost model (default with `--spec mtp`) it stays on normal decode, with no
measurable regression (the cost of `mtp_advance` falls within noise). With k=2 the 3-token
verification is 2–3× slower than the 2-token one (115–170 ms) and MTP gets even worse (7.2 / 14.1 /
6.2 tok/s in the hot round).

Note: between rounds the same base configuration goes from 17.6 to 31.0 tok/s because of the
laptop's temperature (thermal zones at 85–92 °C): compare only alternating (A/B) and repeated measurements.
