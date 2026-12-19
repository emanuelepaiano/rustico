# 2026-12-19 — Greedy verification without downloading the logits (X2): +28% with n-gram speculation

*[Italiano](2026-12-19-verify-argmax.it.md) · English*

Arc Pro B60, OpenCL (`--sycl 2`), `Qwen4-35B-A3B-B60-Q4_K`, branch `feature/sycl-verify-rows`.

## Dense matvec at several rows: no gain worth keeping
Sweep of lanes × sub-groups per row (override during the run, then removed) at k=1 / k=8 rows, µs per call. Q5_K 12288×2048:
default (8×1) 61.4 / 163.2, 16×1 55.8 / 146.5 (−9%), 32×1 59.6 / 151.3, 32×2 70.1 / 166.9, 32×4 86.3 / 191.3. That kernel is
1.3% of an 8-row pass (118 GB/s: not bandwidth, the per-token work of the integer dots), so −9% is ~0.1% of the pass. The other
dense matrices (2048×4096, 260×8192) did not move with the shape. A real gain needs a matrix-engine (DPAS/XMX) kernel for 4–16
rows: left open in the plan.

## Change
`Logits::Argmax` (model) and `Forward::verify_argmax` (engine): the head matmul runs as for `Logits::All`, but the device picks
each row's largest logit (`Backend::top_k_rows`, k = 1, ties to the lower id) and only `n` ids come back instead of
`n × 248,320` floats (8 MB at 8 rows, 2.8 ms over Thunderbolt). The scheduler uses it for a request whose sampling is plain
greedy (`Sampler::is_plain_greedy`: temperature 0, no bias, penalties or grammar; no `top_logprobs`); otherwise, or when the
model does not support it, the logits path as before. `RUSTICO_VERIFY_LOGITS=1` forces the logits path (A/B).

## Results (`run --temp 0 -n 400 --spec ngram`, prompt: repeat one sentence 40 times; generation tok/s, 2 runs each)
| | logits | argmax |
|--|--:|--:|
| tok/s | 129.55, 129.60 | 164.62, 167.79 |
| tokens per verification pass | 7.00 | 7.16 |

The output is identical (md5 `9a5f09ee…`) in all four runs; on the mixed prompt of the earlier runs (few accepted drafts) md5
`cdbb77b3…` as before. Tests: `plain_greedy_is_the_arg_max` (ties to the first maximum, and when it does not apply), the
scheduler tests with a fake model that implements `verify_argmax`; `clippy -D warnings` on the workspace.

## MTP drafts (`mtp_draft`, `min_p = 0`)
Each draft step used to download the full logits (1 MB) and scan them on the host; now the device picks the token
(`RUSTICO_MTP_LOGITS=1` restores the old path). `serve --spec mtp --spec-force`, `scripts/stream_bench.py --runs 2`
(median of 8 replies, per user): **57.4 → 66.6 tok/s (+16%)** with the logits path (`RUSTICO_MTP_LOGITS=1 RUSTICO_VERIFY_LOGITS=1`)
against the argmax path; a greedy chat reply of 160 tokens has the same md5 (`899f0b17…`) with MTP and without speculation.
Plain decode in the same client is 64 tok/s, so MTP on this model/GGUF is still only ~4% above it.

## Plain greedy decode (one token per step)
The decode step of a single greedy request (`Sampler::is_plain_greedy`, no `top_logprobs`) takes the device's arg-max
(`Forward::forward_argmax`, `Logits::Argmax` with one row) instead of downloading 1 MB of logits and running the host sampler
(a select over 248,320 candidates) between two tokens. `RUSTICO_VERIFY_LOGITS=1` restores the logits path.
`serve`, `scripts/stream_bench.py --runs 2` (median of 8 replies, per user), Q4_K B60 GGUF, no speculation, alternated:
**64.8, 66.7 → 75.6, 75.4 tok/s (+14–16%)**; a greedy chat reply of 200 tokens has the same md5 (`4b545f2d…`) in both.
