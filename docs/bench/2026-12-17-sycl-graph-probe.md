# 2026-12-17 — SYCL decode: graph probe, shared q8_1 input, direct logits download

*[Italiano](2026-12-17-sycl-graph-probe.it.md) · English*

Arc Pro B60, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, whole model on the device. Branch `feature/sycl-graph`.
The "SYCL decode graph" item of `docs/piano-prestazioni-b60.md`, re-evaluated after P1–P7.

## 1. Graph of the decode step: measured, not adopted

- **Where SYCL graphs work.** The B60 and the UHD support them only through Level Zero (aspect
  `ext_oneapi_graph`). OpenCL, the faster backend in decode, has none.
- **Probe** (`tests/graph_probe.rs`, `--ignored`): one decode step recorded into a graph and replayed,
  against the same steps run eagerly. The replay repeats the same step (same position, same token):
  a timing, not a correct decode.
- The step has 1858 commands; nothing in it allocates, frees or waits. Replaying the last command, the
  logits download into pageable host memory, crashes on compute-runtime 26.44. So the graph stops one
  command short, and the download runs eagerly after each replay, as a real graph decode would do.

| Level Zero, depth ~64 | ms/token |
|---|--:|
| eager decode | 15.59 |
| graph replay + logits download | **15.02** |
| graph replay alone | 14.47 |

- **Gain.** The graph saves ~0.6 ms per token: Level Zero from ~64 to ~66.5 tok/s, about what OpenCL
  already gives eagerly (67.2, below).
- **What a real graph decode needs.**
  - The position, the KV length and the attention grid as data on the device instead of kernel
    arguments (the grid grows with the depth).
  - Stable host buffers for the per-token uploads (Engram, positions).
  - Re-recording whenever the structure of the step changes: a new KV block, a verification pass.
- **Decision.** For 1–2% over the best backend that is not worth it now. The probe stays as a
  measurement tool; to re-measure if the kernels get much shorter or Level Zero becomes the faster
  backend.

## 2. One q8_1 copy of a block's input

Every integer-dot matvec quantized its input itself, so a block whose matrices read the same input did
it several times:
- DeltaNet: `qkvz`, `beta_alpha`;
- attention: `q`, `k`, `v`, `idx_k`, `idx_q`;
- MoE: expert `gate` and `up`, shared expert `gate` and `up`;
- Engram: `key`, `value`.

Now the block declares its input as kept (`SyclDevice::keep_q8`, released by a guard). The first matvec
quantizes it into a buffer of its own, the next ones reuse it, and matvecs of other inputs in between use
the usual buffer. 1978 → 1858 commands per decoded token.

- **Same bits.** New test `a_kept_input_gives_the_same_bits`: every integer type, with a matvec of
  another input in between and the expert-indexed form. Golden and perplexity are unchanged (+0.44%,
  same top-1 93.4%). The speculative texts equal those of P6.
- **A/B on OpenCL** (tg256 at depth 0, alternated, same binary): kept 66.34 / 66.47 / 66.66 tok/s,
  not kept 65.16 / 63.03 / 65.09.

## 3. Logits download

`download` read the logits (248320 floats, ~1 MB per decoded token) into a temporary byte vector,
converted it into a second vector and copied that. Now it reads straight into the caller's slice: no
allocation per token in the decode path. A pinned host staging buffer for the copy was also tried. A/B
on OpenCL: 67.37 / 65.44 / 66.90 against 67.16 / 66.44 / 66.44 without, no difference, so it was not
kept.

## Model

`rustico bench --pp 512 --tg 128 --depth 0,4096,16384 --ctx 20000`, after a warm-up run.

| build | device | pp512 tok/s (0 / 4k / 16k) | tg128 tok/s (0 / 4k / 16k) |
|---|---|--:|--:|
| P6 | 0 (OpenCL) | 509.9 / 447.3 / 429.4 | 65.27 / 62.29 / 60.25 |
| **this** | 0 (OpenCL) | 509.8 / 447.6 / 429.5 | **67.21 / 64.19 / 61.77** |
| P6 | 2 (Level Zero) | 519.7 / 453.6 / 434.9 | 62.22 / 59.47 / 57.18 |
| **this** | 2 (Level Zero) | 514.0 / 453.8 / 434.7 | **63.50 / 60.62 / 58.73** |

Decode +2.5–3% on OpenCL, +2% on Level Zero. Prefill unchanged.

## Checks

- **Unit tests:** matvec 6/6 (the new test included), qsa 2/2, also with the host stub.
- **Golden SYCL 5/5.** Perplexity float 7.2638, integer 7.2957 (+0.44%), same top-1 93.4%.
- **Clippy** `-D warnings`: clean.
- **Speculative identity:** identical texts with no speculation, `--spec ngram --spec-force` and
  `--spec ngram,mtp --spec-force`, and identical to the P6 run.
