# 2026-12-17 — SYCL split-K matvec on the B60: decode 39.6 → 47.2 tok/s

*[Italiano](2026-12-17-sycl-splitk.it.md) · English*

Same machine and model as `2026-12-17-sycl-decode-profile.md` (Arc Pro B60 in a Thunderbolt 3 enclosure,
Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, whole model on the device). `rustico bench --pp 512 --tg 128`, depth 0.
Branch `feature/sycl-decode-latency`.

## Result

| build | device | pp512 tok/s | tg128 tok/s |
|---|---|--:|--:|
| async uploads (`d46c626`) | 0 (OpenCL) | 464 | 39.6 |
| async uploads (`d46c626`) | 2 (Level Zero) | 472 | 38.5 |
| **split-K** | 0 (OpenCL) | 460.8 / 461.8 / 463.4 / 462.6 / 462.5 | **46.78 / 47.13 / 47.18 / 47.17 / 47.31** |
| **split-K** | 2 (Level Zero) | 474.5 / 465.0 / 467.7 / 473.0 | **45.59 / 45.16 / 45.36 / 45.46** |

Decode **+19%** on OpenCL, +18% on Level Zero; prefill unchanged (the batches of ≥ 16 tokens use the
tiled GEMM). The first Level Zero run after each rebuild came out at 24.3 and 18.4 tok/s (2 cases out of 2,
not repeated in the following runs): most likely the JIT compilation of the kernels at first use, not
verified.

## What changed

The one-token matvec gave one 32-lane sub-group to each row. On matrices with few rows most of the
device was idle and each sub-group walked a long row alone (Q8_0 260×8192 at 42 GB/s). Now each row gets
`split` sub-groups (power of two up to 16, at least 4 blocks each), each on a contiguous run of blocks;
the partial sums are added in sub-group order through local memory, so the result is deterministic.
`split` is chosen so that `rows × split` reaches **1024** sub-groups (`RSYCL_SPLITK_TARGET`; env
`RUSTICO_SYCL_SPLITK=<n>`, 0 turns it off): 260 rows → 4, 512 → 2, 1–64 → 16, 2048 rows and more → 1.

Target sweep (tg128 tok/s, OpenCL, alternated runs):

| target | 0 (off) | 512 | 1024 | 1536 | 2048 | 4096 | 8192 | 16384 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| tok/s | 39.63 / 39.65 / 39.44 | 44.04 / 43.92 | **47.61 / 47.14 / 47.47 / 47.43** | 46.96 / 46.53 | 46.77 / 46.69 / 45.82 | 44.69 / 43.69 | 43.98 | 41.08 |

Splitting the 2048-row matrices (target ≥ 4096) slows them down (Q8_0 2048×512 9.0 → 12.7 µs, Q5_K
2048×4096 33.8 → 43.5 µs).

Device time per call (profile with device timestamps, OpenCL):

| matvec | before | after |
|---|--:|--:|
| Q8_0 260×8192 (hc down_inject) | 53.7 µs (42 GB/s) | **16.4 µs** (138 GB/s) |
| Q8_0 512×2048 (shexp gate/up) | 14.8 µs | 9.2 µs |
| F32 1×2048 (shexp gate) | 13.9 µs | 2.6 µs |
| BF16 64×2048 | 10.4 µs | 3.6 µs |
| F32 256×2048 (router) | 13.6 µs | 7.2 µs |
| Q8_0 8192×256 (hc up, not split) | 16.4 µs | 19.8 µs |

Device busy time: 24.3 → **20.2 ms per token** (wall 25.2 → 21.2 ms).

## Speculative decoding: same output, bit for bit

The several-token matvec (2–15 tokens: the verification pass) now uses the same runs of blocks and the
same order of the partial sums, and the one-token kernels call the same decoder (`lane_sum_nt<1>`
instead of `lane_sum`). This also fixed an older difference: **even before split-K**, the one-token and
several-token matvecs differed in the last bit on Q8_0 (the compiler fused the multiply-adds differently in
the two functions), so the greedy identity with speculation held only by luck. New test
`split_k_several_tokens_match_one_token_bit_for_bit` (14 types, 2–15 tokens, even and uneven runs) passes
with split-K on and off; it fails on the old code.

Through the server (`serve --sycl 0 --ctx 4096`, `/v1/completions`, temperature 0, 160 tokens, a code
prompt and an Italian prose prompt, each sent twice so that the second hits the prefix cache): **no
speculation, `--spec ngram`, `--spec ngram --spec-force`, `--spec ngram,mtp --spec-force` give the same text**
(same md5 for all 4 requests of each configuration). Before the unified decoder the code prompt gave two
different texts (443 or 446 characters) depending on the configuration and on whether the prompt came
from the cache, also with split-K off.

The cost: the unsplit Q8_0 8192×256 goes from 16.4 to 19.8 µs with the shared decoder, compensated by the
faster split runs (total device time unchanged at 20.2 ms per token, decode 47.2 tok/s with or without it).

## Correctness

`cargo test -p rustico-sycl --release` (3 tests, the new one included), SYCL golden (4) green, clippy
`-D warnings` and fmt clean; `rustico run --sycl 0 --temp 0 -n 24` gives the same text as before (md5).

## Where the time is now (20.2 ms per token)

`output` Q6_K 2.4 ms (175 GB/s), Q8_0 8192×256 1.6 ms, Q8_0 260×8192 1.3 ms, Q5_K 12288×2048 1.2 ms,
IQ4_XS 12288×2048 1.1 ms, IQ3_S experts 2.0 ms, IQ2_XXS experts 0.7 ms (31 GB/s). Next: `output` Q6_K,
rows of 256 columns (several rows per sub-group), IQ tables in local memory.
