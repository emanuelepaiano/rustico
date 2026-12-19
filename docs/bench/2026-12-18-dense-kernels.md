# 2026-12-18 — Slow dense kernels of the decode: +17–24% decode, same bits (RTX 3060 Laptop 6 GB)

*[Italiano](2026-12-18-dense-kernels.it.md) · English*

From the C8 profile (`2026-12-18-c8-cuda-graphs.md`): several small products of the decode ran far below the card's
~300 GB/s. Two causes, both fixed without changing a single bit of any result.

## Causes and changes

1. **F32/BF16/F16 matvec** (router 2048→256 F32; `ssm_beta_alpha`, `indexer.*`, `attn_k/v` BF16): each lane read
   its 32 values one by one, BF16/F16 even byte by byte (`ld16`). Now `dq32` reads them with 16-byte loads (`__ldg`
   of `float4`/`uint4`) when the chunk is 16-byte aligned (whole matrices always are), else as before. The values,
   and so the products, are the same.
2. **Integer-dot matvec (mmvq) on short rows**: one row per block of 4 warps, with ggml's split of K. A row that
   needs ≤ 32 threads (`cols / qk · qi / vdr`: Q8_0 256 columns, the experts' down product at 512 columns) left 3
   warps idle; ≤ 64 threads (expert gate/up at 2048 columns, Q8_0 512) left 2. New kernels `mmvq_*_1w`, `_1w2` and
   `mmvq_grouped_*_w`, `_w2` (`mmvq_warp_rows`): a block takes 4 or 2 rows, each thread the blocks and words of the
   same thread of `mmvq_impl`, and the row sum is formed in the same order (warp 0, + warp 1, + the idle warps'
   zeros, `warp_sum`). One token only; the multi-token kernels are untouched.

## Micro-benchmark (`bench_quant_products`, 1 token, µs)

| product | before | after |
|--|--:|--:|
| Q8_0 256→8192 (`hc_*_up`, 80 per token) | 26.5 | 12.5 |
| F32 2048→256 (router, 40 per token) | 29.0 | 11.8 |
| BF16 2048→64 (`ssm_beta_alpha`, 30 per token) | 16.6 | 5.9 |
| BF16 2048→128 (`indexer.k_proj`) | 16.7 | 6.1 |
| BF16 2048→512 (`attn_k/v`, `indexer.q_proj`) | 42.0 | 9.2 |
| Q8_0 512→2048 (`ffn_down_shexp`) | 10.3 | 8.8 |
| IQ3_S/IQ2_S 2048→512, one expert | 7.8–7.9 | 7.3–7.4 |

In the decode profile (nsys, `bench --tg 64`): GPU busy 16.7 → 12.6 ms per token; the grouped expert down product
57 → 25 µs per launch.

## Decode A/B (`bench --pp 512 --tg 128 --depth 0,4096 --cpu-threads 6 --prefill-gpu-min-tokens 64`)

Old = the previous commit of this branch, new = this one, alternating; GPU ~74 °C, calibration 79–116 µs per pair.

| pair | tg @0 old → new | tg @4096 old → new |
|--|--|--|
| 1 | 32.28 → 40.94 | 40.83 → 51.87 |
| 2 | 32.17 → 38.08 | 41.67 → 51.63 |
| 3 | 34.04 → 38.22 | 41.23 → 49.95 |

**+17% at depth 0, +24% at 4096**, 3 pairs out of 3. Prefill unchanged (pp512 378–412 vs 374–432, noise). Server
(`spec_check.py`, one pair): 35.3 / 38.1 / 30.7 → 36.3 / 44.3 / 32.1 tok/s.

## Same bits

- `mmvq_one_token_matches_batch_bit_for_bit` (new): the one-token kernels give the multi-token kernels' rows, bit for
  bit, for Q8_0, K and IQ types at short and long rows.
- `f32_matvec_matches_its_arithmetic_bit_for_bit` (new): F32/BF16/F16 matvec against a host emulation of its exact
  summation order.
- `serve` with pinned paths and the expert cache **on**: old and new binary give **identical** text on the three
  `spec_check.py` prompts (so the grouped expert kernels too). With `--expert-cache 0`, `--spec mtp --spec-force` is
  identical to plain decoding.
- Golden CUDA: golden_full 459/491 top-1, KL mean 2.66e-2 (as before), golden_gpu 6/6, multi_seq 2/2.

## Second round: what is left, and three tries that did not pay

Where a decode token goes now (nsys, second half of `bench --tg 64`, ~24.6 ms): GPU kernels 12.5 ms, waiting for the
CPU experts 7.7 ms, the router round trip (logits to the host, routing, next launches) 1.8 ms (45 µs per layer),
other gaps ~1 ms. The shared expert and the cached experts run **while** the CPU computes the missed ones, so making
them faster does not shorten the token; only the work before the routing does.

| try | result |
|--|--|
| `rms_norm_f32` loop unrolled (8 loads in flight, same order of additions) | 5.1 → 5.1 µs: latency-bound (4 rows on 4 SMs). Reverted. |
| f32 matvec with fewer warps per block when few rows (router: 32 blocks on 30 SMs) | slower (router 11.8 → 15.8 µs, BF16 64 rows 5.9 → 19.2): with fewer threads a block stages `x` into shared memory more slowly. Reverted. |
| router readback: token and logits copied into page-locked memory, one stream wait instead of two blocking copies | tg @0 40.2 / 39.0 / 36.3 vs 39.8 / 36.7 / 36.7, @4096 52.0 / 48.1 / 49.8 vs 51.7 / 49.9 / 50.8: no gain. Reverted. |

A trap found on the way: after `DeviceBuf::download_pinned`, `PinnedBuf::as_slice` returned **stale** data when the
copy was queued behind a kernel (logits and token from earlier layers; the decode "ran" at 47–54 tok/s on wrong
routing, caught because the greedy text changed from the first tokens). The docs of both said the read waits; they
now say to synchronize the stream, and the `device` test does. No production path relied on it.

What remains of the dense part is small (the Q6_K output head, 1.3 ms, is at bandwidth); the CPU experts (31% of the
token waiting) and the router round trip are the rest.
