# 2026-12-18 — F2: DFlash 2 drafter on the B60 (SYCL), tok/s and acceptance

*[Italiano](2026-12-18-f2-dflash2-sycl.it.md) · English*

Target Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, `run --sycl 2` (Arc Pro B60, OpenCL), drafter `qwen4-dflash2-bf16.gguf`
(the same as `2026-12-17-f2-dflash2-cpu.md`). Branch `feature/f2-dflash2`, commit `aacb9ac`. Fresh release
build (`--features sycl`); one untimed run first (JIT).

## What runs on the device

`DFlash<'a, OnBackend<SyclBackend>>` (`rustico_cpu::reference::dflash`): the drafter's matrices (fc, q/k/v/o,
gate/up/down, the two conv projections per layer, `sel_proj`; BF16) are prepared by a second `SyclBackend` on
the same card, and each product is upload `x` → `Backend::matmul` → download `y`. Norms, the two-tap
convolutions, RoPE, the attention of ≤ 8 rows over the context window and the codebook selector stay on the
host. The target's `output` head runs on the model's own device workspace. `run`/`serve --sycl N --spec
dflash2 --drafter <gguf>` choose this path; without `--sycl` the drafter is the f32 CPU reference.

## Greedy identity

- `rustico run --sycl 2 --temp 0 -n 64 -p "The history of the printing press"`: md5 `d2425e3e23243ad3243549025270bf73`
  without the drafter, with `--spec dflash2`, and with `--spec dflash2 --spec-force` (same as the main session's
  baseline).
- `scripts/dflash_check.sh` (4 chat prompts × 128 tokens, `BACKEND="--sycl 2"`): token ids identical on every
  prompt, with `--spec-force` and with the default policy (`FORCE=""`).

## Speed and acceptance (128 tokens, short context, `--spec-force`: chain of 7, every draft verified)

| Prompt | tg without drafter | tg with drafter | Passes | Drafted | Accepted | Tokens per pass | Kept at position 1 / 2 / 3 / 4 |
|---|--:|--:|--:|--:|--:|--:|---|
| code (`is_prime`) | 58.7 | **98.5** (×1.68) | 18 | 120 | 109 (90.8 %) | **7.06** | 100 / 100 / 89 / 83 % |
| maths (sum 1..100) | 58.2 | 57.3 (×0.98) | 29 | 195 | 90 (46.2 %) | 4.10 | 86 / 59 / 48 / 38 % |
| chat (blue sky) | 57.4 | 36.4 (×0.63) | 31 | 217 | 41 (18.9 %) | 2.32 | 71 / 45 / 16 % |
| prose (story) | 57.4 | 32.2 (×0.56) | 51 | 350 | 46 (13.1 %) | 1.90 | 71 / 14 / 4 / 2 % |
| **all** | | | 129 | 882 | 286 (32.4 %) | **3.22** | |

tok/s = the run's "generation … after the first". Without the drafter the same build gives 64.3 tok/s on the
printing-press prompt (no chat template).

**Cost of one pass**: drafter 19.6–21.3 ms (on the CPU reference it was 2 250–3 715 ms), verify of 8 rows
42.7–47.6 ms, a decode ~17.2 ms. A pass costs ~66 ms ≈ 3.8 decodes, so speculation pays only above ~3.8
tokens per pass: code (7.06) and maths (4.10, break-even) do, chat and prose do not.

**Default policy** (no `--spec-force`): the cost model drafts rarely (6–8 passes per prompt, 1–2 drafts) and
the speed stays at the baseline: 61.0 / 60.0 / 59.0 / 54.8 tok/s (code / maths / chat / prose).

## Where the time goes, next steps

- Verify: 8 rows cost 2.7 decodes (F0 measured 2.46×): F1/F3 territory.
- Drafter: ~45 products, each a blocking upload / download round trip, plus the target's head on 7 rows.
  Keeping the activations on the device (one queue, no per-product sync) and fusing the small row work should
  bring it to a few ms; with ~5 ms of drafting and today's verify, the break-even drops to ~3 tokens per pass.
- The plan's ≥ 150 tok/s needs both (and F3).

## Second round: grouped products, attention and top-k on a pool (same day)

Profile of one drafter pass before (temporary timers, chat prompt): 17.5 ms = products 7.2 (~57 blocking
round trips), target head on 7 rows 4.8 (one matvec + 7 × 248k logits down), host attention 2.9
(single-threaded, grows with the context up to the 2048 window), selector top-k 1.2, the rest ~1.3.

Changes (`crates/rustico-cpu/src/reference/dflash.rs`): `DraftDevice::matmul_many` (products sharing their
input: q/k/v, gate/up, the context's k/v — one upload, every product queued, then the downloads); the
attention, one (row, head) per task, and the top-k of the draft rows on the drafter's own `ThreadPool`
(8 unpinned workers). Same arithmetic per element: the bit-exact tests still pass.

| Prompt | tg without drafter | tg with drafter | × | Drafter ms per pass | Verify ms per pass |
|---|--:|--:|--:|--:|--:|
| code | 62.8 | **116.9** | 1.86 | 14.2 | 40.2 |
| maths | 62.8 | **70.2** | 1.12 | 14.5 | 39.4 |
| chat | 62.8 | 42.5 | 0.68 | 15.5 | 40.1 |
| prose | 62.8 | 37.5 | 0.60 | 15.6 | 38.6 |

Same drafts and acceptance as above (`--spec-force`, 128 tokens); greedy ids identical on all four, md5 of
the printing-press run unchanged. The baseline of this run is 62.8 tok/s (58 in the first round: the card
was warmer). A pass now costs ~55 ms ≈ 3.4 decodes. What is left in the drafter: the target's head (~5 ms,
a device top-k would avoid the logits download) and ~35 products.

## Tests (B60)

- `cargo test -p rustico-sycl --release` (`RUSTICO_SYCL_DEVICE=0`, Level Zero): matvec 7 ok (1 ignored), qsa 2 ok.
- `--features golden --test golden_sycl --test multi_seq -- --ignored` (`RUSTICO_MODELS=~/Modelli`): golden 5 ok
  (perplexity included, 104 s), `forward_multi_matches_single` ok.
- `rustico-cpu` `reference::dflash::tests::a_backend_device_matches_the_host_pass`: `OnBackend<CpuBackend>`
  against the reference (hidden < 10⁻⁴, same drafts, buffers reused).
