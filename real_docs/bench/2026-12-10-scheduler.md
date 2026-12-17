# 2026-12-10 — Scheduler and server: decode with multiple sequences

*[Italiano](2026-12-10-scheduler.it.md) · English*

Reference machine (RTX 3060 Laptop 6 GB, DDR4-2933), GSQ-RCO-IQ3_XXS, budget 5.8G,
`--ctx 8192`, q8_0 KV in VRAM, greedy (`--temp 0`), **cold expert cache** (no
`--expert-stats`): the absolute numbers are below those of the steady-state benches (≈ 40 tok/s).

## `rustico run` (128 tokens)

| Case | Decode |
|------|--------|
| 1 prompt, first run | 27.14 tok/s |
| 1 prompt, second run | 26.75 tok/s |
| 2 prompts, `--parallel 2` (interleaved passes) | 13.36 + 10.07 tok/s per request, **20.83 tok/s** total |
| 2 prompts before the calibration fix (GPU threshold = 1 token) | 7.4 tok/s, 0% expert cache hit |

- The ids generated in parallel are **identical** to those of each prompt alone (40 and 128 tokens).
- In parallel the total drops below the single case: each pass does one forward per sequence, the
  experts of two different sequences compete for the cache (M5 sub-item b: multi-sequence
  batch in the same forward).
- Calibration: `time_decode` picked different experts at every repetition; with a cold page cache
  it measured the disk, the CPU cost per pair came out enormous and the `prefill_gpu_min_tokens`
  threshold dropped to 1 (every decode token loaded experts over PCIe without going through the
  cache). Now the warm-up repetition uses the same experts and the threshold is at
  least 2.

## `rustico serve` (`--ctx 16384 --parallel 2`, curl)

| Request | Result |
|---------|--------|
| `/v1/completions`, 40 tokens | 20.95 tok/s (cold cache), same text as `rustico run` |
| same, `stop: ["Italy"]` | 13 tokens, `finish_reason: stop`, text before the stop string |
| 2 concurrent requests of 64 tokens | 12.4 and 12.8 tok/s |
| streaming chat (SSE) | OpenAI chunks, the last with `finish_reason` + `timings`, then `usage` and `[DONE]` |
| client disconnected mid-stream (`curl --max-time 2`, `head -c`) | request cancelled (2 cancelled at the end of the session) |
| prompt = previous prompt + reply + new text | `cache_n` 16: only 6 tokens evaluated |

At the end of the session: 8 requests served, 2 cancelled, 120 prompt tokens (16 from the slot's
cache), 261 generated; expert cache hit 63.3%.
