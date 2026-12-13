# 2026-12-10 — Long contexts: needle-in-a-haystack, 64k stress, 4k–64k bench

*[Italiano](2026-12-10-long-context.it.md) · English*

Reference machine, GSQ-RCO-IQ3_XXS, budget 5.8G, q8_0 KV in VRAM, `--ctx 66560`,
CPU in performance, **fans on automatic** (not at maximum: GPU up to 87 °C).

## Needle-in-a-haystack (`scripts/needle.py` against `rustico serve`)

Haystack: WikiText-2 (the perplexity corpus) cut to the size in tokens; the sentence
"The secret passphrase for the archive is violet-otter-4721." inserted at a line break at the
indicated depth; question in chat (`enable_thinking: false`, greedy, 24 tokens at most).

| context | depth | prompt tokens | found | prefill tok/s | decode tok/s | time s | VRAM peak MiB |
|--:|--:|--:|:-:|--:|--:|--:|--:|
| 16384 | 10% | 16245 | yes | 144.7 | 19.4 | 112.8 | 3872 |
| 16384 | 50% | 16246 | yes | 148.3 | 21.2 | 110.1 | 4256 |
| 16384 | 90% | 16245 | yes | 151.2 | 24.5 | 107.8 | 4672 |
| 32768 | 10% | 32629 | yes | 152.1 | 25.8 | 214.9 | 5024 |
| 32768 | 50% | 32630 | yes | 153.9 | 33.0 | 212.4 | 5248 |
| 32768 | 90% | 32629 | yes | 154.0 | 34.3 | 212.2 | 5312 |
| 65536 | 10% | 65397 | yes | 149.2 | 31.9 | 438.8 | 5312 |
| 65536 | 50% | 65397 | yes | 149.9 | 35.1 | 436.6 | 5344 |
| 65536 | 90% | 65397 | yes | 150.6 | 33.2 | 434.7 | 5376 |

**9 out of 9**, no OOM: the 64k test is also the stress test (peak 5.38 GB out of 6 GB, plan's expert
cache 2.12 GB; see D-032 for the 2.5 GB requirement). Across the whole series
(10 requests, 344 725 prompt tokens) decode at 64k stays at 31.9–35.1 tok/s with the expert cache
filled by real-text prefill (25.6% overall hit rate, prefill included).

## `rustico bench --depth 4096,16384,32768,65536 --pp 512 --tg 128 --ctx 66560`

Random tokens (like llama-bench), calibration 88.4 µs per pair, GPU threshold 37 tokens.

| depth | pp tok/s | tg tok/s | fill s | pool peak GB | VRAM used GB |
|--:|--:|--:|--:|--:|--:|
| 4096 | 227.8 | 34.30 | 21.4 | 5.26 | 5.57 |
| 16384 | 213.2 | 38.00 | 75.8 | 5.34 | 5.67 |
| 32768 | 206.3 | 37.82 | 154.9 | 5.36 | 5.67 |
| 65536 | 181.8 | **37.53** | 325.0 | 5.36 | 5.67 |

- Decode at 64k ≥ 35 tok/s even with the fans on automatic (GPU at 82 °C, 1935 MHz at the end
  of the run). At 4k decode is lower because the expert cache is still cold (first row of the
  series).
- Prefill 181.8 tok/s at 64k (llama.cpp 433 in the same conditions, M4): the MMQ item remains.
