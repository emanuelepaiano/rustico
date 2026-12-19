# Expert cache size vs decode speed — RTX 3060 Laptop 6 GB, Qwen4-35B-A3B Q4_K_M

Command: `rustico bench --model … --split … --pp 256 --tg 64 --ctx 2048 --expert-cache <SIZE> --json`
(one run each, CPU calibration varies between runs, so read the trend, not the digits).

| `--expert-cache` | slots/layer | of the expert bytes | pp tok/s | tg tok/s |
|------------------|-------------|---------------------|----------|----------|
| 1G | 13 | 5.3 % | 10.1 | 1.64 |
| 2G | 27 | 10.7 % | 22.1 | 5.29 |
| 3G | — | — | the run did not complete (VRAM: 5.7 GiB free, 2.66 GB taken by the pool) | — |

Reading: doubling the slots (13 → 27) multiplied decode by about 3.2 on this card, so decode is bound by
expert misses. Halving the bytes of an expert (Q4_K → ~2-bit) would double the slots at the same VRAM,
the same effect, **at a quality cost not yet measured** (IQ3_XXS files exist: `ppl_iq3.txt` vs
`ppl_q4k.txt` in the session scratch, not archived). On-the-fly requantization is therefore worth a
branch only after: (1) a perplexity comparison of Q4_K and the lower format on the same text, (2) a
CPU-side requantizer cheap enough to run at load time, (3) a decision on keeping the Q4_K copy in RAM
for the misses (the RAM tier would still serve Q4_K).
