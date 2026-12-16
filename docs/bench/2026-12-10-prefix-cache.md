# L1 prefix cache (RAM) — `scripts/prefix_cache_check.py`

*[Italiano](2026-12-10-prefix-cache.it.md) · English*

`rustico serve --ctx 16384 [--prefix-cache-ram 2G --prefix-block 1024]`, GSQ-RCO-IQ3_XXS, RTX 3060
6 GB, 1 slot. Common prefix of ~7100 tokens, three different tails (greedy, 24 tokens generated).

| Request | Without cache | With cache | Tokens from cache |
|---------|---------------|------------|-------------------|
| 0 (new prefix)         | 25.56 s | 23.65 s | 0 |
| 1 (same prefix, other tail) | 23.00 s | **3.99 s** | 6144 |
| 2 (same prompt as 0)  | 21.58 s | **3.43 s** | 6144 |

TTFT ~5.8× lower on the reused prefix (6 blocks of 1024 out of 7098 tokens).

Correctness: requests 0 and 1 give the same text with and without the cache. Request 2 with the cache gives the
same text as 0 (as it must); **without** the cache, 2 differs from 0 even with an identical prompt:
the base path is not bit-for-bit deterministic (experts on GPU or on CPU depending on the
dynamic cache, sums in a different order), so exact text comparison only holds
as long as greedy does not hit a near-tie. It is not an effect of the cache.
Deterministic test: `prefix_cache_serves_shared_blocks` (fake model) and
`rewind_matches_fresh_sequence` (bit-exact export/import at backend level).

## Disk (L2) and slots, same machine

`--prefix-cache-ram 2G --kv-disk-cache DIR --kv-disk-zstd` (6 blocks = 449.8 MiB on disk):

| Scenario | Request 0 | Tokens from cache |
|----------|-----------|-------------------|
| First start (empty cache)          | 26.9 s | 0 |
| After restart (RAM empty, disk ok) | 7.0 s  | 6144 (read from disk) |

Slots (`--slot-save-path`), 2740-token prompt: save 0.51 s (99.5 MB), restore 0.31 s;
the request that continues the restored sequence: 1.04 s instead of 11.65 s (2740 tokens from the
cache), text identical to evaluation from scratch.

Capture overhead (checkpoint + export per block): first request 23.7 s → 25.6–26.9 s.
