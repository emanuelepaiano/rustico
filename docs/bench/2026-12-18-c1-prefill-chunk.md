# 2026-12-18 — C1: bigger prefill pieces on CUDA (RTX 3060 Laptop 6 GB)

*[Italiano](2026-12-18-c1-prefill-chunk.it.md) · English*

Item C1 of `docs/piano-cuda.md`. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, plan: 58 expert slots per layer, KV in VRAM.
Thermal state not clean (GPU 74–85 °C, CPU governor `powersave`, D-029): read the ratios, not the absolutes.

## `rustico bench --pp N --tg 0 --depth 0 --batch B --ctx 8192|16384`

| pp | batch | pp tok/s | device used |
|--:|--:|--:|--:|
| 4096 | 512 | 250.1 | 2.64 GB |
| 4096 | 1024 | 402.5 | 2.84 GB |
| 4096 | 2048 | 531.9 | 3.21 GB |
| 4096 | 4096 | **645.1** | 3.91 GB |
| 8192 | 512 | 256.8 | 2.71 GB |
| 8192 | 4096 | 556.1 | 3.99 GB |
| 8192 | 8192 | 588.8 | 5.36 GB |

Every expert missing from the cache is uploaded once per piece whatever the piece holds, so the upload cost per
token falls with the piece. 4096 gets most of the gain (2.2–2.6×) for 1.3 GB of extra VRAM; 8192 adds little and
nearly fills the card.

## Change

- `SchedulerConfig::idle_chunk`: prompt tokens per prefill pass **while no sequence is generating**; with
  decoders around the piece stays `prefill_chunk` (`--batch`, 512) so a long prompt does not stall them (a 4096
  piece takes ~7 s).
- `rustico serve --idle-batch N` (default 4096 on CUDA, `--batch` elsewhere; falls back to `--batch` if the
  activation buffers do not fit). It also sizes the workspace. With the prefix cache on, pieces still end on its
  block boundaries (`--prefix-block`, 1024).
- The memory plan still assumes `--batch` 512 for the buffers; the extra ~1.3 GB comes from the free VRAM that
  plan leaves (measured above). `rustico inspect --batch 4096` shows what accounting for it in the plan would
  cost: expert cache 23.4% → 15.4% of the expert bytes. Not done (it would slow the decode); to do with the
  "cache lends VRAM to the prompt" idea of C1(b).

## Server, 7120-token prompt (`/v1/completions`, 1 token out)

First pair: 31.8 s (`--idle-batch 0`, cold file cache) → 23.4 s (4096). Later runs under throttling (85 °C):
4096: 22–38 s, 0: 30–75 s. Direction clear, magnitude noisy; the bench table above is the reliable measure.

## Checks

- `cargo test --release -p rustico-engine -p rustico-server -p rustico-cli` green (new test
  `idle_chunk_is_used_only_while_nothing_generates`), clippy `-D warnings` clean.
- Greedy text: a different piece size rounds differently (D-049) and a near tie can flip a token: with the same
  prompt the first request (fresh prefill) and the second (prompt checkpoint) already differed at `--idle-batch 0`.
  Golden CUDA tests not re-run in this step (they do not use `serve`).

## Not done

- C1(b): the planner choosing the piece and the cache lending slots to the prompt; C1(c) upload ring in bytes.
- Golden CUDA (`--features golden`) and a cool-start repeat.
