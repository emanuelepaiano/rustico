# 2026-12-19 — Expert matvec shape (X2, first item): verify pass −12%, decode +2%

*[Italiano](2026-12-19-expert-lanes.it.md) · English*

Arc Pro B60, OpenCL (`--sycl 2`), `Qwen4-35B-A3B-B60-Q4_K`, branch `feature/sycl-verify-rows`
(from `feature/sycl-hc-launches`). Plan `docs/piano-xenithium.md` X2.

## Finding
Profile of an 8-row verification pass on text (`bench --verify`, `RUSTICO_SYCL_PROFILE=1`): per pass 40 ms against 13 ms at one
row; the Q4_K experts (`ids_q4_k sorted`) take 15.3 ms of it (2.5 ms at one row), the Q5_K 12288×2048 4.9, download of 8 rows of
logits 2.8, `output` 2.4, `dn_delta` 2.0. Eight tokens touch ~52 distinct experts out of 64 slots, so expert bytes are read almost
once per slot: the pass is bandwidth bound there, but at only 164 GB/s (down 2048×512) and 313 GB/s (up/gate 512×2048).
The cause was the lanes-per-row rule: Q4_K / IQ4_XS use a floor of 32 lanes per row (tuned on large dense matrices), which for
the short expert rows (2 blocks in the down) leaves most lanes idle.

## Change
Expert-indexed forms (`MV_IDS` and `MV_SORTED`) use a floor of 8 lanes per row for every type; dense matvec unchanged. Both
expert forms keep the same shape rule, so a slot gets the same bits alone and in a batch.

## Results (same binary, `RS_LPR`/`RS_NW` override during the sweep; µs per call at k=8, sorted)
| lanes × sub-groups | up/gate 512×2048 | down 2048×512 |
|--|--:|--:|
| 32×1 (before) | 99.3 | 188.3 |
| 4×1 | 87.5 | 89.3 |
| 8×1 (chosen) | 78.9 | 96.3 |
| 16×1 | 92.5 | 134.3 |
| 32×2 | 128.3 | 297.2 |

| | before | after |
|--|--:|--:|
| decode tok/s (`--tg 256`) | 71.0–71.5 | 72.5, 72.8 |
| verify k=2 / 3 / 4 / 8 / 12 ms | 19.9 / 22.9 / 30.9* / 42.7 / 65.1 | 17.4 / 20.9 / 24.2 / 37.6 / 52.9 |

(*k=4 from an earlier run on the same text.) Ratio to one row at k=8: 3.01× → 2.76×. Greedy `run` text with `--spec ngram`
equals the plain run (md5 `cdbb77b3…`); `cargo test -p rustico-sycl` and `clippy -D warnings` pass.

## What is left in the 8-row pass (per pass, ms)
experts 15 → ~10 now, Q5_K 12288×2048 4.9 (106 GB/s at 8 rows: the dense matvec does 8 tokens per work-group), logits download 2.8
(8 × 1 MB over Thunderbolt: a device-side argmax for greedy would remove it), `output` 2.4, `dn_delta` 2.0.
