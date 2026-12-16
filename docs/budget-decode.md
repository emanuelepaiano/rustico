# Decode budget with real measurements (2026-12-09)

*[Italiano](budget-decode.it.md) · English*

Recomputation of the estimation model in APP.md §10 with the M0 measurements:
`docs/bench/hw.md` (RAM ~19 GB/s, VRAM 314 GB/s), `docs/bench/baseline-llamacpp.md` (llama.cpp,
thermal protocol, Performance profile) and the real weights from `docs/model-qwen4-35b-a3b-tensors.md`.

## 1. Weights read per token (local quant GSQ-RCO-IQ3_XXS, layers 0–39)

| Part | MB/token | Where |
|------|---------:|-------|
| Routed experts (8 of 256 per layer) | **378** | RAM (CPU) or VRAM cache |
| Everything else (attention, DeltaNet, indexer, shared, router, hyper-conn., `lm_head`) | **1 914** | VRAM |
| Routed experts, layers 31–39 | 92.6 (24%) | |
| Routed experts, layers 34–39 | 62.0 (16%) | |
| MTP layer (`blk.40`, unused without speculative) | 487 | — |

`token_embd` (a single-row lookup) and the Engram table (16 rows of 136 B) are negligible.

## 2. Calibration on llama.cpp

Model: `t = G + E · W_cpu + ctx(d)`, with `W_cpu` = MB of experts computed on the CPU per token.

| llama.cpp measurement | ms/token |
|-----------------------|---------:|
| all experts on CPU, @0 | 32.8 |
| 10 layers in VRAM (`-ncmoe 31`), @0 | 26.7 |
| all experts on CPU, @64k | 37.3 |
| 7 layers in VRAM (`-ncmoe 34`), @64k | 33.2 |

From the first two rows (difference = 92.6 MB moved to the GPU):

- **E = 0.0685 ms/MB → effective CPU expert bandwidth ≈ 14.6 GB/s** (77% of the measured 19 GB/s).
- Experts on CPU = 378 × 0.0685 = **25.9 ms (79% of the token)**; remainder G ≈ 6.9 ms
  (just reading 1.9 GB at 314 GB/s takes 6.1 ms → overhead/sync ≈ 0.8 ms).
- Context cost at 64k in llama.cpp: **ctx(64k) ≈ 4.5 ms**.

**Check:** the model predicts 33.26 ms for `-ncmoe 34 @64k`; measured **33.22 ms** (0.1% error).

## 3. Projection for rustico @ 64k

```
t = G + ctx + sync + W_experts · (1 − hit) / BW_cpu
```

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| G | 6.1 ms | 1.9 GB at 314 GB/s (same weights as llama.cpp) |
| ctx(64k) | 1.0 ms | true sparse attention: ~21 MB of KV (2048 tokens × 10 layers, q8_0) + ~40 MB of indexer keys; llama.cpp pays 4.5 ms |
| sync | 1.2 ms | 40 layers × 30 µs (M4 target) |
| BW_cpu | 15–17 GB/s | llama.cpp gets 14.6; M4 target ≥ 80% of 19 GB/s = 15.2; 17 with hugepages and tuned threads |
| VRAM for the expert cache | ~2.3 GB | 5.8 GB − weights 1.9 − KV 64k q8_0 0.65 − CUDA context 0.35 − workspace 0.3 − margin 0.3 |
| hit (IQ3_XXS) | 25–35% | 2.3 GB = 20% of the experts' bytes; per-expert LFU > static layer blocks (to be measured: M0 item "access distribution") |
| hit (UD-Q4_K_M) | 20–28% | same VRAM = ~12% of the bytes (experts ~1.6× heavier) |

### Result (decode @ 64k, without speculative)

| Quant | W_experts | hit | BW_cpu 15 | BW_cpu 16 | BW_cpu 17 |
|-------|----------:|----:|----:|----:|----:|
| IQ3_XXS (local) | 378 MB | 25% | 36.7 | 38.4 | 40.0 |
| IQ3_XXS (local) | 378 MB | 35% | 40.5 | 42.2 | **43.9** |
| UD-Q4_K_M | ~610 MB (APP.md estimate) | 20% | 24.5 | 25.8 | 27.0 |
| UD-Q4_K_M | ~610 MB | 28% | 26.6 | 28.0 | **29.3** |

Values in tok/s. llama.cpp baseline on the same IQ3_XXS quant: **30.1 @64k**.

### Weight of each lever (IQ3_XXS, midpoint hit 30%, BW 16 → 24.8 ms, 40.3 tok/s)

| Lever | Gain | Notes |
|-------|-----:|-------|
| Frequency-based expert cache (2.3 GB) vs none | −7.1 ms | the biggest lever |
| True sparse attention vs llama.cpp | −3.5 ms | |
| More efficient CPU kernels (14.6 → 16 GB/s) | −1.6 ms | |
| Hugepages / tuning (16 → 17 GB/s) | −1.0 ms | |

## 4. Conclusions

1. Decode is **RAM-bandwidth bound** (79% of the time in llama.cpp). The model in APP.md §10
   assumed 30–35 GB/s effective: it is **~15**. This halves the APP.md ceilings (43–52 tok/s).
2. **Local quant IQ3_XXS:** rustico can reach **~37–44 tok/s @ 64k without speculative**,
   i.e. +25–45% over llama.cpp. O9 (≥ 40) is reachable only in the upper half of the assumptions;
   with MTP (+15–30%, APP.md D-006) it becomes realistic.
3. **UD-Q4_K_M:** **~25–29 tok/s @ 64k without speculative**, ~29–37 with MTP. **O9 is not
   reachable** with this RAM and this quant; neither is the M4/M5 minimum (≥ 35 without speculative).
4. The reference for M4 should be expressed as a **ratio over llama.cpp on the same quant** (target
   ≥ +25%), not in absolute tok/s fixed before measuring.
5. The biggest uncertainty: the expert cache hit rate. It must be measured (distribution of expert
   accesses over a corpus) before fixing targets.
6. Thermals (down to −55% at steady state in Balanced) must be considered for sustained decode.

## 5. Update: measured hit rate (same day)

Measuring the access distribution (`docs/bench/expert-access.md`) gives, with 2.3 GiB of cache
and an LFU policy with decay, a byte hit rate of **78–84%** (not 25–35%), with 6–7.5 MB/token of
asynchronous PCIe upload (~1.1 ms). With this value the CPU part no longer dominates:

```
t = G (6.1) + ctx (1.0) + sync (1.2–2.5) + max(CPU, GPU cached experts)
CPU   = 378 MB × (0.16–0.22) / 16 GB/s = 3.8–5.2 ms
GPU   = 378 MB × 0.8 / 314 GB/s       ≈ 1.0 ms (in parallel with the CPU)
```

| Quant | hit (2.3 GiB) | t (ms) | theoretical ceiling (tok/s) |
|-------|--------------:|-------:|----------------------------:|
| GSQ-RCO-IQ3_XXS | 78–84% | 12.1–14.8 | **68–83** |
| UD-Q4_K_M (estimate: 2.3 GiB ≈ 12.6% of bytes → hit ~66–74%) | 66–74% | 18.2–22.6 | **44–55** |

Consequences:
- The theoretical ceiling rises far above O9; the margins are now needed to cover real inefficiencies
  (synchronizations, kernels, thermals) that the model does not see. **O9 (40 tok/s) is reachable even
  without speculative** if the LFU cache works as in simulation.
- **The bottleneck becomes the GPU**: the fixed weights (1.9 GB, partly BF16 in this quant)
  take ~6 ms, about half of the token. Efficient GPU matvec kernels and CUDA graphs become a priority.
- The per-layer CPU↔GPU synchronizations (40 per token) weigh as much as the CPU part: the M4 target
  of < 30 µs per layer matters.
- **UD-Q4_K_M** too would come in above 40 tok/s (a less certain estimate): the rationale of D-013 must be
  re-evaluated.

## 6. Re-evaluating D-013 with the real UD-Q4_K_M data

From the UD-Q4_K_M header (`docs/model-qwen4-35b-a3b.md`, "Comparison" section): experts 630 MB/token,
VRAM weights 2.56 GB (G = 8.2 ms), expert cache ~1.6 GiB = 8.7% of bytes. The same fraction of
bytes in GSQ-RCO (~1.0 GiB) gives 57–66% hit in simulation with LFU-decay.

| Quant | G (ms) | hit | CPU (ms) | t (ms) | theoretical ceiling @64k (tok/s) |
|-------|-------:|----:|---------:|-------:|---------------------------------:|
| GSQ-RCO-IQ3_XXS | 6.1 | 78–84% | 3.8–5.2 | 12.1–14.8 | **68–83** |
| UD-Q4_K_M | 8.2 | 57–66% | 13.4–16.9 | 23.7–28.6 | **35–42** |

(ctx 1.0 ms, sync 1.2–2.5 ms, BW_cpu 16 GB/s.)

- UD-Q4_K_M has experts at ~5.0 bpw against ~3.0 for GSQ-RCO: quality almost certainly better, but
  it costs twice the time per token. Its theoretical ceiling is only around O9: with real
  inefficiencies (a typical factor of 1.3–1.5) it would stay below 40 tok/s without speculative.
- GSQ-RCO has a margin of ~1.7–2× over O9.
- **Outcome:** D-013 confirmed for speed (O9 on GSQ-RCO). UD-Q4_K_M remains the "quality" quant
  with a relative target (≥ +25% over llama.cpp on the same quant). The final choice depends on
  **quality**, which has not been measured: a KL/perplexity comparison of GSQ-RCO vs UD-Q4_K_M vs Q8_0 with
  the M2 golden harness.
