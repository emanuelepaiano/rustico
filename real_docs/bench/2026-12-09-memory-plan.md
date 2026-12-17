# 2026-12-09 — Memory plan (`rustico inspect --vram-budget`)

*[Italiano](2026-12-09-memory-plan.it.md) · English*

Command:

```bash
rustico inspect --model ~/Models/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --vram-budget 5.8G --ctx 65536 --cache-type-k q8_0 --cache-type-v q8_0
```

## Validation against measured VRAM

`rustico-cuda/tests/golden_gpu.rs::plan_matches_measured_vram` compares the plan with the CUDA pool
on the model truncated to 4 layers (all weights loaded, batch up to 40 with all logits):

| part | measured | predicted |
|---|---:|---:|
| loaded weights | 2470.2 MiB | 2470.1 MiB |
| dynamic peak (KV, states, workspace, op scratch) | 58.8 MiB | 64.6 MiB (with the pool's 10% reserve) |

Before rounding every buffer like the pool does, the plan underestimated by 4 MiB (dynamic) and by
49 MiB (weights).

## Plan on the whole model (IQ3_XXS, 5.8 GiB, 64k, q8_0 KV as a projection)



VRAM budget 5939.2 MiB, context 65536 tokens × 1 sequence, batch 512, KV Q8_0/Q8_0.

Note: today the CUDA backend keeps the KV in f32; the quantized types are a projection (M5 item "quantized KV").

| Part | Where | MiB |
|---|---|---:|
| attention / linear attention | VRAM | 1236.3 |
| lm head | VRAM | 406.0 |
| other | VRAM | 320.0 |
| shared expert | VRAM | 240.3 |
| router | VRAM | 80.0 |
| engram | VRAM | 40.2 |
| norms | VRAM | 2.5 |
| KV + indexer keys (65536 tokens) | VRAM | 760.0 |
| DeltaNet + Engram states | VRAM | 63.1 |
| activations (batch 512) | VRAM | 120.5 |
| pool reserve (10%) | VRAM | 94.4 |
| prefill SGEMM tile | VRAM | 64.0 |
| CUDA context + margin | VRAM | 650.0 |
| routed experts | RAM | 11548.0 |
| token embedding | RAM | 970.0 |
| engram | disk | 20752.4 |
| MTP (routed experts) | not loaded | 432.0 |
| MTP (attention / linear attention) | not loaded | 19.4 |
| MTP (other) | not loaded | 9.0 |
| MTP (router) | not loaded | 2.0 |
| MTP (shared expert) | not loaded | 1.7 |
| MTP (norms) | not loaded | 0.1 |
| **expert cache** | VRAM | **1861.9** |

- VRAM without the expert cache: 4077.3 MiB; RAM: 12518.0 MiB; disk: 20752.4 MiB.
- Expert cache: ~1650 experts out of 10240 (16.1% of the experts' bytes, 11548.0 MiB in total; average expert 1.13 MiB).

## Observations

- **Rounding of resident weights:** every tensor in VRAM goes through the pool, which rounds up to
  multiples of 2 MiB.
  - "attention / linear attention" is 998 MiB of data and occupies 1236 MiB; "other" 171 → 320;
    "shared expert" 128 → 240.
  - In total ~0.5 GiB taken away from the expert cache.
  - Remedy: a single arena for the resident weights (next M4 item). With the arena the cache
    would go from ~1.86 GiB to ~2.3 GiB, the value in `docs/budget-decode.md`.
- **Raw indexer keys:** the CUDA backend used to keep one per position (320 MiB at 64k,
  useless). It now keeps only the incomplete block (≤ kpool keys), so the KV at 64k q8_0 drops
  from 1080 to 760 MiB.
- **f32 KV:** with today's f32 KV, 64k does not fit in 5.8 GiB (2640 MiB of KV). The plan
  flags it with an error listing the largest parts.
