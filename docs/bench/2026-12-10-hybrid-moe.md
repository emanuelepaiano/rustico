# 2026-12-10 — First run of the whole model with the hybrid MoE

*[Italiano](2026-12-10-hybrid-moe.it.md) · English*

Command (same machine, hot CPU ~85–95 °C, Balanced profile):

```bash
rustico run --model …/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    -p "Write a short story about a robot learning to paint." --chat -n 200 --temp 0 \
    --cpu-threads 8 --ctx 4096 --expert-stats stats.bin
```

Plan: budget 5.8 GiB, f32 KV at 4096 tokens → **65 slots per layer** (2944 MiB, 25.5% of the
experts' bytes); VRAM pool full at 5.14 GB after warm-up.

| run | warm-up | hit rate (bytes) | uploads | prompt | decode |
|---|---|---:|---:|---:|---:|
| 1 ("The capital of France is", 48 tokens) | none | 56.6% | 1546 (1734 MiB) | 11.9 tok/s | 15.2 tok/s |
| 2 (story, 200 tokens) | 2260 experts from run 1's statistics | 78.7% | 1911 | 19.1 tok/s | 17.3 tok/s |
| 3 (same prompt) | 2600 experts | **87.5%** | 535 | 40.4 tok/s | **18.8 tok/s** |

Output correct and coherent (greedy).

## Where the time goes (run 3, `CudaBackend::moe_profile` counters, ~53 ms per token)

| part | total s | ms/token |
|---|---:|---:|
| waiting for the router logits (all the GPU work queued before: attention, DeltaNet, cached experts, …) | 3.90 | ~19 |
| missed experts on CPU (8 threads) | 1.62 | ~8 |
| rest of `moe_ffn` on the host (pageable upload of ids/weights, download of x, allocations, upload into cache) | 1.98 | ~10 |
| outside `moe_ffn` (kernel launches of the other blocks, lm_head, sampling) | — | ~16 |

## Conclusions

- The hybrid path works on the whole model in ≤ 6 GB; the cache with persisted statistics
  reaches an 87.5% byte hit rate (the `expert-access.md` simulation: 78–84%).
- The bottleneck is now the **unoptimized GPU decode** (f32 matvec without mmvq, one pool scratch
  and one `Vec` per op, router sync) and host overhead: these are the M4 items "Full-bandwidth GPU
  matvec" and "CUDA graphs / sync < 30 µs". The CPU (8 ms) weighs less than half.
