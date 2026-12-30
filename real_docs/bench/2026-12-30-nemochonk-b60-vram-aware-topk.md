# NemoChonk-95B-A7B on Intel Arc Pro B60 — VRAM-Aware Adaptive Top-K Benchmark

- **Date**: 2026-12-30
- **Hardware**: Intel Arc Pro B60 (24 GiB VRAM, `--sycl 0`), Intel Core i7-11800H (8 physical cores / 16 threads, AVX-512 VNNI), ~38 GiB DDR4 RAM
- **Model**: `NemoChonk-Nano-95B-A7B-balanced.gguf` (19.2 GiB experts in VRAM, 25.4 GiB in RAM, KV `Q8_0/Q8_0`)
- **Command**: `./target/release/rustico run --model ... --sycl 0 --ctx 2048 --chat --temp 0 -n 64 --adaptive-topk --prompt "Write a short technical summary of how Mixture of Experts routing works in modern LLMs."`

## Results (`tg64`, `temp=0`)

| Configuration | Prefill (32 tok) | Decode (`tg64`) | Experts on GPU | Swaps | `host+enq` (ms/call) | Output (64 tok) |
|---|---:|---:|---:|---:|---:|---|
| Baseline (10 experts, no adaptive top-k) | 20.67 tok/s | 21.56 tok/s | 64.8% | — | — | Ref |
| Blind `--adaptive-topk` (`min=5, mass=0.87`) | 42.81–89.12 tok/s | 31.10–39.09 tok/s | 66.1–67.1% | 49–52 | 18.63–31.05 | Identical |
| **VRAM-aware `--adaptive-topk` (`min=5, mass=0.87`)** | **72.96 tok/s** | **40.11 tok/s** | **78.1%** | **35** | **16.46** | **Bit-identical** |

## How VRAM-Aware Adaptive Top-K Works
When a MoE layer has both resident (VRAM) and offloaded (RAM) experts among the router's top-K:
1. Every **resident (VRAM)** expert in top-K is kept for free (the GPU runs them in parallel behind CPU host experts), contributing its full routing mass first.
2. **Host (RAM)** experts are added in descending weight order only until both `min_k` total experts and `cum_mass` router mass are reached.
3. On full-VRAM setups (where all selected experts are resident), it falls back to standard weight-ordered pruning.

This simultaneously **increases GPU utilization (66% → 78%)**, **cuts CPU host-expert work (`host+enq` → 16.46 ms/call)**, **reduces PCIe swaps (52 → 35)**, and **preserves bit-identical greedy output** while breaking **40 tok/s** on a 95B model on a single 24 GB GPU.

## Long-Context Allocation Scaling (2K to 400K, KV `Q8_0/Q8_0`, `--adaptive-topk`)

| Context (`--ctx`) | Experts VRAM | Experts RAM | Prefill (32 tok) | Decode (`tg64`) | Experts on GPU | Swaps | `host+enq` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` (2K) | 19.2 GiB | 25.4 GiB | 72.96 tok/s | **40.11 tok/s** | 78.1% | 35 | 16.46 ms |
| `90112` (90K) | 18.7 GiB | 25.9 GiB | 85.25 tok/s | **41.53 tok/s** | 77.2% | 32 | 15.94 ms |
| `131072` (128K) | 18.4 GiB | 26.2 GiB | 62.69 tok/s | **40.51 tok/s** | 77.4% | 28 | 18.14 ms |
| `153600` (150K) | 18.3 GiB | 26.3 GiB | 71.74 tok/s | **40.76 tok/s** | 77.6% | 25 | 17.15 ms |
| `204800` (200K) | 18.0 GiB | 26.6 GiB | 83.81 tok/s | **40.47 tok/s** | 77.9% | 21 | 17.01 ms |
| `256000` (250K) | 17.7 GiB | 26.9 GiB | 45.55 tok/s | **39.03 tok/s** | 78.0% | 17 | 21.16 ms |
| `307200` (300K) | 17.4 GiB | 27.2 GiB | 51.58 tok/s | 28.52 tok/s | 77.6% | 17 | 30.29 ms |
| `409600` (400K) | 16.8 GiB | 27.8 GiB | 48.26 tok/s | 26.19 tok/s | 76.9% | 17 | 33.06 ms |

### Sweet-Spot Recommendations (Intel Arc Pro B60 24 GiB + 38 GiB RAM)
- **With Vision (`--mmproj NemoChonk-Nano-95B-A7B-mmproj.gguf`, 3.34 GB CPU)**: `--ctx 204800` (200K) → **40.47 tok/s**, 18.0 GiB experts in VRAM, 26.6 GiB experts + 3.34 GB vision in RAM (~8 GiB free).
- **Text-only max speed**: `--ctx 256000` (250K) → **39.03 tok/s** (17.7 GiB VRAM / 26.9 GiB RAM).
- **Extreme context**: `--ctx 307200` (300K) / `--ctx 409600` (400K) run cleanly without OOM at **26–28.5 tok/s**.

