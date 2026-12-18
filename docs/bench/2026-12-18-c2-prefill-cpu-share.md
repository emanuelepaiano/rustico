# 2026-12-18 — C2: the CPU computes the uncached experts few prompt tokens use (RTX 3060 Laptop 6 GB)

*[Italiano](2026-12-18-c2-prefill-cpu-share.it.md) · English*

Item C2 of `docs/piano-cuda.md`. Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, `rustico bench --pp N --tg 0 --depth 0 --batch N
--ctx 4096`, A/B with `--no-prefill-cpu-share`, two alternating repetitions. GPU 63 °C at the end, CPU governor
`powersave` (D-029): read the ratios.

## Change

In a prefill batch, every uncached expert of a layer used to be uploaded (~1.13 MiB at ~7 GB/s, 170 µs), even
when one or two tokens use it (the CPU does a pair in ~60 µs). Now `CudaBackend::moe_ffn` sorts the uncached
experts by number of users and gives the first `k` to the CPU, while the GPU gets the others uploaded
(`prefill_cpu_split`: `k` minimises the later of the two sides, with the start-up calibration — CPU seconds per
pair, upload seconds per byte). The CPU outputs join the GPU's in `eo`, as in decode. Only for batches ≤ 768
tokens (`PREFILL_CPU_SHARE_MAX_TOKENS`). `--no-prefill-cpu-share` turns it off.

## Results (pp tok/s, two repetitions)

| batch = pp | with | without | |
|--:|--:|--:|--:|
| 128 | 128.9 / 116.3 | 85.7 / 86.3 | +43% |
| 256 | 186.9 / 187.4 | 144.3 / 146.3 | +29% |
| 512 | 257.0 / 262.4 | 242.4 / 244.0 | +7% |
| 768 | 327.8 / 316.1 | 320.8 / 313.2 | +1% |
| 1024 | 358.1 / 349.2 | 381.1 / 361.0 | −3% |
| 2048 | 440.1 / 432.6 | 546.8 / 558.9 | −21% |

Above ~1000 tokens the experts have many users, the CPU split is small, and the host copy of the batch
(`x` download and quantization, per layer) costs more than it saves: hence the 768 cap. With the bigger idle
prefill pieces of C1 (4096) the share is off; it matters for prompts that fit in one piece below 768 tokens and
for pieces of `--batch` 512 while others are decoding.

## Checks

- Unit test `split_tests::the_cpu_takes_the_experts_few_tokens_use`; `cargo test --release -p rustico-cuda` green;
  clippy `-D warnings` clean.
- Golden CUDA, whole prompts in one batch (`RUSTICO_GOLDEN_BATCH=1`, new `RUSTICO_PREFILL_CPU_SHARE=1` in
  `golden_full.rs`): top-1 vs llama.cpp CPU **459/491 (93.5%)** with the share against 460/491 (93.7%) without;
  KL mean 1.96e-2 against 2.11e-2; the test took 11.3 s against 15.1 s.
- The CPU and GPU round differently: the last bits of the shared experts change (as in decode). A greedy server
  request on a 459-token prompt diverged from the first token between the two settings (flat distribution,
  open-ended summary prompt); the golden numbers above are the correctness evidence.

## Not done

- The split uses the start-up calibration, not online times per layer (Strata's `auto` measures both sides).
- Repeat with the `performance` governor and a cool GPU.
