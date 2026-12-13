# llama.cpp baseline — Qwen4-35B-A3B (2026-12-09)

*[Italiano](baseline-llamacpp.it.md) · English*

## Configuration

- llama.cpp `5c28615b8` (build 13082), CUDA 13.2, `-DCMAKE_CUDA_ARCHITECTURES=86`, `../llama.cpp/build-cuda`.
- Model: **GSQ-RCO-IQ3_XXS** (split 1 14.47 GiB + Engram Q8_0 20.27 GiB, via symlink in
  `~/Models/Qwen4-35b-a3b/`). It is **not** UD-Q4_K_M: to be repeated when that quant is downloaded.
- Common to all rows: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, mmap (default), batch 1.
- `-ncmoe N` (`--n-cpu-moe`) = experts of the first N layers on CPU (41 layers, the last is MTP and is not
  used in normal decode).
- Machine: RTX 3060 Laptop 6 GB, i7-11800H, DDR4 (~19 GB/s measured), mains power, `-t 8`.

## Valid results (second pass, thermal protocol)

**Performance** profile, 180 s of cooling before every measurement, configurations alternated
(A B A B), script [`scripts/bench-llamacpp.sh`](../../scripts/bench-llamacpp.sh). CPU 41–46 °C at the start
of the measurement, ≤ 70 °C at the end. Empty context: tg128 `-r 3`; depth > 0: pp512 + tg128 after
`d` tokens, 1 repetition per run × 2 runs (average of the 2 runs).

| depth | `-ncmoe 99` (experts all on CPU) pp512 / **tg128** | `-ncmoe 31` (10 layers in VRAM) pp512 / **tg128** | `-ncmoe 34` (7 layers in VRAM) pp512 / **tg128** |
|--:|--|--|--|
| 0 | — / **30.5** (30.4, 30.7) | — / **37.4** (37.3, 37.5) | — |
| 4 096 | 422 / **30.6** | 487 / **36.2** | — |
| 32 768 | 395 / **28.4** (27.9, 28.9) | OOM | — |
| 65 536 | 386 / **26.8** (26.8, 26.9) | OOM | 426 / **30.1** (30.3, 29.9) |

With `-ncmoe 31` at 32k and beyond `cudaMalloc` fails (520 MiB compute buffer). At 64k the
largest configuration that fits in VRAM is `-ncmoe 34`.

### Reference baseline for rustico (IQ3_XXS quant, without MTP)

| | decode tok/s | prefill tok/s |
|--|--:|--:|
| empty context, best config (`-ncmoe 31`) | **37.4** | — |
| **64k, best config that fits (`-ncmoe 34`)** | **30.1** | 426 |
| 64k, experts all on CPU | 26.8 | 386 |

M4's exit criterion ("decode ≥ llama.cpp baseline @ 64k") must therefore be read, on this quant,
as **≥ 30 tok/s @ 64k**.

## Observations

- **Context:** decode drops only 12% from 0 to 64k (30.5 → 26.8, experts on CPU). The first
  pass (−52%) was skewed by throttling. llama.cpp already exploits sparse attention to a good extent.
- **Experts in VRAM:** 10 static layers (`-ncmoe 31`) give **+23%** at short context; at 64k only 7
  fit (**+12%**). A per-expert cache (APP.md §5.1) would use the same VRAM on the most frequent
  experts instead of on whole layers.
- **Thermals:** same config, from 30.5 tok/s (Performance, cold CPU) to 13.6 (Balanced, 85 °C after
  ~30 min of runs). For rustico this is a real constraint: at steady state sustained decode may be well below
  the "cold" numbers. The O9 target must be understood under Performance conditions and adequate cooling.
- Prefill 380–500 tok/s with experts on CPU (streaming to GPU not tried).

## First pass (discarded: thermal throttling)

**Balanced** profile, consecutive runs without pauses. Reported only to document the thermal effect.

### Thermal sensitivity

Decode varies a lot with CPU temperature: the same configuration (`-ncmoe 99 -t 8`,
tg128) gave **26.2** tok/s cold (CPU 68 °C), **22.9** right after other runs (81 °C) and **13.6**
after ~30 minutes of consecutive benchmarks (85 °C). Hence the second pass's protocol.

#### Threads (experts all on CPU, empty context, `-r 3`)

| threads | pp512 (tok/s) | tg128 (tok/s) |
|--:|--:|--:|
| 4 | 391.1 ± 4.1 | 19.4 ± 0.4 |
| 6 | 383.6 ± 3.1 | 22.2 ± 0.7 |
| 8 | 383.6 ± 4.5 | 22.6 ± 1.0 |

#### Context depth (experts on CPU, `-t 8`, `-r 2`, consecutive runs: hot CPU)

| depth | pp512 (tok/s) | tg128 (tok/s) |
|--:|--:|--:|
| 0 (table above) | 383.6 | 22.6 |
| 4 096 | 421.5 ± 6.3 | 20.9 ± 0.7 |
| 32 768 | 366.2 ± 9.6 | 14.4 ± 0.5 |
| 65 536 | 362.7 ± 6.1 | **10.8 ± 0.3** |

The 52% drop from 0 to 64k was almost entirely thermal: with the protocol the drop is 12%.

#### Experts in VRAM (`-t 8`, empty context, tg128, `-r 3`)

After 3 minutes of cooling, configurations alternated:

| `-ncmoe` | layers with experts in VRAM | tg128 (tok/s) | CPU after the run |
|--:|--|--:|--:|
| 99 | none | 26.2 ± 0.6 | 79 °C |
| 31 | 31–40 (10 layers, incl. MTP) | **29.1 ± 0.8** | 81 °C |
| 99 | none | 22.9 ± 0.8 | 82 °C |

Previous run with hot CPU (same session, absolute values not comparable with the table
above, only the trend): 99 → 13.6, 41 → 12.9, 37 → 13.8, 34 → 14.3, 31 → 14.9.

## Commands (first pass)

```bash
B=../llama.cpp/build-cuda/bin; M=~/Modelli/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
$B/llama-bench -m $M -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0 -t 4,6,8 -p 512 -n 128 -r 3
$B/llama-bench -m $M -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0 -t 8 -p 512 -n 128 -d 4096,32768,65536 -r 2
$B/llama-bench -m $M -ngl 99 -ncmoe 99,41,37,34,31 -fa on -ctk q8_0 -ctv q8_0 -t 8 -p 0 -n 128 -r 3
```

Second pass:

```bash
scripts/bench-llamacpp.sh $M                                   # DEPTHS="0 4096 32768 65536" NCMOE="99 31"
COOLDOWN=180 DEPTHS=65536 NCMOE=34 scripts/bench-llamacpp.sh $M
```
