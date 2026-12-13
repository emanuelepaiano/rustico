# Hardware measurements — reference machine

*[Italiano](hw.it.md) · English*

Date: 2026-12-09 · Commit: (no commit yet) · Tool: `rustico hw` (crates/rustico-cli)

## System
| Item | Value |
|------|-------|
| Machine | MSI GS66 Stealth 11UE |
| OS | Pop!_OS 24.04, kernel 7.2.15 |
| CPU | Intel i7-11800H (Tiger Lake-H), 8 cores / 16 threads, AVX2 + **AVX-512** (F/BW/CD/DQ/VL/IFMA/VBMI) |
| RAM | DDR4, 2 modules, 3200 MT/s nominal, **2933 MT/s configured**, MemTotal 38.9 GiB (probably 32 + 8 GB) |
| GPU | RTX 3060 Laptop (GA106M), 6 GB (5.67 GiB visible, 5.55 free), driver 595.104.02 |
| GPU PCIe | CPU root port, Gen4 x16 max (Gen1 at idle, Gen4 under load) |
| IOMMU | active, GPU domain `DMA-FQ` (translation) |
| Disk | Micron 3400 NVMe 1 TB (771 GB free) + Samsung PM9B1 256 GB |
| Power profile | Balanced, governor `powersave` |

## RAM read bandwidth (4 GiB buffer, best of 5)

| threads | 4 KiB pages (GB/s) | THP (GB/s) |
|---:|---:|---:|
| 1 | 19.5 | 19.4 |
| 2 | 21.3 | 20.1 |
| 4 | 20.1 | 18.1 |
| 6 | 20.1 | 18.7 |
| 8 | 19.3 | 18.0 |
| 16 | 18.1 | 17.0 |

Saturates at **1–2 threads** at ~20 GB/s: typical of a **single channel** of DDR4-2933 (23.5 GB/s theoretical).

## Per-slice scan (24 GiB, 8 threads, `rustico hw --scan-gib 24`)

| slice | GB/s |
|---|---:|
| 0 | 23.2 |
| 1–20 | 18.4–18.8 |
| **21–22** | **29.1–29.6** |
| 23 | 18.7 |

Some physical zones deliver ~29 GB/s (dual channel), the rest ~18.7 GB/s (single channel).
**Conclusion: asymmetric DIMM configuration (Intel Flex Memory)** — only 2 × (the smaller module)
is interleaved in dual channel; the free memory is mostly in the single-channel zone.
To be confirmed with `sudo dmidecode -t memory | grep -E "Size|Locator"`.

## GPU (2048 MiB transfers, best of 12)

| transfer | GB/s |
|---|---:|
| H2D pinned | 6.3 |
| D2H pinned | 6.1 |
| H2D pageable | 6.0 |
| D2D copy (read+write) | 314 |

- VRAM: 314 GB/s effective out of 336 theoretical → ok.
- **PCIe: 6.3 GB/s, ~25% of Gen4 x16** (~24 GB/s expected) even though the link is Gen4 x16 during
  the test. Pinned ≈ pageable suggests a host-side bottleneck.
  Hypotheses to verify: IOMMU in translation mode (`DMA-FQ`), power management.

## Impact on the estimates (APP.md §10)

| Scenario | Effective RAM BW | CPU part/token | Decode ceiling @ 64k | Realistic without spec. | With MTP |
|---|---|---|---|---|---|
| Current state (flex, 2933) | ~19 GB/s | 19–22 ms | 32–37 tok/s | 26–32 | 30–40 |
| 2 identical modules, 2933 | ~29 GB/s | 12–14 ms | 43–48 tok/s | 36–42 | 42–52 |
| 2 × 32 GB identical, 3200 | ~32 GB/s | 11–13 ms | 45–50 tok/s | 38–44 | 45–55 |

PCIe at 6.3 GB/s: streaming experts in prefill costs ~80 ms per layer
(256 experts × ~1.9 MB) → ~3.2 s per full pass → prefill ceiling ~600–650 tok/s with 2048 chunks.
Decode is not affected: cold experts are computed on the CPU (D-002 confirmed).
