# Misure hardware — macchina di riferimento

*Italiano · [English](hw.md)*

Data: 2026-12-09 · Commit: (nessun commit ancora) · Strumento: `rustico hw` (crates/rustico-cli)

## Sistema
| Voce | Valore |
|------|--------|
| Macchina | MSI GS66 Stealth 11UE |
| OS | Pop!_OS 24.04, kernel 7.2.15 |
| CPU | Intel i7-11800H (Tiger Lake-H), 8 core / 16 thread, AVX2 + **AVX-512** (F/BW/CD/DQ/VL/IFMA/VBMI) |
| RAM | DDR4, 2 moduli, 3200 MT/s nominali, **2933 MT/s configurati**, MemTotal 38.9 GiB (probabile 32 + 8 GB) |
| GPU | RTX 3060 Laptop (GA106M), 6 GB (5.67 GiB visibili, 5.55 liberi), driver 595.104.02 |
| PCIe GPU | root port CPU, Gen4 x16 max (Gen1 a riposo, Gen4 sotto carico) |
| IOMMU | attivo, dominio GPU `DMA-FQ` (traduzione) |
| Disco | Micron 3400 NVMe 1 TB (771 GB liberi) + Samsung PM9B1 256 GB |
| Profilo energetico | Balanced, governor `powersave` |

## Banda RAM in lettura (buffer 4 GiB, migliore di 5)

| thread | pagine 4 KiB (GB/s) | THP (GB/s) |
|---:|---:|---:|
| 1 | 19.5 | 19.4 |
| 2 | 21.3 | 20.1 |
| 4 | 20.1 | 18.1 |
| 6 | 20.1 | 18.7 |
| 8 | 19.3 | 18.0 |
| 16 | 18.1 | 17.0 |

Satura con **1–2 thread** a ~20 GB/s: tipico di un **singolo canale** DDR4-2933 (23.5 GB/s teorici).

## Scansione per slice (24 GiB, 8 thread, `rustico hw --scan-gib 24`)

| slice | GB/s |
|---|---:|
| 0 | 23.2 |
| 1–20 | 18.4–18.8 |
| **21–22** | **29.1–29.6** |
| 23 | 18.7 |

Alcune zone fisiche rendono ~29 GB/s (dual channel), il resto ~18.7 GB/s (single channel).
**Conclusione: configurazione DIMM asimmetrica (Intel Flex Memory)** — solo 2 × (modulo più piccolo)
è interlacciato in dual channel; la memoria libera è soprattutto nella zona single channel.
Da confermare con `sudo dmidecode -t memory | grep -E "Size|Locator"`.

## GPU (trasferimenti 2048 MiB, migliore di 12)

| trasferimento | GB/s |
|---|---:|
| H2D pinned | 6.3 |
| D2H pinned | 6.1 |
| H2D pageable | 6.0 |
| D2D copia (lettura+scrittura) | 314 |

- VRAM: 314 GB/s effettivi su 336 teorici → ok.
- **PCIe: 6.3 GB/s, ~25% di Gen4 x16** (atteso ~24 GB/s) nonostante il link sia Gen4 x16 durante
  il test. Pinned ≈ pageable suggerisce un collo di bottiglia lato host.
  Ipotesi da verificare: IOMMU in modalità traduzione (`DMA-FQ`), gestione energetica.

## Impatto sulle stime (APP.md §10)

| Scenario | BW RAM eff. | Parte CPU/token | Tetto decode @ 64k | Realistico senza spec. | Con MTP |
|---|---:|---:|---:|---:|---:|
| Stato attuale (flex, 2933) | ~19 GB/s | 19–22 ms | 32–37 tok/s | 26–32 | 30–40 |
| 2 moduli uguali, 2933 | ~29 GB/s | 12–14 ms | 43–48 tok/s | 36–42 | 42–52 |
| 2 × 32 GB uguali, 3200 | ~32 GB/s | 11–13 ms | 45–50 tok/s | 38–44 | 45–55 |

PCIe a 6.3 GB/s: lo streaming degli esperti in prefill costa ~80 ms per layer
(256 esperti × ~1.9 MB) → ~3.2 s per passata completa → tetto prefill ~600–650 tok/s con chunk da 2048.
Il decode non ne risente: gli esperti cold sono calcolati su CPU (D-002 confermata).
