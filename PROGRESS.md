# PROGRESS.md — Stato di avanzamento di `rustico`

## Stato corrente

| Campo | Valore |
|-------|--------|
| Milestone attiva | **M0 — Setup, ricognizione e baseline** (in corso) |
| Prossima voce | Installare CUDA Toolkit (utente, sudo); confermare config RAM; scaricare GGUF |
| Build | ✅ workspace compila (`cargo build --release`, clippy -D warnings ok) |
| Test | n/d |
| Ultimo benchmark | `docs/bench/hw.md` (2026-12-09): RAM ~19 GB/s, PCIe 6.3 GB/s, VRAM 314 GB/s |

### Avanzamento milestone
| Milestone | Stato |
|-----------|-------|
| M0 Setup e baseline | 🔄 in corso |
| M1 GGUF + tokenizer | — |
| M2 CPU reference | — |
| M3 CUDA base | — |
| M4 MoE offload | — |
| M5 Engine, API, long ctx | — |
| M6 Cache RAM/disco | — |
| M7 Speculative (n-gram, MTP) | — |
| M8 Dashboard | — |
| M9 Router | — |
| M10 Docker e release | — |
| M11 Multi-backend prep | — |

---

## Log sessioni
<!-- Voce più recente in cima. Formato:
### AAAA-MM-GG — Mx: titolo
- Fatto: …
- File: …
- Test/bench: …
- Problemi: …
- Prossimo passo: …
-->

### 2026-12-09 — M0: setup e misure hardware
- Fatto: `git init` + `.gitignore`; Rust 1.100.1 via rustup; workspace Cargo con 13 crate
  (APP.md §4.1); `rustico hw` (banda RAM per thread e per slice, PCIe e VRAM via `cudarc` con
  dynamic loading, senza CUDA Toolkit).
- File: `Cargo.toml`, `crates/*/`, `crates/rustico-cpu/src/hwbench.rs`,
  `crates/rustico-cuda/src/{lib,hwbench}.rs`, `crates/rustico-cli/src/main.rs`, `docs/bench/hw.md`.
- Test/bench: fmt, clippy -D warnings, test ok (nessun test reale ancora). Misure in `docs/bench/hw.md`:
  - RAM **~19 GB/s** (satura già a 1–2 thread); scansione: quasi tutto a 18.7 GB/s, alcune zone a 29 GB/s
    → **DIMM asimmetriche (flex mode)**, la RAM libera è in gran parte single channel.
  - PCIe **6.3 GB/s** H2D pinned (atteso ~24 GB/s su Gen4 x16); IOMMU in `DMA-FQ`.
  - VRAM 314 GB/s; CPU con AVX-512.
- Impatto: con la RAM attuale l'obiettivo O9 (40 tok/s @ 64k) **non è raggiungibile senza speculative**
  (stima 26–32 tok/s, 30–40 con MTP). Con 2 moduli uguali: 36–42 senza spec., 42–52 con MTP.
- Problemi: `nvcc` non installato (serve sudo); licenza da scegliere (provvisoria MIT OR Apache-2.0).
- Prossimo passo: CUDA Toolkit, conferma RAM con dmidecode, test PCIe con `iommu=pt`, download GGUF, build llama.cpp.

### 2026-12-09 — Nuovi obiettivi: 64k e 40 tok/s
- Fatto: obiettivo di contesto ridotto da 150k–200k a **64k in VRAM**; nuovo obiettivo O9
  **decode ≥ 40 tok/s @ 64k** su UD-Q4_K_M (UD-Q4_K_S fallback). Aggiornati APP.md (§1, §2, §3.3,
  §5.5 leve per DDR4, §6, §9, §10, §13) e MILESTONES.md (M0, M4, M5, M7).
- Hardware: RAM **DDR4 dual channel, 2933 MT/s configurati** (moduli 3200) → ~47 GB/s teorici.
- Stima: tetto 43–52 tok/s; realistico 35–42 senza speculative, 42–52 con MTP.
- Prossimo passo: M0.

### 2026-12-09 — Verifica architettura Qwen4-35B-A3B
- Fatto: letti `config.json` e model card di `Qwen/Qwen4-35B-A3B` e la pagina di `unsloth/Qwen4-35B-A3B-GGUF`.
  Aggiornati APP.md §3 (iperparametri reali), §5.1, §6, §7, §10 (modello di stima e target), §13 e MILESTONES.md.
- Novità rispetto alle ipotesi: sparse attention con indexer (budget 2048 token), Engram n-gram embedding
  da 20B parametri al layer 2, hyper-connections a 4 rami, mRoPE parziale, MTP in file GGUF separato,
  contesto nativo 1M, vision encoder separato (`mmproj`).
- Test/bench: nessuno; stime di decode solo teoriche (APP.md §10).
- Prossimo passo: M0 — toolchain, git init, workspace.

### 2026-12-09 — Pianificazione iniziale
- Fatto: analisi dei requisiti, stesura di `APP.md`, `MILESTONES.md`, `AGENTS.md`, `PROGRESS.md`, `PROMPT.md`.
- Ricognizione macchina: RTX 3060 Laptop 6 GB (driver 595.x), ~38 GB RAM, 16 thread.
  **`rustc` e `nvcc` non installati**; la cartella non è ancora un repo git.
- Test/bench: nessuno.
- Prossimo passo: M0 — installare toolchain, `git init`, creare il workspace Cargo.

---

## Decisioni
<!-- Formato: D-NNN (data) — decisione — motivazione — alternative scartate. Le decisioni grandi diventano ADR in docs/adr/. -->

- **D-001 (2026-12-09)** — Kernel CUDA propri (`.cu` compilati in `build.rs`) + `cudarc` per driver/cuBLAS,
  niente framework ML come dipendenza core. — Serve controllo totale su layout quantizzati GGUF,
  stream e memoria per l'offloading MoE. — Scartati: candle (layout/quant non allineati a ggml),
  binding a ggml (vanificherebbe lo scopo del progetto Rust).
- **D-002 (2026-12-09)** — In decode gli esperti non in cache VRAM si calcolano su **CPU**, non si
  trasferiscono via PCIe; in prefill si fa streaming su GPU. — Banda RAM ≫ banda PCIe laptop.
  Da confermare con le misure di M0 (soglie auto-calibrate).
- **D-003 (2026-12-09)** — Iperparametri del modello solo da metadata GGUF; APP.md §3 riporta i
  valori di `config.json` solo per dimensionare il design.
- **D-004 (2026-12-09)** — Quant di riferimento: **UD-Q4_K_M** (35.2 GB). Non sta nei ~32 GB di RAM
  libera → la tabella Engram (20B param) resta su disco (mmap) con cache LRU in RAM; l'implementazione
  Engram-su-disco è anticipata in M4. Fallback: UD-IQ4_XS (32 GB) o UD-Q3_K_XL (30.9 GB).
- **D-005 (2026-12-09)** — Contesti lunghi: grazie alla sparse attention (2048 token letti per layer)
  la KV può stare in RAM pinned con upload dei soli blocchi selezionati; superata da D-008 (64k in VRAM).
- **D-006 (2026-12-09)** — Target speculative ridotti (+15% medio, +30–35% su codice): con 256 esperti
  la verifica batch attiva quasi k insiemi di esperti, la parte CPU cresce quasi linearmente.
- **D-007 (2026-12-09)** — Vision (`mmproj`) fuori scope iniziale (backlog).
- **D-008 (2026-12-09)** — Obiettivo contesto **64k** con KV tutta in VRAM (q8_0), invece di 150k–200k:
  libera ~1 GB per la cache esperti, necessario per l'obiettivo di decode. KV in RAM per > 64k diventa opzionale.
- **D-009 (2026-12-09)** — Obiettivo **decode ≥ 40 tok/s @ 64k** (con MTP; ≥ 35 senza) su UD-Q4_K_M,
  DDR4-2933. Il target va riconfermato con le misure di M0.
- **D-010 (2026-12-09)** — Misure hardware: la banda RAM effettiva (~19 GB/s, DIMM asimmetriche) rende
  O9 dipendente da MTP o da un upgrade a 2 moduli uguali. O9 resta l'obiettivo; il minimo senza
  speculative scende a ~28 tok/s finché la RAM resta questa. D-002 confermata (PCIe 6.3 GB/s ≪ RAM).

---

## Problemi noti / domande aperte
- [x] Architettura Qwen4-35B-A3B confermata da `config.json` (vedi APP.md §3).
- [ ] Dettagli implementativi di Engram, hyper-connections e indexer: ricavarli da transformers / llama.cpp `qwen4exp`.
- [ ] La model card dice "MTP integrato in ogni quant", ma il repo ha anche file `mtp-*` separati: verificare con il dump dei tensori.
- [ ] Quale tipo quant usa la tabella Engram nel file UD-Q4_K_M (determina spazio disco e dimensione delle righe).
- [x] RAM: DDR4 2933 MT/s (moduli 3200), 2 moduli **probabilmente asimmetrici** (banda misurata ~19 GB/s). Confermare taglie con dmidecode; valutare 2 moduli uguali (es. 2×32 GB).
- [ ] PCIe a 6.3 GB/s invece di ~24: verificare IOMMU (`iommu=pt`) e profilo energetico.
- [x] Disco: Micron 3400 NVMe 1 TB, 771 GB liberi.
- [ ] Misurare banda PCIe reale del laptop (determina le soglie CPU vs upload).
- [ ] Verificare quale versione di CUDA Toolkit è compatibile con il driver 595.x e con `cudarc`.
- [ ] Licenza del progetto da scegliere (MIT / Apache-2.0).
