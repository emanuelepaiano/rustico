# Baseline llama.cpp — Qwen4-35B-A3B (2026-12-09)

*Italiano · [English](baseline-llamacpp.md)*

## Configurazione

- llama.cpp `5c28615b8` (build 13082), CUDA 13.2, `-DCMAKE_CUDA_ARCHITECTURES=86`, `../llama.cpp/build-cuda`.
- Modello: **GSQ-RCO-IQ3_XXS** (split 1 14.47 GiB + Engram Q8_0 20.27 GiB, via symlink in
  `~/Modelli/Qwen4-35b-a3b/`). **Non** è UD-Q4_K_M: da ripetere quando quel quant sarà scaricato.
- Comune a tutte le righe: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, mmap (default), batch 1.
- `-ncmoe N` (`--n-cpu-moe`) = esperti dei primi N layer su CPU (41 layer, l'ultimo è MTP e non è
  usato nel decode normale).
- Macchina: RTX 3060 Laptop 6 GB, i7-11800H, DDR4 (~19 GB/s misurati), alimentazione da rete, `-t 8`.

## Risultati validi (seconda passata, protocollo termico)

Profilo **Performance**, 180 s di raffreddamento prima di ogni misura, configurazioni alternate
(A B A B), script [`scripts/bench-llamacpp.sh`](../../scripts/bench-llamacpp.sh). CPU 41–46 °C a inizio
misura, ≤ 70 °C a fine misura. Contesto vuoto: tg128 `-r 3`; profondità > 0: pp512 + tg128 dopo
`d` token, 1 ripetizione per run × 2 run (media dei 2 run).

| profondità | `-ncmoe 99` (esperti tutti su CPU) pp512 / **tg128** | `-ncmoe 31` (10 layer in VRAM) pp512 / **tg128** | `-ncmoe 34` (7 layer in VRAM) pp512 / **tg128** |
|--:|--|--|--|
| 0 | — / **30.5** (30.4, 30.7) | — / **37.4** (37.3, 37.5) | — |
| 4 096 | 422 / **30.6** | 487 / **36.2** | — |
| 32 768 | 395 / **28.4** (27.9, 28.9) | OOM | — |
| 65 536 | 386 / **26.8** (26.8, 26.9) | OOM | 426 / **30.1** (30.3, 29.9) |

Con `-ncmoe 31` a 32k e oltre `cudaMalloc` fallisce (buffer di calcolo da 520 MiB). A 64k la
configurazione più grande che entra in VRAM è `-ncmoe 34`.

### Baseline di riferimento per rustico (quant IQ3_XXS, senza MTP)

| | decode tok/s | prefill tok/s |
|--|--:|--:|
| contesto vuoto, miglior config (`-ncmoe 31`) | **37.4** | — |
| **64k, miglior config che entra (`-ncmoe 34`)** | **30.1** | 426 |
| 64k, esperti tutti su CPU | 26.8 | 386 |

Il criterio d'uscita di M4 ("decode ≥ baseline llama.cpp @ 64k") va quindi letto, su questo quant,
come **≥ 30 tok/s @ 64k**.

## Osservazioni

- **Contesto:** il decode cala solo del 12% da 0 a 64k (30.5 → 26.8, esperti su CPU). La prima
  passata (−52%) era falsata dal throttling. llama.cpp sfrutta già in buona parte la sparse attention.
- **Esperti in VRAM:** 10 layer statici (`-ncmoe 31`) danno **+23%** a contesto corto; a 64k ne
  entrano solo 7 (**+12%**). Una cache per esperto (APP.md §5.1) userebbe la stessa VRAM su esperti
  più frequenti invece che su layer interi.
- **Termica:** stessa config, da 30.5 tok/s (Performance, CPU fredda) a 13.6 (Balanced, 85 °C dopo
  ~30 min di run). Per rustico è un vincolo reale: a regime il decode sostenuto può essere ben sotto
  i numeri "a freddo". Il target O9 va inteso in condizioni Performance e ventilazione adeguata.
- Prefill 380–500 tok/s con esperti su CPU (streaming su GPU non provato).

## Prima passata (scartata: throttling termico)

Profilo **Balanced**, run consecutivi senza pause. Riportata solo per documentare l'effetto termico.

### Sensibilità termica

Il decode varia molto con la temperatura della CPU: la stessa configurazione (`-ncmoe 99 -t 8`,
tg128) ha dato **26.2** tok/s a freddo (CPU 68 °C), **22.9** subito dopo altri run (81 °C) e **13.6**
dopo ~30 minuti di benchmark consecutivi (85 °C). Da qui il protocollo della seconda passata.

#### Thread (esperti tutti su CPU, contesto vuoto, `-r 3`)

| threads | pp512 (tok/s) | tg128 (tok/s) |
|--:|--:|--:|
| 4 | 391.1 ± 4.1 | 19.4 ± 0.4 |
| 6 | 383.6 ± 3.1 | 22.2 ± 0.7 |
| 8 | 383.6 ± 4.5 | 22.6 ± 1.0 |

#### Profondità di contesto (esperti su CPU, `-t 8`, `-r 2`, run consecutivi: CPU calda)

| profondità | pp512 (tok/s) | tg128 (tok/s) |
|--:|--:|--:|
| 0 (tabella sopra) | 383.6 | 22.6 |
| 4 096 | 421.5 ± 6.3 | 20.9 ± 0.7 |
| 32 768 | 366.2 ± 9.6 | 14.4 ± 0.5 |
| 65 536 | 362.7 ± 6.1 | **10.8 ± 0.3** |

Il calo del 52% da 0 a 64k era quasi tutto termico: con il protocollo il calo è del 12%.

#### Esperti in VRAM (`-t 8`, contesto vuoto, tg128, `-r 3`)

Dopo 3 minuti di raffreddamento, configurazioni alternate:

| `-ncmoe` | layer con esperti in VRAM | tg128 (tok/s) | CPU dopo il run |
|--:|--|--:|--:|
| 99 | nessuno | 26.2 ± 0.6 | 79 °C |
| 31 | 31–40 (10 layer, incl. MTP) | **29.1 ± 0.8** | 81 °C |
| 99 | nessuno | 22.9 ± 0.8 | 82 °C |

Run precedente a CPU calda (stessa sessione, valori assoluti non confrontabili con la tabella
sopra, solo l'andamento): 99 → 13.6, 41 → 12.9, 37 → 13.8, 34 → 14.3, 31 → 14.9.

## Comandi (prima passata)

```bash
B=../llama.cpp/build-cuda/bin; M=~/Modelli/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
$B/llama-bench -m $M -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0 -t 4,6,8 -p 512 -n 128 -r 3
$B/llama-bench -m $M -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0 -t 8 -p 512 -n 128 -d 4096,32768,65536 -r 2
$B/llama-bench -m $M -ngl 99 -ncmoe 99,41,37,34,31 -fa on -ctk q8_0 -ctv q8_0 -t 8 -p 0 -n 128 -r 3
```

Seconda passata:

```bash
scripts/bench-llamacpp.sh $M                                   # DEPTHS="0 4096 32768 65536" NCMOE="99 31"
COOLDOWN=180 DEPTHS=65536 NCMOE=34 scripts/bench-llamacpp.sh $M
```
