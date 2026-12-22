# NemoChonk su CUDA — 2026-12-22

`NemoChonk-Nano-95B-A7B-balanced.gguf`, RTX 3060 Laptop 6 GB, 8 thread CPU (i7-11800H, 38 GB), ctx 4096.
Sulla scheda stanno 0,2–0,8 dei 44,6 GiB di esperti: il resto è letto dalla mmap e **non sta in RAM**.

## Correttezza

- Modello giocattolo contro il riferimento CPU f32: errore peggiore 1,8e-6.
- Modello rilasciato: top-1 uguale a llama.cpp 13/13 (KL massima 9,8e-3).
- Contesto lungo (3010 token): top-1 24/24, KL massima 4,7e-2.

## Prestazioni

| prova | prompt tok/s | generazione tok/s |
|---|---|---|
| test, stesso prompt ripetuto (esperti in page cache), passata calda | 28,6 | 12,5 |
| `rustico run --temp 0`, 10 token di prompt, 120 generati, a freddo | 3,6 | 7,2 |
| `rustico serve`, 30 token di prompt, 79 generati, a freddo | 4,3 | 6,5 |

La prima riga è il caso migliore: le stesse sequenze di token scelgono sempre gli stessi esperti.
Con testo nuovo la velocità dipende da quanti esperti vanno letti dal disco.
