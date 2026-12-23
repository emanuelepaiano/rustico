# NemoChonk su Vulkan — 2026-12-22

`NemoChonk-Nano-95B-A7B-balanced.gguf`, 8 thread CPU (i7-11800H, 38 GB), ctx 4096.

## Correttezza

- Modello giocattolo contro il riferimento CPU f32: errore peggiore 2,8e-6 (UHD, B60), 1,4e-6 (RTX 3060).
- Modello rilasciato su B60: top-1 uguale a llama.cpp 13/13.
- Contesto lungo (3010 token) su B60: top-1 24/24, KL massima 3,0e-2.

## Prestazioni, B60 (stesso test, 256 token di prompt, passata calda)

| | prompt tok/s | decode tok/s |
|---|---|---|
| Vulkan, prima versione | 28,4 | 7,3 |
| + GEMM a piastrelle per i blocchi di token | 30,6 | 7,3 |
| + scritture e letture dentro il batch | 33,1 | 11,7 |
| + soglia GEMM ridotta a 16 piastrelle | 36,9 | 12,1 |
| SYCL, per confronto | 44,2 | 18,0 |

La differenza con SYCL sta nei matvec: SYCL usa attivazioni intere su XMX, Vulkan f32.

`rustico run --temp 0` (prompt di 10 token, B60): 14,2 tok/s su 120 token (SYCL 17–22).

## RTX 3060 6 GB

0,8 dei 44,6 GiB di esperti stanno sulla scheda e gli altri 43,9 GiB non stanno in RAM: si leggono dal
disco a ogni token. `rustico run --vulkan 1`: prompt 1,9 tok/s, generazione 2,2 tok/s (40 token).

## Caricamento (B60, SYCL, page cache del modello svuotata)

Con gli esperti su host letti in anticipo (26,5 GiB): 65 s, di cui 33–35 s di lettura. La prima
versione toccava le pagine della mmap una a una (5,8 milioni di page fault, 155 s nel caso peggiore):
ora ogni esperto è richiesto intero con `madvise(WILLNEED)`.
Senza lettura anticipata la prima richiesta del test andava a 2,5 tok/s invece di 18.
