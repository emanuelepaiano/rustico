# NemoChonk: kernel CPU degli esperti MXFP4 e piano di memoria (2026-12-22)

i7-11800H (8 core, AVX-512 VNNI), 38 GB di RAM. Modello `NemoChonk-Nano-95B-A7B-balanced.gguf`.

## Kernel degli esperti

`rustico bench-experts --hot --pages mmap --layers 28 --tokens 64`: un token, per ognuno dei 28
livelli MoE gli stessi 10 esperti (280 in tutto, circa 0,9 GiB: nella page cache, molto oltre la L3),
`down · relu²(up · x)`. AVX2 con `RUSTICO_NO_AVX512=1`. Tre corse a macchina scarica (run 3–5),
mediana:

| thread | AVX-512 GB/s | AVX-512 ms/token | AVX2 GB/s | AVX2 ms/token |
|---:|---:|---:|---:|---:|
| 1 | 4,83 | 193,7 | 4,05 | 231,2 |
| 4 | 10,27 | 91,1 | 10,25 | 91,3 |
| 8 | 12,60 | 74,2 | 12,81 | 73,1 |

Con un solo livello (31 MB di pesi, poco più della L3) a 1 thread: AVX-512 5,2 GB/s, AVX2 3,4.
A 8 thread il limite è la memoria: i due kernel si equivalgono. Due corse fatte con il carico alto
(subito dopo una build) sono più lente (8,8 e 12,0 GB/s a 8 thread AVX-512) e non sono in tabella.

Non misurato: esperti a caso letti a freddo dal disco, pagine huge.

**Attenzione:** `--pages huge` o `small` copiano in memoria anonima gli esperti dei livelli scelti
(1,59 GiB per livello). Con 28 livelli sono circa 45 GiB, più della RAM: una corsa così è stata
lanciata per errore e interrotta a metà. Ora il comando rifiuta copie che lascerebbero meno di 4 GiB.

## Piano di memoria

`rustico inspect --model … --vram-budget 22G --ram-budget 30G --ctx 32768`:

| dove | cosa | GiB |
|---|---|---:|
| scheda | pesi non instradati | 3,10 |
| scheda | stati ricorrenti, KV e indexer (f32) | 0,68 |
| scheda | riserva (runtime, buffer di lavoro) | 1,00 |
| scheda | esperti residenti | 17,22 |
| RAM | altri esperti | 27,41 |
| RAM | embedding | 0,62 |

5532 esperti su 14336 residenti (38,6 %). La riserva di 1 GiB è un'ipotesi: il backend non c'è ancora.
Se l'instradamento fosse uniforme la RAM darebbe 575 MB di pesi a token; a 12,6 GB/s sono circa
46 ms per la sola parte CPU (conto, non misura).
