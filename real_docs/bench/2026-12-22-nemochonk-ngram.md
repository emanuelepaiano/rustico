# NemoChonk: speculazione n-gram — 2026-12-22

`NemoChonk-Nano-95B-A7B-balanced.gguf`, i7-11800H, 38 GB. `rustico run --temp 0`, budget 22G, 160 token
a prompt. Ogni corsa parte dalla stessa copia delle statistiche d'uso: con residenti diversi gli
arrotondamenti cambiano e i testi non sarebbero confrontabili.

## Come funziona

`NemoChonk::verify` esegue la bozza in una chiamata e dà i logit di ogni token. La cache dell'attenzione è
solo in aggiunta; per i 32 strati GDP si salvano lo stato di partenza e gli ingressi della ricorrenza. Dopo
un rifiuto `keep(n)` ripristina lo stato e riesegue la sola ricorrenza sui token tenuti, non il modello:
circa 1 ms di host a rifiuto (0,12 s per 104), contro i 24–41 ms di un passo.

## Correttezza

- Modello giocattolo, SYCL, Vulkan e CUDA: logit della verifica e stato dopo aver tenuto da 0 a 5 token
  **identici bit per bit** ai passi da un token.
- Modello vero: testo identico a quello senza speculazione in tutte le corse (B60 SYCL, fino a 104
  rifiuti in una corsa; B60 Vulkan e RTX 3060 CUDA, un prompt da 80 e 64 token).
- Bozze di al più 14 token: da 16 (Vulkan) e 17 (CUDA) token i prodotti di matrice cambiano algoritmo e
  arrotondamento.

## Velocità, B60 SYCL (generazione, tok/s)

Prompt: riscrittura di un file Python rinominando un parametro; riassunto in punti di un testo breve.
Sono poche corse su tre prompt: indicano l'ordine di grandezza.

Statistiche d'uso che conoscono già questi prompt:

| | senza | `--spec ngram` | `--spec ngram --spec-force --draft-max 4` |
|---|---|---|---|
| codice, prima volta | 30,8 | 37,3 | 45,5 |
| riassunto, prima volta | 30,9 | 33,2 | 37,5 |
| codice, ripetizioni | 34,2 | 38–46 | 45–48 |
| riassunto, ripetizioni | 33,1–33,3 | 33–40 | 38–42 |

Nelle ripetizioni la cache n-gram ha già visto la risposta: il dato utile è la prima volta.

Statistiche che non li conoscono (molti più esperti letti dalla RAM), seconda passata:

| | senza | `--spec ngram` | `--spec ngram --spec-force` (bozze fino a 7) |
|---|---|---|---|
| codice | 17,4 | 17,9 | 17,8 |
| riassunto | 24,0 | 25,8 | 25,8 |
| testo discorsivo | 39,5 | 37,6 | 37,4 |

Con gli esperti in RAM un passo di verifica costa quasi quanto i suoi token uno per uno (124–139 ms) e il
guadagno sparisce. Il modello di costo automatico è prudente: con statistiche buone `--spec-force
--draft-max 4` rende di più; sul testo discorsivo costa circa il 5%.

Vulkan e CUDA: misurata solo l'identità, le velocità erano dominate dalle letture dal disco.

## Aperto

La prima corsa con `--spec ngram` ha superato il limite di 280 s dello script ed è stata interrotta, con
gli esperti in lettura dal disco (la corsa senza speculazione subito prima era altrettanto lenta: 9–10
tok/s). Lo stesso comando, rilanciato, è finito regolarmente, e così tutte le corse successive; la causa
non è accertata.
