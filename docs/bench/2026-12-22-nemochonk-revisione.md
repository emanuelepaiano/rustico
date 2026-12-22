# NemoChonk: revisione delle prestazioni — 2026-12-22

`NemoChonk-Nano-95B-A7B-balanced.gguf`, 8 thread CPU (i7-11800H, 38 GB). B60 salvo dove indicato.

## Dove andava il tempo

`RUSTICO_SYCL_PROFILE=1`, più usati residenti: gli esperti sulla scheda erano il 60% del tempo dei
kernel in decode e l'84% nel prompt, a circa 40 GB/s, contro i circa 300 GB/s dei matvec densi. I
blocchi MXFP4 sono di 17 byte, quindi non allineati, e il kernel SYCL li leggeva con `memcpy` da 4
byte, che il compilatore traduce in letture di un byte. Ora legge le cinque parole allineate che
contengono il blocco e le ricompone con uno scorrimento. Vulkan e CUDA leggevano già parole allineate.

Kernel da solo (64 esperti casuali 768×4096, programma di prova):

| | prima | dopo |
|---|---|---|
| 10 esperti, 1 token | 0,96 ms (35 GB/s) | 0,25 ms (132 GB/s) |
| 640 esperti, 64 token | 54,8 ms (39 GB/s) | 9,8 ms (217 GB/s) |

Due righe per sottogruppo (nessuna corsia ferma nella salita a 24 blocchi): 232 GB/s, non tenuto
perché il guadagno non vale la complicazione.

## Modello vero

`cargo test --release -p rustico-sycl --test nemochonk speed_on_real_text -- --ignored --nocapture`:
64 token di prompt, 48 di decode forzati, budget 22 GiB, statistiche d'uso raccolte su un'altra
parte dello stesso testo (2010 token). Intervallo delle ultime tre passate.

| | prompt tok/s | decode ms/token | decode tok/s |
|---|---|---|---|
| prima | 39–42 | 42–46 | 22–24 |
| + kernel a parole allineate | 66–69 | 29–32 | 31–34 |
| + accodamento durante gli esperti su CPU | 34–92 (1) | 25–27 | 37–40 |
| + residenti scelti su tutti gli strati | 97–106 | 24 | 42 |

(1) Una passata a 34; le altre due a 90 e 92.

- I logit delle prime tre righe sono **identici bit per bit** (48 posizioni × 262.144).
- L'ultima riga sposta esperti fra CPU e scheda, che arrotondano in modo un po' diverso: KL media
  1,8e-3 e massima 8,2e-3 dalla riga prima, come fra due piazzamenti qualsiasi (con i primi N: 2,0e-3
  e 9,6e-3); il top-1 cambia in 2 posizioni su 48, con margini di 0,03 e 0,07.
- Con il kernel vecchio l'accodamento anticipato non dava guadagno misurabile (41–44 ms contro 42–46).
- Con le statistiche della CLI di prima, meno adatte a questo testo (circa 130–143 esperti su CPU a
  token), il decode partiva da 53–57 ms: conta molto quanto il testo somiglia a quelli già visti.

`rustico run --sycl 0 --temp 0`, impostazioni predefinite, 200 token generati: 26,1 tok/s alla prima
corsa e 31,4 alla seconda (17–22 nelle misure precedenti, con altri prompt). Prompt di 13 token: 19,4 s
alla prima corsa, 0,2 s alla seconda.

## Accodamento durante gli esperti su CPU

Il router e gli esperti leggono l'ingresso dello strato, quindi si leggono indietro subito. Mentre i
thread del pool lavorano sugli esperti rimasti in RAM, il thread chiamante accoda esperti residenti,
mixer e feed-forward condiviso (circa 12 ms a token di solo accodamento), poi si unisce ai thread
(`ThreadPool::run_beside`). Un thread a parte per gli esperti andava peggio: 65 ms contro 56.

Stesso test per tutti (`released_model_matches_llama_cpp`, 256 token di prompt, primi N residenti,
passate calde); «prima» sono i valori dei documenti precedenti:

| | prompt prima | prompt ora | decode prima | decode ora |
|---|---|---|---|---|
| SYCL, B60 | 44,2 | 40–45 | 18,0 | 17–21 |
| Vulkan, B60 | 36,9 | 43–45 | 12,1 | 15–17 |
| CUDA, RTX 3060 | 28,6 | 29–30 | 12,5 | 14–15 |

Con i primi N residenti il limite di SYCL restano i 164 esperti a token letti dalla RAM.

## Residenti scelti su tutti gli strati

A parità di memoria, scelti su 2010 token e verificati su altri 700:

| esperti sulla scheda | stesso numero per strato | scelti insieme |
|---|---|---|
| 17,8 GB | 89,7% | 90,9% |
| 18,8 GB | 90,6% | 92,1% |
| 19,8 GB | 91,6% | 93,1% |

Gli strati ne ricevono da 126 a 398 su 512. La CLI toglieva inoltre due volte la riserva di 1 GiB quando
il budget è automatico: ora una sola (circa +1 punto).

## Correttezza dopo le modifiche

| | giocattolo | llama.cpp, 13 posizioni | 3010 token, ultime 24 |
|---|---|---|---|
| SYCL | verde | verde | 24/24, KL massima 6,2e-2 |
| Vulkan (B60) | verde | verde | 24/24, KL massima 3,0e-2 |
| CUDA | verde | verde | 24/24, KL massima 4,7e-2 |

## Da rivalutare

La decisione di non fare l'MTP (`2026-12-22-nemochonk-sycl-prestazioni.md`) si basava sul costo dei
passi da 4 token con il kernel lento: va rimisurata.
