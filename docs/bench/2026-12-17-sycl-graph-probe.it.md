# 2026-12-17 — Decode SYCL: probe del grafo, input q8_1 condiviso, logit copiati direttamente

*Italiano · [English](2026-12-17-sycl-graph-probe.md)*

Arc Pro B60, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, modello intero sul dispositivo. Branch `feature/sycl-graph`.
La voce "grafo SYCL del decode" di `docs/piano-prestazioni-b60.md`, rivalutata dopo P1–P7.

## 1. Grafo del passo di decode: misurato, non adottato

- **Dove funzionano i grafi SYCL.** La B60 e la UHD li supportano solo tramite Level Zero (aspect
  `ext_oneapi_graph`). OpenCL, il backend più veloce in decode, non li ha.
- **Probe** (`tests/graph_probe.rs`, `--ignored`): un passo di decode registrato in un grafo e
  rieseguito, contro gli stessi passi eseguiti normalmente. La riesecuzione ripete lo stesso passo
  (stessa posizione, stesso token): è una misura di tempo, non un decode corretto.
- Il passo ha 1858 comandi; nessuno alloca, libera memoria o aspetta. Rieseguire l'ultimo comando, la
  copia dei logit in memoria host paginabile, va in crash con compute-runtime 26.44. Il grafo si ferma
  quindi un comando prima, e la copia si fa subito dopo ogni riesecuzione, come farebbe un vero decode a
  grafo.

| Level Zero, profondità ~64 | ms/token |
|---|--:|
| decode normale | 15,59 |
| grafo + copia dei logit | **15,02** |
| solo grafo | 14,47 |

- **Guadagno.** Il grafo risparmia ~0,6 ms per token: Level Zero da ~64 a ~66,5 tok/s, circa quanto
  OpenCL dà già senza grafo (67,2, sotto).
- **Cosa servirebbe per un vero decode a grafo.**
  - Posizione, lunghezza della cache KV e griglia dell'attenzione come dati sul dispositivo invece che
    argomenti dei kernel (la griglia cresce con la profondità).
  - Buffer host stabili per gli upload di ogni token (Engram, posizioni).
  - Una nuova registrazione ogni volta che la struttura del passo cambia: un nuovo blocco KV, una
    passata di verifica.
- **Decisione.** Per l'1–2% rispetto al backend migliore ora non conviene. Il probe resta come strumento
  di misura; da rimisurare se i kernel diventano molto più corti o se Level Zero diventa il backend più
  veloce.

## 2. Una sola copia q8_1 dell'input di un blocco

Ogni matvec a prodotti interi quantizzava il proprio input, quindi un blocco con più matrici sullo
stesso input lo quantizzava più volte:
- DeltaNet: `qkvz`, `beta_alpha`;
- attenzione: `q`, `k`, `v`, `idx_k`, `idx_q`;
- MoE: `gate` e `up` degli esperti, `gate` e `up` dell'esperto condiviso;
- Engram: `key`, `value`.

Ora il blocco dichiara il suo input come tenuto (`SyclDevice::keep_q8`, rilasciato da una guardia). Il
primo matvec lo quantizza in un buffer suo, i successivi lo riusano, e i matvec di altri input nel mezzo
usano il buffer solito. Comandi per token decodificato: 1978 → 1858.

- **Stessi bit.** Nuovo test `a_kept_input_gives_the_same_bits`: tutti i tipi interi, con un matvec di
  un altro input nel mezzo e con la forma per esperti. Golden e perplexity invariati (+0,44%, stesso
  top-1 nel 93,4%). I testi della verifica speculative sono uguali a quelli di P6.
- **A/B su OpenCL** (tg256 a profondità 0, alternati, stesso binario): con la copia condivisa 66,34 /
  66,47 / 66,66 tok/s, senza 65,16 / 63,03 / 65,09.

## 3. Copia dei logit

`download` leggeva i logit (248320 float, ~1 MB per token decodificato) in un vettore di byte
temporaneo, lo convertiva in un secondo vettore e copiava quello. Ora legge direttamente nella slice del
chiamante: nessuna allocazione per token nel percorso del decode. È stata provata anche la copia
attraverso un buffer host pinned. A/B su OpenCL: 67,37 / 65,44 / 66,90 contro 67,16 / 66,44 / 66,44
senza, nessuna differenza, quindi non è stata tenuta.

## Modello

`rustico bench --pp 512 --tg 128 --depth 0,4096,16384 --ctx 20000`, dopo un run di riscaldamento.

| build | dispositivo | pp512 tok/s (0 / 4k / 16k) | tg128 tok/s (0 / 4k / 16k) |
|---|---|--:|--:|
| P6 | 0 (OpenCL) | 509,9 / 447,3 / 429,4 | 65,27 / 62,29 / 60,25 |
| **questa** | 0 (OpenCL) | 509,8 / 447,6 / 429,5 | **67,21 / 64,19 / 61,77** |
| P6 | 2 (Level Zero) | 519,7 / 453,6 / 434,9 | 62,22 / 59,47 / 57,18 |
| **questa** | 2 (Level Zero) | 514,0 / 453,8 / 434,7 | **63,50 / 60,62 / 58,73** |

Decode +2,5–3% su OpenCL, +2% su Level Zero. Prefill invariato.

## Verifiche

- **Test unitari:** matvec 6/6 (compreso il nuovo test), qsa 2/2, anche con lo stub host.
- **Golden SYCL 5/5.** Perplexity float 7,2638, intero 7,2957 (+0,44%), stesso top-1 nel 93,4%.
- **Clippy** `-D warnings`: pulito.
- **Identità dello speculative:** testi identici senza speculazione, con `--spec ngram --spec-force` e
  con `--spec ngram,mtp --spec-force`, e identici al run di P6.
