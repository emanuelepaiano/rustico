# Qwen4 sulla B60: prefill di testo vero e prompt lunghi (2026-12-22)

- **Branch**: `feature/sycl-qwen4-b60-perf` (da `feature/nemochonk`)
- **Hardware**: Intel Arc Pro B60 24 GB (`--sycl 0`), build AOT `RUSTICO_SYCL_AOT=bmg`; tabella Engram (20 GB) su NVMe Samsung MZVL4256
- **Modello**: `Qwen4-35B-A3B-Q4_0` + `mmproj-BF16`
- **Comando**: `rustico serve … --sycl 0 --ctx 200000 --spec mtp --spec-force` (batch 512, cache dei prefissi attiva per rilevamento automatico)
- **Misura**: client in streaming, greedy, thinking spento. Prompt = parti di PROGRESS/MILESTONES/APP.md + richiesta di riassunto; prefill = token del prompt / tempo al primo token.

## 1. Prima e dopo

| Prova | Prima | Dopo | |
|---|--:|--:|--:|
| prefill, prompt da 2.458 token | 562 tok/s (4,4 s) | **1.186 tok/s (2,1 s)** | 2,1× |
| prefill, 11.419 token | 614 tok/s (18,6 s) | **1.202 tok/s (9,5 s)** | 2,0× |
| prefill, 45.789 token | 596 tok/s (76,8 s) | **1.088 tok/s (42,1 s)** | 1,8× |
| decode `code`, prima richiesta | 140,8 tok/s | 154,5–172,7 | +10–23% |
| decode `code`, ripetuta | 166,6 | 169–172 | +2–3% |
| decode `essay`, prima richiesta | 101,2 | 117–120 | +16–18% |
| decode `essay`, ripetuta | 115,1 | 119–120 | +4% |
| decode dopo 45.789 token | 106,8 | 105,1 | invariato |

Le risposte brevi (`code`, `essay`) hanno lo stesso MD5 di prima. Oltre i 2048 token il testo può cambiare:
il prefill dell'attenzione è passato da f32 a bf16 (§4).

## 2. Perché `rustico bench` non lo mostrava

I 2.167 tok/s di `2026-12-20-sycl-fase3.md` sono con `--pp 512`: attenzione ancora densa e righe Engram già
nella page cache (token casuali con seme fisso, uguali a ogni esecuzione). Con testo mai letto:

1. **Righe Engram dal disco, una alla volta.** Circa 6,7 pagine da 4 KiB per token. `SyclBackend` non
   implementava `engram_prefetch`: ogni pagina era un page fault sincrono (circa 4.000/s) con la GPU ferma.
   Lo stesso disco dà 10.800 letture/s con una richiesta alla volta e 111.000–114.000/s con 32–64.
2. **Attenzione sparsa senza XMX.** Oltre `top_k` (2048) il prefill usava il kernel f32 del decode:
   21,2 ms a chiamata contro 1,5 ms di quello denso.
3. **`qsa_scores`** cresceva con la profondità: 5,5 ms a chiamata a 32k.
4. **Salvataggio dei blocchi della cache dei prefissi** (ogni 1024 token): svuota la coda e copiava due volte.

## 3. Interventi

| Intervento | Effetto misurato |
|---|---|
| `EngramRows` (quello di CUDA) nel backend SYCL: righe chieste in anticipo, cache in RAM, `--engram-cache` rispettato | prompt nuovi: 561 → 1.187 tok/s (2k), 581 → 909 (10k), su testi diversi mai letti |
| `qsa_union` + `qsa_attend_sparse_prefill`: 8 token vicini percorrono l'unione dei loro blocchi su XMX | `bench --pp 8192`: 1.039–1.149 → 1.365–1.695 tok/s |
| `qsa_scores_prefill`: stessi punteggi f32, a tessere | 5.488 → 883 µs a chiamata; `--pp 32768`: 1.267 → 1.353 tok/s |
| Righe del pezzo successivo chieste mentre la GPU lavora; stati e KV letti senza doppie copie | 23.904 token: 1.067 → 1.113 tok/s |
| Letture K/V da 32 valori invece di 16 | attenzione sparsa 7,27 → 5,45 ms a chiamata su testo vero |

Riuso delle righe K/V misurato su testo vero (gruppi di 8 token): 7,2× a 2k, 4,0× a 8k, 3,2× a 15k.

## 4. Qualità

`tests/long_prefill.rs` (nuovo, `golden`, `#[ignore]`): wikitext-2, 8192 token di prefill e 512 valutati, 2 testi,
256 righe di logit. Riferimento: tutti i kernel f32 (`RUSTICO_SYCL_NO_PREFILL_XMX=1`).

| Percorso | Perplexity | top-1 col riferimento | KL media |
|---|--:|--:|--:|
| riferimento f32 | 3,4958 | — | — |
| prima (`RUSTICO_SYCL_NO_SPARSE_XMX=1`) | 3,4769 | 95,31% | 0,0132 |
| ora | 3,4799 | 95,31% | 0,0144 |

Decode e verifica usano gli stessi kernel di prima. Campione piccolo: dice che non c'è un salto, non misura
differenze fini.

## 5. Margine rimasto

- **Decode**: in un ciclo la somma dei tempi GPU (circa 16,8 ms, profilo) è quanto il ciclo intero; i kernel
  più pesanti leggono i pesi a circa 360 GB/s su 456 di targa. Cambiare `--draft-max` (3, 5, 8) non sposta nulla
  (134,5–135,7 tok/s di media). Nei contesti lunghi restano da migliorare `qsa_attend`, `qsa_select` e
  `qsa_scores` del percorso di verifica.
- **Prefill**: ora domina la GPU (circa 18 s su 21 con 23.904 token). Il salvataggio dei blocchi costa ancora
  2,4 s (1.113 tok/s contro 1.255 con `--prefix-cache-ram 0`); la lettura dalla B60 misura 2–2,4 GB/s.
- **`--idle-batch 2048`** dava 1.250–1.259 tok/s (prima degli ultimi due interventi) ma la cache dei prefissi non
  salva più nessun blocco, e la VRAM è già a 22,6 GiB con `--ctx 200000`: default non cambiato.
