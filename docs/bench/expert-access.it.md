# Distribuzione degli accessi agli esperti e hit rate della cache VRAM (2026-12-09)

*Italiano · [English](expert-access.md)*

## Metodo

1. **Tracce del router** con [`tools/expert-trace`](../../tools/expert-trace): llama.cpp `5c28615b8` come
   riferimento, eval callback sui tensori `ffn_moe_topk-<layer>`, esperti routed su CPU, output richiesti
   per tutti i token (altrimenti llama.cpp pota le righe prima dell'ultimo layer). Testo elaborato a
   blocchi di 1024 token con contesto azzerato a ogni blocco. Si registrano gli 8 esperti scelti per
   ogni token in ognuno dei 40 layer principali (MTP escluso).
2. **Simulazione** con [`tools/expert-sim`](../../tools/expert-sim) (Rust, usa `rustico-gguf` per la
   dimensione reale di ogni esperto per layer). Metrica: **hit rate in byte** = byte di esperti trovati
   in cache / byte di esperti richiesti, perché il tempo CPU è proporzionale ai byte letti dalla RAM.
   Cache globale su tutti i layer con budget in byte.
3. Modello: GSQ-RCO-IQ3_XXS (esperti 11.28 GiB, 378 MB/token).

### Corpus (116 774 token)

| nome | contenuto | token |
|------|-----------|------:|
| `it` | documentazione di rustico (italiano tecnico, Markdown) | 26 280 |
| `code` | C++ di llama.cpp + Rust di `clap_builder` | 44 165 |
| `en` | `llama.cpp/docs/*.md` (inglese tecnico, con comandi) | 46 329 |

Ogni corpus è usato come test; le statistiche della politica statica sono calcolate sugli altri due
(**cross-domain**, il caso realistico di statistiche persistite da sessioni precedenti).

### Politiche

- **uniform**: frazione della dimensione totale degli esperti che sta in cache (nessuna località).
- **static (train)**: esperti più frequenti negli *altri* corpus, fissi (warm-up da statistiche persistite).
- **static (oracle)**: esperti più frequenti nello *stesso* corpus (limite superiore di una cache statica).
- **LRU**: ogni miss viene caricato in VRAM, si scarta il meno recente.
- **LFU-decay**: frequenza con decadimento esponenziale (emivita 256 token); un miss viene caricato
  solo se il suo punteggio supera quello degli esperti che dovrebbe scartare.

"upload MB/tok" = byte caricati via PCIe per token (con 6.5 GB/s, 7 MB ≈ 1.1 ms, asincroni).

## Concentrazione degli accessi (per layer, media sui 40 layer)

| quota di esperti più usati | `code` | `it` | `en` |
|---------------------------:|-------:|-----:|-----:|
| top 5% (13 esperti) | 46.1% | 40.3% | 31.4% |
| top 10% | 63.4% | 56.0% | 46.6% |
| top 20% | 78.7% | 74.2% | 65.3% |
| top 50% | 94.6% | 95.3% | 91.3% |

## Hit rate in byte

### test = `code`

| cache GiB | uniform | static (train) | static (oracle) | LRU | upload MB/tok | **LFU-decay** | upload MB/tok |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1.0 | 8.9% | 31.5% | 62.3% | 65.1% | 132.1 | 66.0% | 4.0 |
| 1.5 | 13.3% | 38.9% | 71.3% | 74.5% | 96.5 | 75.2% | 5.0 |
| 2.3 | 20.4% | 49.5% | 80.2% | 83.6% | 62.1 | **83.8%** | 6.3 |
| 3.0 | 26.6% | 56.9% | 85.2% | 88.3% | 44.2 | 88.5% | 6.9 |

### test = `it`

| cache GiB | uniform | static (train) | static (oracle) | LRU | upload MB/tok | **LFU-decay** | upload MB/tok |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1.0 | 8.9% | 27.5% | 55.0% | 65.8% | 129.3 | 60.4% | 5.4 |
| 1.5 | 13.3% | 35.5% | 64.9% | 74.7% | 95.6 | 70.3% | 6.6 |
| 2.3 | 20.4% | 47.1% | 76.3% | 83.5% | 62.3 | **81.0%** | 7.0 |
| 3.0 | 26.6% | 55.8% | 83.4% | 88.8% | 42.5 | 87.2% | 6.8 |

### test = `en`

| cache GiB | uniform | static (train) | static (oracle) | LRU | upload MB/tok | **LFU-decay** | upload MB/tok |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1.0 | 8.9% | 32.3% | 45.5% | 62.1% | 143.5 | 56.6% | 5.8 |
| 1.5 | 13.3% | 42.8% | 55.2% | 71.6% | 107.4 | 66.9% | 6.9 |
| 2.3 | 20.4% | 55.5% | 67.2% | 81.2% | 71.1 | **78.2%** | 7.5 |
| 3.0 | 26.6% | 64.6% | 75.1% | 87.1% | 49.0 | 85.0% | 7.3 |

Verifica indipendente: lo "static oracle" per `code` a 1 GiB ricalcolato in Python dà lo stesso 62.3%.

## Conclusioni

1. **La località temporale è molto forte.** Con 2.3 GiB di cache (20% dei byte) una LFU con
   decadimento trova in VRAM il **78–84%** dei byte richiesti. La stima usata finora (25–35%,
   `docs/budget-decode.it.md`) era molto pessimistica.
2. **Una cache statica non basta**: con statistiche di altre sessioni si arriva al 47–56%, e anche
   l'oracolo statico (67–80%) è sotto la cache adattiva. Il warm-up da statistiche persistite (M4) è
   utile solo come punto di partenza.
3. **LRU ha un hit rate simile ma è inutilizzabile**: carica 62–71 MB/token via PCIe (~10 ms/token a
   6.5 GB/s). **LFU-decay** ottiene quasi lo stesso hit rate con **6–7.5 MB/token** (~1.1 ms, asincroni):
   è la politica da implementare (APP.md §5.1 la prevede già).
4. La cache layer-statica di llama.cpp (`--n-cpu-moe`) usa la VRAM male: 10 layer = 24% di hit.

## Limiti

- Le tracce vengono da testo esistente elaborato in prefill, non da testo generato dal modello: il
  router vede gli stessi token, ma la distribuzione di un output generato può differire.
- I corpus sono tutti tecnici; manca chat generica e testo narrativo.
- Il contesto è azzerato ogni 1024 token: in sessioni lunghe la località potrebbe essere più alta.
- La simulazione considera un esperto caricato come disponibile dall'accesso successivo; il caricamento
  (~0.2 ms per esperto) avviene in realtà tra un token e l'altro, quindi l'ipotesi è ragionevole.
- Emivita della LFU (256 token) non ottimizzata.

## Riproduzione

```bash
tools/expert-trace/build.sh
tools/expert-trace/expert_trace $M corpus/code.txt trace-code.bin 50000 1024
cargo build --release --manifest-path tools/expert-sim/Cargo.toml
tools/expert-sim/target/release/expert-sim $M 1.0,1.5,2.3,3.0 trace-it.bin,trace-en.bin trace-code.bin
```
