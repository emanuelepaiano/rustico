# ADR-006 — Dashboard v2: file incorporati, cattura dei log, registro delle richieste

*Italiano · [English](ADR-006-dashboard-assets-and-logs.md)*

- Stato: **accettata** (2026-12-16), realizza M16a–M16d
- Riferimenti: APP.md §8.3, AGENTS.md §10 (niente build step Node obbligatorio), MILESTONES M16

## Decisioni

1. **File.** La UI sta in `web/`: HTML, CSS e moduli ES nativi (niente bundler, niente framework, nessuna
   richiesta esterna). `crates/rustico-server/src/ui.rs` incorpora ogni file con `include_str!` da un'unica
   tabella; `serve --ui-dir web` li legge invece da disco. `rust-embed` (APP.md §11) **non è servito**: un elenco
   fisso di ~10 file non giustifica una dipendenza nuova. Un test fallisce se un modulo importa un file non
   presente nella tabella e un altro tiene il totale sotto 300 KiB.
2. **Log.** Motore, backend e runtime C++ scrivono su stderr (132 `eprintln!`, solo 2 chiamate `tracing` e
   nessun subscriber): un layer `tracing` non vedrebbe quasi nulla. `logs::install` collega il fd 2 a una pipe; un
   thread copia ogni blocco sullo stderr originale e divide le righe in un buffer ad anello (`--log-lines`, 5000
   di default, al massimo 2 MiB). Il livello è dedotto dal testo (error/warn/info). Le righe non hanno l'id della
   richiesta: il filtro per richiesta non è fatto. Esposto con `GET /api/logs` e con l'SSE `GET /api/logs/stream`
   (storia, poi righe nuove ogni 250 ms), riprendibile con `since=<seq>`.
3. **Richieste.** `inflight::Registry` tiene le richieste in corso (id, stato, token, TTFT) e il flag di
   cancellazione dello scheduler; `POST /api/requests/{id}/cancel` lo imposta (un riavvio per il budget di
   thinking passa il nuovo flag). Con `--capture-requests N` le ultime N richieste finite conservano testo del
   prompt, parametri e risposta (al massimo 256 KiB ciascuno), **solo in memoria**; è spento di default e i testi
   non vanno mai nel log.
4. **Autenticazione.** Tutti gli endpoint `/api/*` stanno dietro `--api-key`; i file sotto `/ui/` sono pubblici.
   L'SSE si legge con `fetch` (EventSource non può inviare Authorization): la chiave non è mai in un URL.

## Conseguenze

- Il reindirizzamento di stderr vale per tutto il processo e solo su Unix (altrove c'è uno stub); un messaggio di
  panic arriva comunque al terminale perché il thread copia sul descrittore originale.
- L'anello tiene una copia di tutto ciò che si stampa: la memoria è limitata da `--log-lines` e da 2 MiB.
- Lo stato degli slot è pubblicato dallo scheduler in `Telemetry::slots` (aggiunto in M16e) e servito da `GET /slots`.
- Il throttling viene da `/sys` e `nvidia-smi` (thread di campionamento, 2 s): con altre GPU non ci sono sensori GPU.
