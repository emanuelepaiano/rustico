# ADR-008 — `ModelManager`: più modelli in un processo, con swap pulito (M19, P3.2)

- Stato: **proposta** (2026-12-21), da approvare prima di scrivere codice
- Riferimenti: `docs/piano-piattaforma-multimodello.md` P3, `crates/rustico-server/src/lifecycle.rs`, `crates/rustico-cli/src/serve.rs` (`run`, `session`, `serve`), `crates/rustico-cli/src/config_yaml.rs`

## Cosa c'è già (e si riusa)

- Il ciclo "carica → serve → scarica" esiste: `run()` ripete `session()`; ogni sessione apre il GGUF, costruisce backend, modello, `ModelRunner` e `Scheduler`, serve finché lo scheduler si ferma, poi **butta tutto** e salva le statistiche (`expert_stats` in `gpu::finish`, `engram_stats` a fine `serve`). È lo stesso percorso di `--idle-unload` e del bottone Unload della dashboard.
- `ModelControl` (stati `Loading/Loaded/Unloading/Unloaded`, `ensure_loaded` che mette in attesa i gestori, `request_load`, `begin_unload`) fa già il **coalescing**: N richieste per un modello scarico producono un solo caricamento.
- `Client::shutdown()` chiude lo scheduler "quando le richieste già inviate sono finite": è il **drain**.
- Il server HTTP e `AppState` vivono tra una sessione e l'altra (`Supervisor.client` è un `Client::detached` che ogni nuovo scheduler riaggancia con `attach`).

## Cosa manca

1. `AppState` è uno solo e contiene ciò che dipende dal modello: tokenizer, template di chat, default di reasoning/tool, encoder delle immagini, `ServerConfig` (nome, ctx, slot), tabella dei token e grammatiche compilate. Con modelli diversi (tokenizer diversi!) non può essere condiviso.
2. Un solo supervisore: serve uno per modello, e un arbitro per i gruppi `swap: true`.
3. Il gestore prepara il prompt (tokenizza, renderizza il template) **prima** di `ensure_loaded`: per un modello scarico non c'è ancora un tokenizer.

## Decisioni proposte

1. **Un `AppState` per modello, invariato; sopra, un livello di smistamento.** Nessun handler cambia. Un nuovo `rustico-server/src/manager.rs` tiene `Registry`: per ogni nome (id, alias, route) una `Entry { control: Arc<ModelControl>, client: Client, state: RwLock<Option<Arc<AppState>>>, defaults }`. Il server HTTP esterno:
   - per le richieste con un `model` (chat, completions, messages, embeddings, rerank, tokenize…) legge il corpo (come già fa `router.rs`), risolve il nome, **attende il caricamento** (`ensure_loaded`, in `spawn_blocking`), applica i `defaults` della route (temperature, top_p, enable_thinking, tool_parser, system_prompt) solo dove la richiesta non li dà, e inoltra al `Router` interno di quel modello con `oneshot`;
   - per le rotte senza modello (`/v1/models`, `/api/models`, dashboard, `/health`, `/metrics`, `/slots`) risponde da sé, usando il modello caricato più recente quando serve (`/slots`, `/metrics`);
   - controlla da solo `api_key` e CORS (gli stati interni li hanno spenti, così non si fa due volte).
   `Entry.state` si pubblica a fine caricamento e si svuota allo scarico: tokenizer, torre delle immagini e cache delle grammatiche vanno via col modello (si ricostruiscono ad ogni caricamento: costo trascurabile rispetto al load).
2. **Un thread-supervisore per modello, un arbitro per gruppo.** Il thread è il ciclo attuale di `run()` (aspetta `Next::Load`, `session()`, scarica), una copia per modello. Per i gruppi `swap: true` c'è un `SwapGroup { holder: Mutex<Option<ModelId>>, cv }`: prima di caricare B un supervisore **acquisisce il gettone** del gruppo; se lo tiene A, l'arbitro la fa scaricare: `A.begin_unload()` (da quel momento le richieste nuove per A aspettano come se fosse scarico), attesa del drain di `A.client` fino a `drain_timeout_s`, `client.shutdown()`, la sessione di A termina e rilascia il gettone. Poi, prima di allocare B, si verifica la **VRAM libera** (`device_memory`): deve tornare entro il 2% della misura presa a gruppo vuoto (poll fino a 5 s), altrimenti il caricamento fallisce con un errore leggibile invece di andare in OOM a metà. I gruppi `swap: false` e i modelli senza gruppo non hanno gettone: si caricano in parallelo.
3. **Coalescing e ordine.** Più richieste per B durante il load aspettano tutte lo stesso `ModelControl` (già così). Se arrivano richieste per A e per B sullo stesso gruppo, vince chi ha chiesto per primo e l'altro aspetta il proprio turno (FIFO sul gettone); non c'è preemption delle richieste in corso. Un `min_resident_s` opzionale contro il ping-pong resta fuori dalla prima versione.
4. **`pinned`.** Caricato all'avvio e mai evitto. In un gruppo `swap: true` un modello `pinned` esclude gli altri: `config check` lo segnala come errore (oggi controlla solo "due pinned"). Una richiesta per un modello bloccato da un pinned risponde 409 con il nome del modello che occupa il gruppo.
5. **`ttl_s`.** Il monitor d'inattività di `serve()` (thread nel `thread::scope`) esiste già: legge il TTL dell'`Entry` invece di quello globale. 0 = mai.
6. **`serve --model` non cambia strada.** Il piano voleva un manager con un modello `pinned`; propongo di **lasciare intatto il percorso a modello singolo** (stesso `run()`, stesso server) e di usare il manager solo con `--config`. Motivo: nessun rischio di regressione sul codice che hai ottimizzato; le due strade condividono `session()`/`serve()`. L'unificazione si può fare dopo, con il manager già provato.

## Modifiche al codice esistente (tutte fuori da motore, kernel e backend)

- `serve.rs`: il blocco che costruisce `AppState` (tokenizer, template, default, vision, router, CORS) diventa una funzione `build_state(...)` chiamata nello stesso punto e nello stesso ordine; il percorso singolo spawna il server come oggi, il percorso `--config` pubblica lo stato nell'`Entry`. `Supervisor` riceve un `Host` (`Single` | `Entry`). Il resto di `session()`/`serve()` non cambia.
- `lifecycle.rs`: nessuna modifica prevista (si riusa com'è).
- `rustico-server`: `manager.rs` nuovo (registro, smistamento, arbitro), generico e senza dipendenze dal motore, quindi testabile.
- `main.rs`/`serve.rs`: `serve --config models.yaml` costruisce gli `Args` di ogni modello da `Model::argv` (P3.1), applica `server.*`, avvia i modelli `pinned`.
- Non si toccano `rustico-engine`, `rustico-model`, `rustico-cuda/sycl/cpu/vulkan`.

## Cosa si dimostra, e come

- **Senza GPU (CI):** test dell'arbitro con un caricatore finto: ordine di swap, un solo load con 3 richieste concorrenti, pinned, drain con timeout, errore se la VRAM non torna; test dello smistamento con il modello a copione già usato per i client (`client_compat`): due modelli con tokenizer diversi, `model` che sceglie, route con default, alias con `/`.
- **Con GPU (3060 6 GB):** script che alterna A → B → A per 10 volte con richieste reali, registrando la VRAM libera a ogni passo; accettazione: picco identico dopo 10 swap, statistiche scritte e riletta, richieste parallele durante lo swap tutte risposte. Risultato in `docs/bench/`. Con i GGUF locali A e B sono due varianti Qwen4 (stessa architettura): la prova con architetture diverse arriva con M20.

## Rischi e punti aperti

- **Perdite di memoria in-process.** Lo scarico a caldo c'è già ma non è mai stato misurato su dieci cicli; il contesto CUDA resta nel processo. Se la VRAM non torna al livello base la strada è un sottoprocesso per modello (il manager diventa un proxy, come `llama-swap`): più isolamento, ma si perde il processo unico. Si decide sulla misura, non prima.
- **Due backend nello stesso processo** (gruppo CUDA + gruppo SYCL/CPU insieme): previsto dal modello a gruppi ma mai provato; la prima versione lo permette solo se i gruppi usano backend diversi, e lo dichiara nei log.
- **Richieste già in corso oltre `drain_timeout_s`:** la prima versione continua ad aspettarle (nessuna cancellazione forzata) e lo scrive nel log; la cancellazione forzata è un passo successivo.
- **Hot-reload (`POST /api/config/reload`) e API di gestione (P3.3):** fuori da P3.2; il registro è fatto per poter aggiungere/togliere voci a caldo, ma non si implementa ora.

## Passi, in ordine, ciascuno committabile

1. `manager.rs`: registro, risoluzione dei nomi, smistamento e arbitro, con i test senza GPU.
2. `serve.rs`: `build_state` + `Host`, invariato il percorso singolo (test esistenti e un confronto di avvio `--model` prima/dopo).
3. `serve --config`: supervisori per modello, gettone di gruppo, controllo VRAM, `pinned` all'avvio, TTL per modello.
4. Prova su 3060: 10 swap, risultati in `docs/bench/`; poi si passa a P3.3.
