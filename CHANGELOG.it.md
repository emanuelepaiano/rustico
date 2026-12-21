# Changelog

*Italiano · [English](CHANGELOG.md)*

Formato [Keep a Changelog](https://keepachangelog.com/it/1.1.0/), versioni [SemVer](https://semver.org/lang/it/).
La versione è quella di `[workspace.package]` in `Cargo.toml` (mostrata da `rustico --version`).
Finché la versione maggiore è 0 l'API HTTP e i flag possono cambiare tra versioni minori.

## [Non rilasciato]

## [0.3.7] — 2026-12-21

- Vision su Intel: la torre delle immagini di `--mmproj` gira sul dispositivo SYCL (`serve --sycl N --mmproj …`), 225 token d'immagine in circa 0,5 s invece di ~12 s sulla CPU; `--vision-device auto|gpu|cpu`; i pesi lasciano il dispositivo dopo ogni immagine se restano meno di 4 GiB liberi (piano `docs/piano-vision-sycl.md`)
- Dashboard: allegati nel playground (immagini, testo; trascina, incolla o 📎), solo in memoria e mai salvati; indicatore "Thinking…" in tempo reale con durata, token e tok/s; "Running now" mostra lo stato di thinking, i token di thinking e i tok/s di decode (i token di thinking sono decodificati, e contati, come gli altri)
- `serve --allow-remote-media`: URL `http://` per le immagini (solo indirizzi pubblici, senza redirect, 20 MB, 10 s); parti `video` come sequenza di fotogrammi con il loro istante
- Cache del prefisso con immagini: i blocchi di un prompt con immagini sono indicizzati per contenuto dell'immagine, quindi il turno successivo di una conversazione sulla stessa foto li ripristina (`--prefix-cache-ram`)
- `serve --vision-cache-ram` (default 256M): un'immagine rinviata non viene ricodificata (embedding in cache per contenuto)

## [0.3.0] — 2026-12-19

### Aggiunto
- `scripts/package-release.sh`: compila un branch o tag di release in `.deb` (`rustico`, `rustico-cuda`, `rustico-sycl`), `.tar.gz` e `.zip`, con `SHA256SUMS`; le librerie condivise oneAPI/CUDA sono incluse, senza patchelf.
- `rustico quantize --experts autoround`: checkpoint AutoRound W4A16 (GPTQ int4 g128) → GGUF con esperti Q4_0 (conversione esatta, scale di gruppo ripetute), matvec Q4_0 su SYCL; blocco MTP letto dal checkpoint (`enorm`/`hnorm` hanno il +1; accettazione 9% → 32%). Perplexity +1,56% rispetto al GGUF Q4_K (`docs/bench/2026-12-19-autoround-q4_0.md`).
- SYCL: combine+norm+q8_1 delle hyper-connection fuso (bit identico, +0,5%), 8 lane per riga nelle forme degli esperti (verifica a 8 righe −12%), `RUSTICO_SYCL_NO_HC_FUSE=1` per confrontare.
- Il decoding greedy sceglie l'argmax sul dispositivo: decode semplice (+15%, 64,8–66,7 → 75,4–75,6 tok/s sulla B60), verifica speculativa (+28% con `--spec ngram`) e bozze MTP (+16%) non scaricano più i logit; `RUSTICO_VERIFY_LOGITS=1` / `RUSTICO_MTP_LOGITS=1` ripristinano il percorso con i logit. Stesso testo greedy.
- `tests/model_compare.rs` (due GGUF su wikitext: perplexity, top-1, KL), `tools/xmx-probe/` (sonda XMX/joint_matrix, più lenta del dp4a: risultato negativo documentato).
- `docs/piano-xenithium.md` §7–8: stato, risultati negativi, ricette di misura e piano operativo (E0–E6) per i kernel ESIMD grandi.
- `/v1/embeddings` (stato nascosto dell'ultimo token del modello di chat; misurato: discrimina poco) e `/v1/rerank` (giudizio sì/no per documento; nella prova ha messo per primo il documento giusto). `Forward::forward_embed`, `Client::embed`, `Logits::Hidden`.
- Output strutturato: `response_format` (`json_schema`, `json_object`), `json_schema` e `grammar` (GBNF) di llama.cpp su entrambi gli endpoint di completion; i token che non possono continuare la grammatica vengono tolti prima del campionamento, quindi l'output è valido per costruzione. Un convertitore da JSON schema a GBNF per le parole chiave usuali, errori come 400. Circa 64 tok/s sulla B60 con Q4_K quando lo stato è già noto. In più: un test sui quattro livelli di reasoning effort.
- Dashboard: carica/scarica il modello a mano (`GET /api/model`, `POST /api/model/load|unload`) e `--idle-unload SECONDI` per liberare RAM e memoria del dispositivo dopo quel tempo senza lavoro; una richiesta che arriva a modello scaricato lo ricarica e aspetta. Il playground segue una generazione che non ha avviato (`GET /api/requests/{id}/live`); il tasto Refresh è allineato al suo menu.
- `rustico quantize`: checkpoint BF16 safetensors → GGUF con un GGUF modello per nomi e metadati, `--preset b60|keep`, `--type NOME=TIPO`, `--verify`; quantizzatori Q8_0/Q4_K/Q5_K/Q6_K identici byte per byte a ggml (senza imatrix) e scrittore GGUF in streaming. Sulla Arc Pro B60 il file con esperti Q4_K fa 70,9 tok/s in decode (IQ3_XXS: 65,6).
- Backend SYCL per Intel Arc / Xe2 (M13, `--features sycl`, `--sycl N`): tutto il modello sul dispositivo, matvec a prodotti interi per ogni tipo quantizzato, slot degli esperti raggruppati per esperto nei batch, GEMM a tile per il prefill; circa 66 tok/s in decode e 510 tok/s in prefill su una Arc Pro B60 con il modello IQ3_XXS.
- Drafter a blocchi DFlash 2: `rustico convert-dflash` (safetensors → GGUF) e `--spec dflash2 --drafter FILE`; l'output greedy è identico con e senza; circa ×1,9 sul codice con `--spec-force`, più lento su chat e prosa.
- `rustico bench --verify N --verify-text FILE`: costo della passata di verifica alimentata con un testo vero.
- Dashboard: il limite di output del playground parte da 8192 token; una risposta in corso continua in streaming quando cambi pagina e la ritrovi al ritorno; la pagina Logs mostra cosa sta facendo ogni slot (prefill con percentuale e velocità, o decode con velocità e contesto usato).
- Backend Vulkan (in sviluppo, M12): crate `rustico-vulkan`, `rustico hw` elenca i dispositivi con `--features vulkan`; matvec Q8_0 verificato su Intel Arc Pro B60.
- Chat template e reasoning come llama.cpp: `--chat-template[-file]`, `--chat-template-kwargs`, `--reasoning`, `--reasoning-effort`, `--reasoning-format`, `--reasoning-budget[-message]` (anche per richiesta), `reasoning_content` nelle risposte e budget di pensiero con chiusura forzata di `</think>`.
- Vision (sperimentale; encoder su GPU con ripiego CPU, `--cpu` per forzarlo): crate `rustico-vision` (config mmproj, preprocessing Pillow-exact, encoder CPU f32 verificato contro llama.cpp), `rustico describe`, `rustico serve --mmproj` con parti `image_url` (URL `data:`) nelle chat.
- `rustico serve --profile chat|coding|agent|batch` e `rustico profiles`.
- Suggerimenti online (`/api/advice`, scheda nella dashboard) dalle richieste reali.
- `rustico tune`: candidati dal planner, misura su un carico sintetico del profilo, verdetto con margine di rumore.
- OpenAI `tool_calls` dalla sintassi tool nativa del modello (Qwen4 emette blocchi <function=name> con gli argomenti, chiusi da </function>): le chat con `tools` restituiscono chiamate strutturate (`message.tool_calls`, in streaming `delta.tool_calls`, `finish_reason: "tool_calls"`) invece della sintassi grezza dentro `content` (ADR-007).

## [0.1.0] — 2026-12-11

Prima versione completa del motore.

### Aggiunto
- Lettura GGUF (anche split), tokenizer BPE e chat template di Qwen4-35B-A3B, riferimento CPU f32.
- Backend CUDA con offloading degli esperti MoE (cache VRAM, esperti mancanti sulla CPU), KV cache
  paginata e quantizzata, Engram, attenzione sparsa, DeltaNet.
- Server OpenAI-compatibile (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming,
  logprobs), scheduler a slot con prefix cache RAM + disco, `/slots` e `/cache/stats`.
- Decoding speculativo (n-gram e MTP, solo greedy, attivo se conviene al modello di costo).
- Dashboard e playground integrati (`/`), metriche Prometheus (`/metrics`), `/api/stats`.
- Router verso altri motori (`router.toml`): fallback, retry, health check, circuit breaker,
  `rustico serve --router` e `rustico router`.
- Immagine Docker (`docker/Dockerfile`, utente non root, volumi `/models` e `/cache`,
  `HEALTHCHECK`) e `docker/compose.yaml`.

### Noto
- Il decoding speculativo non accelera su questo hardware (verifica ≈ n × decode, vedi PROGRESS D-040).
- Gli upstream del router sono solo `http://`.
