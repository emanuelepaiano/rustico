# Changelog

*Italiano · [English](CHANGELOG.md)*

Formato [Keep a Changelog](https://keepachangelog.com/it/1.1.0/), versioni [SemVer](https://semver.org/lang/it/).
La versione è quella di `[workspace.package]` in `Cargo.toml` (mostrata da `rustico --version`).
Finché la versione maggiore è 0 l'API HTTP e i flag possono cambiare tra versioni minori.

## [Non rilasciato]

### 🖥️ Senza GPU
- 🐎 **`--cpu` ora è utilizzabile**: un backend nuovo lavora sui pesi quantizzati così come sono, con tutti i token di un batch insieme. Qwen4 35B Q4_K su un portatile a 8 core: generazione **0,78 → 7,1–7,4 tok/s**, prompt breve **0,68 → 16–22 tok/s**, prompt da 256 token 44 tok/s; `serve --spec mtp` aggiunge circa il 10%, con lo stesso testo. `docs/bench/2026-12-25-cpu-only.it.md`.
- 🧮 Kernel AVX-512 VNNI per Q4_K, Q5_K e Q6_K, identici bit a bit agli scalari; li usa anche il percorso ibrido con GPU per gli esperti sulla CPU (RTX 3060 6 GB, Q4_K: **14,8 → 18 tok/s**).
- 🛠️ `rustico bench --cpu` e `rustico perplexity --fast`. Il riferimento f32 resta con `RUSTICO_CPU_REFERENCE=1`.

## [0.4.0] — 2026-12-24

### 🐿️ Nuovo modello: Mistral NemoChonk Nano 95B-A7B (Preview)
- 🎉 **Una seconda architettura, su CUDA, SYCL e Vulkan**: il MoE da 95B di Mistral (7B attivi) gira su una sola scheda da 24 GB dividendo i suoi **44,6 GiB di esperti** tra dispositivo e RAM. `rustico serve` e `rustico run`, verificati contro llama.cpp (**top-1 13/13**, e **24/24** su un contesto di 3.010 token).
- 📦 **`rustico convert-nemochonk`**: dai safetensors di Mistral direttamente a GGUF, con gli esperti MXFP4 lasciati come sono.
- 🧭 **Esperti che seguono il testo**: sul dispositivo restano gli esperti che servono *adesso*, non quelli scelti al caricamento. Sulla Arc Pro B60, cinque testi diversi: **26,8 → 29,6 tok/s (+10%)**, usi degli esperti sul dispositivo **48% → 68%**. `--expert-cache 0` lo spegne.
- ⚡ **Speculazione n-gram (`--spec ngram`)**: testo greedy identico a quello senza; codice sulla B60 **31 → 37–45 tok/s** quando le statistiche d'uso sono adatte al testo.
- 💾 **Esperti più grandi della RAM**: i più usati si leggono in RAM al caricamento, gli altri si chiedono al disco appena il router li sceglie. Prima risposta su un portatile con 6 GB di VRAM e 38 GB di RAM: primo token **14,3 → 4,9 s**, **5,9 → 8,7 tok/s**; il caricamento dura 13–20 s in più.
- 🧮 **Kernel CPU per gli esperti MXFP4** (AVX2 e AVX-512, quattro righe alla volta), eseguiti mentre il dispositivo fa il resto del layer.
- 🛠️ Ragionamento (`[THINK]`), chiamate agli strumenti (`[TOOL_CALLS]`) e `reasoning_effort` di Mistral nell'API OpenAI.

### 🚀 Prestazioni CUDA (NVIDIA RTX 3060 12 GB · `sm_86`)
- 🏎️ **Meno attese della GPU in decode**: con MTP, testo nuovo **65–70 → 72–78 tok/s** con IQ3_S e **55–57 → 61–62 tok/s** con Q4_K_M, eseguendo l'esperto condiviso mentre l'host instrada e avviando gli esperti CPU accanto ai lanci sulla GPU.
- ✍️ **Bozze lunghe dal testo della richiesta (`--draft-max 48`)**: riscrivere uno script cambiando un nome passa da **107 → 202 tok/s** (IQ3_S) e da **92 → 144 tok/s** (Q4_K_M); il testo nuovo resta invariato.
- 🧠 **Tutti gli esperti in VRAM quando il piano ha spazio**: da circa 16 GB con IQ3_XXS il percorso ibrido non serve più (dal planner di memoria; non ancora misurato su una scheda così).

### 🔥 Prestazioni SYCL (Intel Arc Pro B60 24 GB)
- 📚 **Prefill 2× più veloce su testo vero, mai letto**: 2,4k token **562 → 1.186 tok/s**, 11k token **614 → 1.202 tok/s**, 46k token **596 → 1.088 tok/s**. Le righe Engram si leggono in anticipo dal disco e l'attenzione sparsa oltre i 2.048 token gira su XMX.
- 💨 **Prime risposte più rapide**: decode **+10–23%** sul codice e **+16–18%** sulla prosa alla prima richiesta.

### 🌋 Vulkan
- ↩️ **Ritorno indietro da una bozza rifiutata da 43–49 ms a 2,4 ms** (12 layer), con l'arg-max sul dispositivo; righe Engram lette in anticipo (prefill **+8–16%**).

### 🛡️ Affidabilità
- 🧯 **"CUDA out of memory" non blocca più il server**: se un altro programma occupa parte della GPU, rustico cede esperti in cache e ricomincia il prompt.
- ⏯️ **Le risposte riprendono**: una risposta interrotta a metà per mancanza di memoria del dispositivo continua dal punto in cui era; il client vede solo una pausa.
- 🔧 **Chiamate agli strumenti lette come le scrivono davvero agenti e modelli**: i valori che citano codice o chiamate intere restano interi, gli argomenti prendono i tipi dichiarati dagli strumenti, `tool_choice` è rispettato, una chiamata troncata nella cronologia non fa più fallire la richiesta e i tag nativi non finiscono più nella risposta.
- 🔒 **Playground**: non mostra più le generazioni avviate da altri client.
- 📝 **Log**: gli avvisi e gli errori interni, comprese le richieste fallite, vanno su stderr e quindi in `/api/logs`.
- 🐛 `serve` con NemoChonk indica il dispositivo su cui gira davvero, e la build senza GPU funziona di nuovo.
- 🐛 Corretti un crash intermittente di SYCL all'avvio (enumerazione concorrente dei dispositivi) e un risveglio mancato nel pool di thread della CPU.

### 🐳 Docker
- 🆕 **`docker/compose.qwen4.yaml`**: Qwen4 su una scheda NVIDIA da 12 GB con le opzioni più veloci misurate, 128k di contesto e statistiche degli esperti salvate all'arresto.
- ⚙️ **Default più veloci in `docker/compose.yaml`**: speculazione MTP e `--pre-fault` attivi, `RUSTICO_CPU_SPIN_US=0` contro il throttling dei portatili, 32k di contesto su Intel; nuove variabili `CACHE_TYPE_K`, `PREFIX_CACHE_RAM`, `SPEC` e `SYCL_AOT`.
- 🧩 L'immagine Intel ora contiene `librsycl_xl.so`, i kernel ESIMD/DPAS.

### ⚠️ Buono a sapersi
- NemoChonk è un modello **in anteprima** e i suoi esperti vogliono RAM: con 24 GB di VRAM circa 26 GiB restano in RAM, quindi 38 GB bastano appena. Con 6 GB di VRAM gira, leggendo in parte dal disco.
- Con `--spec`, NemoChonk tiene gli esperti scelti al caricamento, così il testo resta identico. Senza, gli esperti si spostano e la stessa domanda può avere una risposta leggermente diversa.
- NemoChonk accetta solo `--expert-cache 0`; gli altri valori sono rifiutati (per la dimensione c'è `--vram-budget`).
- La testa MTP di NemoChonk non è usata: misurata, farebbe guadagnare meno del 20%.

### 📦 Pacchetti
`.deb`, `.tar.gz` e `.zip` per `cpu`, `cuda` e `sycl` (Linux x86_64). I driver della GPU (CUDA, Intel Level Zero/OpenCL) non sono inclusi. Checksum in `SHA256SUMS`.

## [0.3.7] — 2026-12-21

### 🚀 Prestazioni CUDA e Hybrid CPU/GPU (NVIDIA RTX 3060 Laptop 6 GB · `sm_86`)
- 🚀 **Decode fino a 61–63 tok/s (+82% rispetto alla baseline)** su `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`: il decode plain sale da **31,0 → 50,0–55,1 tok/s** (`+60–66%`), e con `--spec mtp --spec-force` raggiunge **56,5 tok/s mediani / 61,0 tok/s di picco** (`3/3` output greedy bit-identici MD5, ~83% di Strata su GGUF standard).
- ⚡ **Prefill su prompt lunghi 3,85× più veloce**: prefill MoE layer-major (fino a 8192 token), `PrefillRing`, `moe_route_f32` su GPU e `StagerPool` portano il prefill da 7,4k token da **253,7 → 881–978 tok/s** e `pp512@4k` da **352 → 731 tok/s (2,07×)**, con sicurezza VRAM a 64k verificata a **5,59 GB (0 OOM)**.
- 🔥 **Verifica speculativa multi-token (`r = 0,32`)**: `vec_dot_multi` decode-once su tutti gli 11 tipi quantizzati, `mmvq_grouped_multi`, kernel fusi `hc_combine_rms_norm` + `swiglu_q8_1` (−238 lanci/tok), AVX-512 multi-token decode-once e `ThreadPool` a 1 barriera su 8 core con host partecipante abbattono `verify k=1..4` da **100,6 → 51,1 ms**; rollback O(1) con DeltaNet lazy + `truncate_attention` da **26 → 0,2 ms (−99,2%)**.
- 🧠 **Draft head MTP veloce a 0 MiB extra e cache ibrida più intelligente**: `matmul_draft_top_k` su sub-vocabolario 65k (0 MiB di VRAM aggiuntiva), budget ibrido su `blk.40` (+280 slot esperti in VRAM: 51 → 58/layer), ammissione cache anti-thrashing, `UploadWorker` pinned su aux e `--spec-min-p 0.5` automatico su GPU ibride (con regola d'arresto esatta prefix-measurable `max_x q(x) < min_p` in MTP campionato — zero bias via sampling di Leviathan).
- ❄️ **Stabilità termica su laptop e TTFT istantaneo (`--pre-fault`)**: il default `RUSTICO_CPU_SPIN_US=0` riduce il carico CPU dal **400% → 217%** (eliminando il throttling termico su run prolungate da 1.500 token in Playground a `temp=0.7`: **54,5 tok/s** medi / **63,2 di picco** con `--ctx 8192`, **50,9 tok/s** stabili con `--ctx 64000 --cache-type-k q4_0`, **1,94× llama.cpp**); il nuovo flag `--pre-fault` (`MADV_WILLNEED` + page touch sequenziale) riduce il TTFT a freddo da **4,94 → 0,72 s**.

### 🚀 Prestazioni SYCL e Speculative Decoding (Intel Arc Pro B60 24 GB · Xe2 / ESIMD XMX)
- 🚀 **Decode plain fino a 98,0 tok/s** a caldo (**96,2 tok/s** mediani su `AutoRound-Q4_0`, superando i 94,6–96,2 tok/s di Xenithium) e **prefill ESIMD XMX/DPAS a 2.233 tok/s** (`pp1024`), con `moe_dpas` che esegue tutti i 40 layer MoE in **2,10 ms**.
- ⚡ **MTP e Prompt-Lookup ibrido fino a 166 tok/s**: `--spec mtp --spec-force` raggiunge **122,5 tok/s mediani** (**165,5 / 166,1 di picco** su codice, **126,3 / 128,1 di picco** su prosa, `3/3` output greedy bit-identici MD5) grazie alla draft head W4G128 a 1 stadio (`131k` + 128 token speciali, `draft_ms = 0,94 ms`), `truncate_attention` O(1) e `MtpState::cached_last`.
- 🔥 **Speculative Sampling esatto di Leviathan a `temp=0.7`**: con i default del Playground (`temp=0.7, top_p=0.95, top_k=40`) raggiunge **122,4–133,0 tok/s (+64–79% rispetto ai 74,5 tok/s plain)** e **141,4–142,4 tok/s** a `temp=0.0`, senza alcun bias statistico.

### 👁️ Vision, Multimodale e Dashboard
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
- Dashboard: carica/scarica il modello a mano (`GET /api/model`, `POST /api/model/load|unload`) e `--idle-unload SECONDI` per liberare RAM e memoria del dispositivo dopo quel tempo senza lavoro; una richiesta che arriva a modello scaricato lo ricarica e aspetta. `GET /api/requests/{id}/live` segue in diretta una generazione in corso; il tasto Refresh è allineato al suo menu.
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
