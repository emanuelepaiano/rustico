# Piano di Sviluppo — `rustico` Piattaforma Multi-Modello MoE & Compatibilità Client Agentic

- **Data:** 2026-12-21
- **Branch:** `feature/platform-multimodel-roadmap` (staccato da `develop` @ `ed2c227`)
- **Obiettivo:** trasformare `rustico` da motore single-model `qwen4exp` a **sostituto completo di `llama-server` + `llama-swap`** per modelli MoE (CUDA, SYCL, Vulkan, CPU — escluso multi-GPU tensor-parallel per ora), pienamente compatibile con:
  - **Claude Code** (API Anthropic nativa `/v1/messages` + prompt caching + thinking + tool calling);
  - **OpenCode**, **Goose**, **DeepSeek Harness (`dsh`)** (API OpenAI agentic completa, tool calling multi-dialetto, `tool_choice`, `reasoning_content`, `max_completion_tokens`);
  - **OpenWebUI** (multimodale, metadati `/v1/models`, richieste concorrenti di titolo/tag senza sporcare la prefix cache, embedding/reranker nello stesso server);
  - **Gestione multi-modello via `config.yaml`** in stile `llama-swap` (retrocompatibile al 100% con l'attuale `rustico serve --model ...`).

---

## 1. Stato di partenza (cosa c'è già in `rustico`)

| Componente | Stato attuale | Gap da colmare |
|---|---|---|
| Chat template (`rustico-tokenizer/src/chat.rs`) | MiniJinja + `pycompat`, legge `tokenizer.chat_template` dal GGUF, override CLI | Aggiungere `role: "tool"`, `tool_call_id`, `developer` → `system`, preservazione/stripping `reasoning_content` per dialetto |
| Tool calling (`rustico-server/src/toolcalls.rs`) | Parser streaming solo per sintassi Qwen4 `<function=…><parameter=…>` | Multi-dialetto (Hermes/Qwen3 `<tool_call>`, DeepSeek `<｜tool▁calls▁begin｜>`, Mistral/Llama, JSON fallback), `tool_choice` (`required`/`none`/funzione forzata), `parallel_tool_calls`, `finish_reason: "tool_calls"` |
| API HTTP (`rustico-server/src/{lib.rs,api.rs}`) | OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/models`, `/slots`, `/metrics`, UI | Manca **Anthropic `/v1/messages` + `/v1/messages/count_tokens`**, `max_completion_tokens`, CORS configurabile, metadati ricchi per OpenWebUI |
| Lifecycle & Router (`lifecycle.rs`, `router.rs`) | `ModelControl` (1 modello con load/unload/idle) + reverse proxy `router.toml` | Manca **Model Manager multi-modello** con `config.yaml` stile `llama-swap` (gruppi mutuamente esclusivi / co-residenti, swap automatico su `"model"`, TTL, hot-reload, salvataggio stats prima dell'unload) |
| Architetture (`rustico-model/src/`) | Solo `qwen4exp` (DeltaNet + QSA + HC + Engram + MoE + MTP) | Aggiungere astrazione multi-architettura (`AnyModel`) + **Qwen3-MoE / Qwen3.5-MoE**, **DeepSeek-V2/V3/R1 (MLA + MoE)**, **Mixtral / GPT-OSS**, e densi piccoli per embedding/reranker |
| Vision (`--mmproj`) | Funziona su Qwen4 | Prefix cache su immagini + MTP dopo immagine + vision per Qwen3-VL / altre famiglie |

---

## 2. Roadmap a Fasi (`P1` → `P5`)

Le fasi sono ordinate per **massimo valore immediato**: già al termine di `P1 + P2` puoi usare `rustico` con **Claude Code, OpenCode, Goose, `dsh` e OpenWebUI** su Qwen4; con `P3` hai il **`config.yaml` stile `llama-swap`**; con `P4` sblocchi **tutti i principali modelli MoE** riusando i kernel CUDA/SYCL/AVX-512 già ottimizzati.

---

### Fase P1 — Compatibilità Agentic OpenAI (`OpenCode`, `Goose`, `dsh`, `OpenWebUI`)

Obiettivo: eliminare ogni attrito con i client agentic OpenAI-compatible e con OpenWebUI.

- **P1.1 — Parser Tool-Call multi-dialetto (`crates/rustico-server/src/toolcalls.rs`)**:
  - Introdurre `enum ToolDialect { Qwen4, HermesJson, DeepSeek, Mistral, Auto }`:
    - `Qwen4`: `<function=name><parameter=k>v</parameter></function>` (attuale);
    - `HermesJson` (Qwen2.5/3, Hermes, molti fine-tune): `<tool_call>{"name":…,"arguments":…}</tool_call>`;
    - `DeepSeek` (DeepSeek-V3/R1, `dsh`): `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>name\n```json\n{…}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>`;
    - `Auto`: rilevamento automatico da `tokenizer.chat_template` e architettura GGUF, sovrascrivibile da CLI/YAML (`tool_parser`).
  - Garantire streaming SSE rigoroso OpenAI: `delta.tool_calls` con `index`, `id` (`call_<uuid>`), `type: "function"`, `function: { name, arguments }` incrementale, e `finish_reason: "tool_calls"` (mai `"stop"` se sono state emesse tool call).
  - Supportare `parallel_tool_calls` (più chiamate nello stesso turno con `index: 0, 1, 2…`).

- **P1.2 — `tool_choice` completo e vincolo GBNF (`crates/rustico-server/src/{api.rs,lib.rs}`, `crates/rustico-engine/src/grammar.rs`)**:
  - `tool_choice: "none"`: disabilita parsing tool e (opzionale) non passa `tools` al template;
  - `tool_choice: "auto"`: comportamento standard;
  - `tool_choice: "required"` e `tool_choice: {"type": "function", "function": {"name": "X"}}`: genera una grammatica GBNF che vincola il modello ad emettere una chiamata valida nel dialetto attivo (e per funzione forzata vincola nome + JSON schema dei parametri).
  - Supporto `strict: true` su `function.parameters` (compilazione JSON schema → GBNF già presente in `rustico-engine`).

- **P1.3 — Messaggi, `reasoning_content` e campi OpenAI moderni (`api.rs`, `chat.rs`, `reasoning.rs`)**:
  - `max_completion_tokens` (alias prioritario di `max_tokens`, usato da OpenAI SDK v1+/OpenCode/Goose);
  - Ruolo `"developer"` mappato automaticamente a `"system"` se il template non gestisce `"developer"`;
  - Gestione completa messaggi `role: "tool"` (`tool_call_id`, `name`, `content` stringa o array di blocchi testo) e messaggi `assistant` con `tool_calls` + `reasoning_content` nei turni successivi (essenziale per `dsh` e DeepSeek-R1/Qwen4 thinking multi-step!);
  - Supporto `stream_options: {"include_usage": true}` coerente anche con tool calls e thinking.

- **P1.4 — Rifiniture dedicate a `OpenWebUI`**:
  - `/v1/models` arricchito con metadati (`owned_by`, `context_length`, `capabilities: { vision, tools, reasoning, embeddings }`, `status: loaded|unloaded`);
  - Header CORS configurabili (`--cors-origin`, default `*` per uso locale OpenWebUI in browser/Docker);
  - **Isolamento richieste ausiliarie OpenWebUI**: OpenWebUI invia in parallelo chiamate brevi per generare titolo chat, tag e follow-up; con `--parallel 1` o prefix cache, evitare che una richiesta di titolo da 60 token evitti lo slot caldo della conversazione principale da 16k token (protezione dello slot con prefisso più lungo / LRU pesato per lunghezza);
  - Prefix cache RAM funzionante anche su conversazioni con immagini (hash del contenuto immagine già supportato in `prefix_cache_keys_images_by_content` → completare persistenza/skip pulito su L2 disco e fallback plain se MTP attivo sul turno con immagine).

- **Accettazione P1**: test automatici su payload reali OpenWebUI, OpenCode, Goose e `dsh` (multi-turno con tool calls paralleli + `tool_choice: required` + `reasoning_content` + streaming SSE); test manuale live con OpenWebUI + OpenCode + Goose.

---

### Fase P2 — Endpoint Anthropic Nativo (`/v1/messages`) per `Claude Code`

Obiettivo: collegare **Claude Code** direttamente a `rustico` (`ANTHROPIC_BASE_URL=http://127.0.0.1:8182 ANTHROPIC_API_KEY=local claude --model ...`) senza proxy esterni (niente LiteLLM / claude-code-router).

- **P2.1 — Route & Autenticazione Anthropic (`crates/rustico-server/src/anthropic.rs`)**:
  - `POST /v1/messages` (streaming SSE e non-streaming JSON);
  - `POST /v1/messages/count_tokens` (usa `Tokenizer` locale, risposta immediata `{ "input_tokens": N }`);
  - Accetta `x-api-key` e `anthropic-version` (oltre a `Authorization: Bearer`);
  - Mappatura errori nel formato Anthropic (`{"type":"error","error":{"type":"invalid_request_error|overloaded_error|…","message":…}}`).

- **P2.2 — Traduzione richieste Anthropic → motore `rustico`**:
  - `system` (stringa o array di `{type:"text", text, cache_control}`) → messaggio `system` + tagging dei punti `cache_control: {"type":"ephemeral"}` per forzare un checkpoint nella **prefix cache L1/L2** di `rustico`;
  - `messages`: traduzione di tutti i content block Anthropic:
    - `text`, `image` (`base64` media_type → data-URL per `vision.rs`),
    - `tool_use` (`id`, `name`, `input` JSON → `tool_calls` nel formato del template),
    - `tool_result` (`tool_use_id`, `content` testo/blocchi, `is_error` → `role: "tool"`),
    - `thinking` (`thinking`, `signature` → `reasoning_content` preservato se richiesto);
  - `tools` (`name`, `description`, `input_schema`) + `tool_choice` (`auto`, `any` → `required`, `tool` → funzione forzata, `none`);
  - `thinking: {"type": "enabled", "budget_tokens": N}` → abilita `enable_thinking: true` e applica un **budget di token** sul blocco `<think>…</think>` (al raggiungimento di `N` token inietta `</think>\n` o forza la chiusura del thinking, così il modello non brucia l'intera risposta a pensare!).

- **P2.3 — Streaming SSE Anthropic e Metriche Prompt Cache reali**:
  - Emissione fedele della sequenza eventi SSE Anthropic:
    1. `event: message_start` (con `usage`: `input_tokens`, **`cache_read_input_tokens`** dai token serviti dalla prefix/slot cache di `rustico`!, **`cache_creation_input_tokens`** dai nuovi blocchi salvati);
    2. `event: content_block_start` / `content_block_delta` / `content_block_stop` per ogni blocco (`thinking` → `thinking_delta`, `text` → `text_delta`, `tool_use` → `input_json_delta` incrementale);
    3. `event: message_delta` (`stop_reason`: `"end_turn"`, `"tool_use"`, `"max_tokens"`, `"stop_sequence"`; `usage.output_tokens`);
    4. `event: message_stop` + `event: ping` periodico durante prefill lunghi (evita timeout client di Claude Code su prompt da 32k–64k!).
  - Propagazione della cancellazione (`Ctrl-C` in Claude Code droppa lo stream → cancella subito lo slot nello scheduler).

- **Accettazione P2**: test di protocollo SSE Anthropic (validazione schema di ogni evento) + sessione reale con **Claude Code** (lettura file, grep, edit, bash tool multi-step, verifica cache hit su turni successivi, `Ctrl-C`).

---

### Fase P3 — Multi-Modello in stile `llama-swap` (`--config models.yaml`)

Obiettivo: mantenere al 100% l'uso singolo attuale (`rustico serve --model …`) e aggiungere `rustico serve --config models.yaml` per gestire **più modelli locali (e opzionali upstream esterni)** con swap automatico, gruppi VRAM, TTL e dashboard unificata.

- **P3.1 — Configurazione YAML (`crates/rustico-cli/src/config_yaml.rs`, dipendenza `serde_yaml` o `serde_yml`)**:
  - Schema pulito ispirato a `llama-swap` (esempio completo in `docs/config.example.yaml`):
    - `server`: `host`, `port`, `api_key`, `cors_origin`, `cache_dir`, `default_ttl_s`;
    - `groups`: definisce pool di risorse con `swap: true|false` (es. `rtx3060`: `swap: true`, massimo 1 modello alla volta in 6 GB; `arc-b60`: `swap: true`, 1 modello grande in 24 GB; `cpu-aux`: `swap: false`, embedding/reranker sempre residente);
    - `models`: per ogni `model_id` (es. `qwen4-35b-a3b`, `qwen3-coder-30b`, `deepseek-v3-lite`, `bge-m3`):
      - `model` (path GGUF), `splits` (opzionale), `mmproj` + `vision_cache_mb` (opzionale, abilita vision multimodale sul modello), `group`, `aliases: [...]` (supporta nomi con `/` come `"vision/qwen4-35b-a3b"`);
      - `routes`: alias virtuali con prefisso/rotta (es. `"coding/qwen4-35b-a3b"`, `"chat/qwen4-35b-a3b"`) che puntano allo **stesso modello già carico** (**zero swap VRAM**) applicando default di richiesta dedicati (`temperature`, `top_p`, `enable_thinking`, `tool_parser`, `system_prompt` opzionale);
      - `backend: cuda|sycl|vulkan|cpu`, `device: 0`, `ctx`, `parallel`, `cache_type_k/v`, `kv_offload`;
      - `spec`, `spec_force`, `spec_min_p`, `pre_fault`, `expert_stats`, `engram_stats`;
      - `chat_template_file`, `reasoning_format`, `tool_parser`, `default_thinking`;
      - `ttl_s` (scaricamento automatico dopo inattività), `pinned: true|false` (precaricato all'avvio, mai evitto);
    - `upstreams`: sezione opzionale (unifica `router.toml`) per instradare modelli non locali verso `llama-server` / Ollama / vLLM / API cloud.
  - Validazione statica all'avvio (`rustico config check --config models.yaml`): controlla file GGUF esistenti, gruppi validi, alias univoci, e stima VRAM per ogni modello via `rustico_moe::plan`.

- **P3.2 — `ModelManager` & Swap pulito della VRAM (`crates/rustico-server/src/manager.rs`)**:
  - Estende `lifecycle.rs` da 1 modello a N modelli registrati (`HashMap<ModelId, ManagedModel>`):
    - **Swap deterministico in-process**: prima di caricare un modello B nello stesso gruppo `swap: true` del modello A:
      1. Rifiuta nuove code su A e attende il completamento delle richieste in-flight (con `drain_timeout_s`);
      2. Salva automaticamente `expert_stats` e `engram_stats` di A su disco;
      3. Droppa `Scheduler` + `Model` + `Backend` (liberando `MemPool`, `WeightArena`, contesto/buffer VRAM) e verifica VRAM libera prima di allocare B;
      4. Carica B (con `--expert-stats` warm-up e `--pre-fault` se abilitati) e avvia il suo `Scheduler`.
    - **Coalescing delle richieste concorrenti durante lo swap**: se 3 richieste per B arrivano mentre B sta caricando, attendono tutte sullo stesso `Notify` (un solo load, nessuna race condition).
    - **Zero regressioni single-model**: `rustico serve --model ...` costruisce internamente un `ModelManager` con 1 modello `pinned: true` — stesso identico comportamento e prestazioni attuali.

- **P3.3 — API Gestione & Dashboard Multi-Modello (`web/`, `rustico-server/src/lib.rs`)**:
  - `/v1/models` espone tutti i modelli configurati (+ alias) con stato live (`loaded`, `loading`, `unloaded`);
  - `/api/models` (stato dettagliato, gruppo, VRAM usata, ultimo utilizzo, TTL residuo), `POST /api/models/load` e `POST /api/models/unload` con body JSON `{"model": "coding/qwen4-35b-a3b"}` (così i nomi con `/` non richiedono percent-encoding), `POST /api/config/reload` (hot-reload di `models.yaml` senza riavviare il server);
  - **Dashboard + Playground**: menu a tendina per selezionare qualsiasi modello configurato (triggerando lo swap automatico), badge `loaded/unloaded`, barre VRAM per gruppo/GPU, tasti Load/Unload.

- **Accettazione P3**: swap automatico A → B → A su RTX 3060 6 GB senza leak di VRAM (verifica picco VRAM identico dopo 10 swap consecutivi!), salvataggio/ripristino stats automatico, richieste parallele durante lo swap, hot-reload YAML, compatibilità 100% CLI esistente.

---

### Fase P4 — Architetture Multi-MoE in `rustico-model` (oltre `qwen4exp`)

Obiettivo: supportare i principali modelli MoE GGUF moderni riusando **tutti i kernel già ottimizzati** (`mmvq`, `mmq`, `moe_route_f32`, `ExpertCache`, `PrefillRing`, `UploadWorker`, AVX-512 multi-token decode-once, SYCL `moe_dpas`/`W4G128`, KV paginato `q8_0`/`q4_0`).

- **P4.0 — Astrazione Multi-Architettura (`crates/rustico-model/src/`)**:
  - Introdurre `enum Arch { Qwen4Exp, Qwen3Moe, Qwen3Next, DeepSeek2, Mixtral, Dense }` rilevato da `general.architecture` nei metadata GGUF;
  - Introdurre `enum LoadedModel<'m, B: Backend>` (dispatch statico senza trait-object overhead sul percorso caldo!) che espone la stessa interfaccia `forward`, `forward_layer_major`, `verify`, `spec_begin/rollback/commit`, `mtp_*`, `checkpoint/rewind`, `moe_layers()` verso `rustico-engine` e `rustico-cli`;
  - Generalizzare `rustico-moe::plan` per pianificare qualsiasi `Arch` (con/senza Engram, con/senza DeltaNet, con/senza MLA, con/senza shared expert).

- **P4.1 — `Qwen3-MoE` e `Qwen3.5-MoE` (`qwen3moe`, `qwen3next`)** — *massimo ROI, ~90% codice già pronto*:
  - Copre **Qwen3-30B-A3B**, **Qwen3-Coder-30B-A3B**, **Qwen3-235B-A22B**, **Qwen3.5-MoE**;
  - Aggiungere `Backend::gqa_attention` (standard Grouped-Query Attention densa/flash sul KV paginato `q8_0`/`q4_0` già esistente — è letteralmente una semplificazione di `sparse_attention` senza indexer!);
  - Layer standard residual (`x += attn(norm(x))`, `x += moe(norm(x))`), Q/K RMSNorm (già presente), router softmax top-k con `norm_topk_prob` (già in `moe_route_f32`), `qwen3next` riusa il Gated DeltaNet già implementato;
  - **Risultato**: Qwen3-Coder-30B-A3B (IQ3/Q4) gira su RTX 3060 6 GB con cache esperti adattiva + AVX-512 multi-token + prefill layer-major + `rustico-sycl` sulla B60!

- **P4.2 — `DeepSeek-V2 / V3 / R1` & `GLM-4.5-Air` (`deepseek2` — MLA + MoE)**:
  - Necessario per lavorare nativamente con **DeepSeek Harness (`dsh`)** e la famiglia DeepSeek/GLM MoE;
  - Aggiungere blocco **MLA (Multi-head Latent Attention)**: compressione KV a bassa dimensione (`kv_a_proj_with_mqa`, `kv_a_layernorm`, `kv_b_proj`), query compressa (`q_a_proj`, `q_b_proj`), RoPE decoupled (`nope` + `rope`), cache del solo vettore latente compresso `c_KV` + `k_R` (enorme risparmio VRAM sui contesti lunghi!);
  - Routing MoE **sigmoid + `exp_probs_b` bias + group-limited top-k** + `routed_scaling_factor` + shared experts;
  - Supporto MTP nativo di DeepSeek-V3/R1 (stesso schema `blk.{n_layer}` già gestito!).

- **P4.3 — `Mixtral` / `GPT-OSS` (`llama`/`mixtral`/`gpt-oss` MoE)**:
  - Standard GQA + MoE (con/senza shared expert), Sliding Window Attention (SWA) nel KV paginato, attention sinks (per GPT-OSS-20B/120B), e supporto opzionale quant `MXFP4`.

- **P4.4 — Modelli Densi Compatti (`llama` / `qwen2` / `qwen3` / `bert` embedding)**:
  - Una volta presente `gqa_attention` (da P4.1), un modello denso (0.6B–8B) riusa gli stessi blocchi con FFN SwiGLU standard (senza router);
  - Permette di tenere un modello **embedding/reranker** sempre residente nello stesso `models.yaml` (es. per RAG di OpenWebUI) senza avviare processi esterni.

- **Accettazione P4**: per ogni architettura aggiunta, golden test vs `llama.cpp` (`--features golden`: top-1 ≥ 94%, KL, PPL) su CPU + CUDA (+ SYCL), `rustico bench` salvato in `docs/bench/`, e swap multi-modello `Qwen4 ↔ Qwen3-Coder-30B-A3B` via `models.yaml`.

---

### Fase P5 — Suite di Compatibilità E2E & Documentazione

- **Harness E2E (`crates/rustico-server/tests/client_compat.rs`)**:
  - Test automatici con payload reali di **Claude Code** (`/v1/messages` + SSE + `tool_use`/`tool_result` + `cache_control` + `thinking`), **OpenCode**, **Goose**, **dsh** e **OpenWebUI**;
  - Stress test di swap concorrente (`models.yaml`) + leak check VRAM.
- **Documentazione utente**:
  - `docs/config.example.yaml` pronto all'uso;
  - Guide rapide di configurazione per Claude Code, OpenCode, Goose, `dsh` e OpenWebUI in `docs/GUIDA.it.md` e `docs/GUIDA.md`.

---

## 3. Ordine di esecuzione consigliato & Stima complessità

| Ordine | Fase | Sblocca subito | Rischio principale |
|---:|---|---|---|
| **1** | **P1** (Agentic OpenAI + Tool multi-dialetto + OpenWebUI) | **OpenWebUI, OpenCode, Goose, `dsh`** al 100% su Qwen4 | Edge case nei parser streaming di tool call annidati / JSON parziali |
| **2** | **P2** (Anthropic `/v1/messages` + SSE + thinking budget) | **Claude Code** nativo senza proxy su Qwen4 | Fedeltà esatta degli eventi SSE e `cache_read_input_tokens` |
| **3** | **P3** (`models.yaml` stile `llama-swap` + `ModelManager`) | **Multi-modello + swap VRAM automatico + UI** | Pulizia completa risorse CUDA/SYCL su unload senza frammentazione/leak |
| **4** | **P4.1** (`Qwen3-MoE` / `Qwen3.5-MoE` + `gqa_attention`) | **Qwen3-Coder-30B-A3B** (top coding su 6 GB!) | Correttezza GQA + KV paginato + golden vs llama.cpp |
| **5** | **P4.2–P4.4** (`DeepSeek2` MLA, `GPT-OSS/Mixtral`, densi) | Famiglia **DeepSeek/GLM/GPT-OSS** + embedding locale | Complessità MLA + routing group-limited sigmoid |
| **6** | **P5** (E2E suite + docs) | Stabilità produzione & release `0.4.0` | Copertura regressioni multi-client |

---

## 4. Principi architetturali (invarianti da `AGENTS.md`)

1. **Zero breaking changes**: `rustico serve --model …` continua a funzionare identico a oggi.
2. **Niente tipi CUDA/SYCL fuori dai rispettivi backend**: `gqa_attention` e `mla_attention` vivono nel trait `Backend` con implementazione di riferimento CPU f32 e test di correttezza prima di ogni ottimizzazione.
3. **Niente iperparametri hardcodati**: ogni nuova architettura legge tutto dai metadata GGUF (`ModelConfig`).
4. **Zero build Node per la dashboard**: l'UI multi-modello resta embedded in `web/` senza bundler.
5. **Misura sempre**: ogni nuova architettura MoE ha golden test vs `llama.cpp` e benchmark salvato in `docs/bench/`.
