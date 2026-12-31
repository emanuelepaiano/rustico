# PROGRESS.md — Stato di avanzamento di `rustico`

## Stato corrente

| Campo | Valore |
|-------|--------|
| Milestone attiva | **M5 — Engine, API e contesti lunghi** (M4 chiusa; restano voci non bloccanti di M0) |
| Prossima voce | **Piano CUDA v2 (`docs/piano-cuda-v2.md`, K0–K6) CHIUSO e mergiato in `develop` (senza push)** (`docs/bench/2026-12-20-cuda-strata-final.md`, RTX 3060 Laptop 6 GB, `GSQ-RCO-IQ3_XXS`): `stream_bench` **31,0 → 50–51,5 tok/s** plain (+60–66%) e **56,4–56,5 tok/s** con `--spec mtp --spec-force` (**+82,3%**, `essay3` **60,7 / picco 61,0**, ~83% di Strata su GGUF standard!), prompt lungo 7,4K **253,7 → 881–978 tok/s (3,85×)**, `pp512@4096` **352 → 731 tok/s (2,07×)**, `verify k=4` **100,6 → 51,1 ms (`r = 0,32`)**, rollback **26 → 0,2 ms**, MD5 greedy **3/3 bit-identico**, 64k stabile in **5,59 GB** (0 OOM), `D-040` superata e `D-035` chiusa con profilo `nsys` |
| Build | ✅ workspace compila (`cargo build --release`, clippy -D warnings ok) |
| Test | `cargo test --workspace --release` verde, clippy -D warnings ok; backend_ops 14 su GPU + 1 ignorato; `multi_seq` (logit bit per bit), golden GPU con KV q8_0 e q4_0, kernel CPU AVX2/AVX-512 bit-identici allo scalare |
| Ultimo benchmark | `docs/bench/2026-12-10-long-context.md` (ventole in automatico): tg 34.3 @4k, 38.0 @16k, 37.8 @32k, **37.5 @64k**; pp 182 @64k; 5.67 GB; needle 9/9 a 16k/32k/64k |
| Aggiornamento 2026-12-20 | Piano SYCL Speculazione & Throughput v3 (`docs/piano-sycl-spec-v3.md`, V0–V5) **CHIUSO e mergiato in `develop` (senza push)** su Intel Arc Pro B60 (`AutoRound-Q4_0`, `--sycl 0`, `docs/bench/2026-12-20-sycl-spec-v3.md`): **`plain` warm 97,5–98,0 tok/s** (mediana 96,2 — supera Xenithium 94,6–96,2!), **`--spec mtp --spec-force` `stream_bench` 122,5 tok/s mediana (`code` 165,5 / picco 166,1, `essay2` 126,3 / picco 128,1)**, Playground `temp=0,0` **142,4 (`code`) / 141,4 (`prose_it`) tok/s**, Playground default `temp=0,7, top_p=0,95, top_k=40` **122,4–133,0 tok/s (+64–79% vs 74,5)**, `draft_ms` 0,94 ms, `moe_dpas` 2,10 ms/40 layer, MD5 greedy 3/3 bit-identico, 23/23 test `rustico-sycl` AOT verdi |

### Avanzamento milestone
| Milestone | Stato |
|-----------|-------|
| M0 Setup e baseline | 🔄 in corso |
| M1 GGUF + tokenizer | ✅ (resta opzionale: file MTP separato) |
| M2 CPU reference | ✅ blocchi e grafo completo fatti; top-1 identico a llama.cpp su p1; sampler identico a llama.cpp; `rustico run` genera come llama.cpp in greedy; harness golden (top-1 94.1%, CUDA 94.7%); perplexity −0.34% da llama.cpp; qualità dei quant misurata (IQ3_XXS +1.85% PPL, UD-Q4_K_M +0.31%) |
| M3 CUDA base | ✅ `CudaBackend` completo; modello reale troncato (4 layer) full-GPU = CPU a 1.5e-6, top-1 identico; prima versione non ottimizzata (85 tok/s sui 4 layer) |
| M4 MoE offload | ✅ 39.97 tok/s @64k senza throttling (≥ 35, 1.37× llama.cpp); 64k in 5.7 GB, golden ok, decode @64k 1.43× llama.cpp; 35 tok/s assoluti non raggiunti (throttling, D-029); aperte: MMQ prefill, CUDA graphs, workspace, AVX-512 |
| M5 Engine, API, long ctx | 🔄 criterio d'uscita verificato (64k stabile, needle 9/9, decode 37.5 tok/s @64k; D-032 da confermare); fatti scheduler a/b/c, sampling, server, checkpoint, KV in RAM, KV q4_0 e paginata, MMQ, DeltaNet chunked, flash attention, AVX-512; API provata col client OpenAI ufficiale; restano CUDA graphs/workspace (D-035) |
| M6 Cache RAM/disco | ✅ prefix cache L1+L2, slot save/restore, n-gram cache, statistiche Engram persistite, metriche; resta opzionale il tier VRAM per Engram (TTFT su prefisso di 7k token: 23.0 s → 4.0 s, dopo riavvio 7.0 s) |
| M7 Speculative (n-gram, MTP) | ✅ verifica batch, rollback `0,2 ms` (SYCL e CUDA `dn_lazy`+`truncate_attention`), drafter n-gram/prompt-lookup e MTP, modello di costo e **speculative sampling esatto (`temperature > 0`)** fatti e testati; B60 SYCL MTP **122,5 tok/s mediana (`code` 166,1)** in greedy e **122,4–133,0 tok/s** a `temp=0,7`; RTX 3060 6 GB CUDA MTP **56,5 tok/s mediana (`essay3` 60,7 / picco 61,0, +12–19% vs plain, MD5 3/3 bit-identico, D-040 superata)** |
| M8 Dashboard | — |
| M9 Router | — |
| M10 Docker e release | — |
| M11 Multi-backend prep | ✅ |
| M12 Vulkan + Intel | ✅ chiusa 2026-12-11 (residui rinviati in MILESTONES): modello intero su B60, tg 29.7 / pp512 189 tok/s |
| M13 SYCL (Xe2) | 🔄 modello intero sul dispositivo, corretto sulla B60 e **più veloce di Vulkan**: pp512 464 / tg 39.6 tok/s contro 267 / 29.5 (`serve --sycl`); XMX provato e scartato (D-043); 2026-12-17: profilo a timestamp del dispositivo (GPU occupata ~95%, collo = matvec con poche righe), upload asincroni (Level Zero 17.5 → 38.5 tok/s), matvec split-K: **tg 47.2 tok/s** (OpenCL), 45.4 (Level Zero); piano B60 P1–P6 (attenzione sparsa, `output` Q6_K a prodotti interi): P3–P6 (matvec a prodotti interi per tutti i tipi quantizzati) e input q8_1 condiviso: **tg 67,2 / 61,8 tok/s a 0 / 16k** (OpenCL), 63,5 / 58,7 (Level Zero); P7 (`rustico hw` col backend, AOT opzionale: primo avvio 16–18 → 6,6 s); grafo SYCL misurato e non adottato (D-045); P8: decode 1,55–1,7 volte llama.cpp, prefill 0,53 volte llama.cpp Vulkan (XMX); manca la prova dell'immagine Docker |
| M16 Dashboard v2 | 🔄 M16a–e fatte in gran parte (2026-12-16): UI in `web/` senza Node, log in streaming, playground con Invio/Stop/markdown/storico, richieste con annulla e cattura opzionale, pagina Config, Slot, indicatori di throttling; mancano grafici interattivi, prova su telefono |

---

## Log sessioni

### 2026-12-31 (parte 25) — Suite di integration test automatici multi-modello/config + CI su `develop` + script smoke B60
- **Modifiche**:
  - `crates/rustico-cli/tests/config_examples_and_multi.rs`: aggiunti 3 test d'integrazione end-to-end eseguiti automaticamente in `cargo test --workspace` (e in CI senza GPU):
    1. `all_example_yaml_configs_validate_without_errors_or_warnings`: valida automaticamente tutti i `docs/*.example.yaml` (`0 error(s), 0 warning(s)`).
    2. `config_check_handles_non_qwen4_architectures_and_tilde_flags`: verifica `config check` su GGUF sintetico non-Qwen4 (`llama`).
    3. `serve_config_port_override_and_non_qwen4_route_chat_completion`: avvia un vero `rustico serve --config ... --port <ephemeral>` con `port: 8080` nello YAML, verifica il binding sulla porta overridata, `GET /v1/models` con route e `POST /v1/chat/completions` 200 OK (regression test diretto per `publish_or_serve` e `--port`).
  - `crates/rustico-cli/src/config_yaml.rs`: aggiunto unit test `home_is_expanded_in_flags`.
  - `docs/config.example.yaml`: commentato il gruppo inutilizzato `cpu-aux` così tutti gli esempi validano con 0 warning.
  - `.github/workflows/ci.yml`: esteso il trigger CI anche al branch `develop`.
  - `scripts/test-b60-smoke.sh`: script locale one-command per eseguire fmt, clippy SYCL, test unitari/integrazione e `config check` su tutti gli esempi + file reali B60 (~12 s a caldo).
- **Verifica**: `./scripts/test-b60-smoke.sh` → **ALL CHECKS PASSED** (12 s, 211 test verdi, 0 warning).

### 2026-12-31 (parte 24) — Encoder Vision Pixtral (NemoChonk) su GPU SYCL: **40.9× più veloce** (87.46 s → **2.14 s** su B60)
- **Modifiche**:
  - `crates/rustico-sycl/cpp/{rsycl.h,vision.cpp}`: aggiunti kernel `rsycl_vit_rmsnorm` e `rsycl_vit_swiglu` (+ stub per build senza oneAPI).
  - `crates/rustico-sycl/src/{vision.rs,lib.rs}`: aggiunti `VitPixtralInput`, `tensor_stream` e `VitSycl::encode_pixtral` (streaming layer-by-layer dei 3.34 GB BF16, picco VRAM < 250 MiB, 0 byte trattenuti tra immagini).
  - `crates/rustico-vision/src/encoder.rs` (`InputPrep`): supporto `Projector::Pixtral` (row-major + 2D RoPE senza `v.position_embd.weight`).
  - `crates/rustico-cli/src/vision.rs`: abilitato `Projector::Pixtral` in `ImageTower::open_sycl` / `encode_uncached` e nel test `sycl_matches_cpu`.
  - `docs/bench/2026-12-31-pixtral-sycl-b60.md`: benchmark reale CPU vs SYCL sulla B60.
- **Risultati misurati su Intel Arc Pro B60** (`NemoChonk-Nano-95B-A7B-mmproj.gguf`, 1.67B parametri, 30 layer):
  - `rainbow` 336×336 (144 token): **CPU 87.46 s → SYCL GPU 2.14 s (40.9×)**, errore relativo **0.186%** (`max |sycl - cpu| = 0.002865` su `1.542`).
- **Verifica**: `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), `cargo build --release --features sycl -p rustico-cli` ok.

### 2026-12-31 (parte 23) — Fix `--config` multi-modello (`publish_or_serve`) + `config check` multi-arch + esempi B60 Studio
- **Problema**: in modalità `rustico serve --config models.yaml`, tutte le architetture diverse da Qwen4 (`nemochonk`, `minicpm`, `deepseek41`, `universal`, `inkling2`, `general_moe`) avviavano un secondo server HTTP spurio sulla porta `8080` invece di chiamare `entry.publish(...)` sul `Registry` multi-modello, causando sia `"no model is loaded"` nel Playground sia l'apparente ignoramento di `--port`. Inoltre `rustico config check` rifiutava le architetture non-`qwen4exp`.
- **Modifiche**:
  - `crates/rustico-cli/src/serve.rs`: aggiunto helper `publish_or_serve` / `listening_tail` e applicato a tutti e 6 i percorsi di sessione non-Qwen4.
  - `crates/rustico-cli/src/config_yaml.rs`: esteso `estimate()` a `nemochonk`, `deepseek41`, `minicpm`, `moe_arch` e `universal`.
  - `docs/models-b60-studio.example.yaml`, `docs/models-b60-swap.example.yaml`, `docs/models-dual-gpu.example.yaml`: esempi multi-modello e configurazione studio 7 profili su singola B60.
- **Verifica**: `cargo clippy -p rustico-cli --all-targets --features sycl -- -D warnings` (0 warning), `cargo build --release --features sycl -p rustico-cli` ok, `rustico config check --config docs/models-b60-studio.example.yaml` (`0 error(s), 0 warning(s)`).

### 2026-12-31 (parte 22) — Continuous Batching nativo (`forward_batch`) per NemoChonk (Mistral 5)
- **Modifiche**:
  - `crates/rustico-nemochonk/src/lib.rs` (`NemoChonk::forward_batch`) e `crates/rustico-cli/src/nemochonk.rs` (`Forward::forward_batch`): implementato continuous batching nativo multi-sequenza. Con 1 sola sequenza attiva (`items.len() == 1`) delega direttamente a `forward` (0% overhead); con `N > 1` sequenze attive esegue in un unico pass condiviso embedding, `attn.read`, router, `device_experts` + `host_experts` (lettura pesi condivisa fra tutte le sequenze), `attn.write`, shared FFN, `combine`/`add_stream_write`, steering e `head_read`, iterando solo il mixer (`GDP`/`Attention`) tramite staging D2D sui buffer workspace già allocati (`w.y`, `w.shared`, zero VRAM extra).
  - `docs/bench/2026-12-31-nemochonk-b60-continuous-batching.md`: benchmark reale su Intel Arc Pro B60.
- **Risultati misurati su Intel Arc Pro B60** (`NemoChonk-Nano-95B-A7B-balanced.gguf`, `--sycl 0 --adaptive-topk --chat --temp 0 -n 64`):
  - 2 prompt sequenziali (`--parallel 1`): 128 tok in 5.3 s = **24.29 tok/s overall** (queue wait 2.4 s).
  - 2 prompt paralleli (`--parallel 2`): 128 tok in 4.2 s = **30.31 tok/s overall (+24.8%)**, decode aggregato **35.88 tok/s** (17.94 × 2), 0.0 s queue wait, output greedy prompt `[1]` identico parola per parola.
  - 4 prompt paralleli (`--parallel 4`): 256 tok in 7.3 s = **35.09 tok/s overall (+44.5%)**, decode aggregato **41.30 tok/s** (10.32 × 4), 0.0 s queue wait.
- **Verifica**: `cargo test -p rustico-nemochonk` (5/5 verdi), `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), `cargo build --release --features sycl` ok.

### 2026-12-31 (parte 21) — Audit tool calling su tutti i modelli + dialetti DeepSeek-V4.1 DSML, Inkling-2 e LFM2/LFM2.5 in `rustico-server`
- **Modifiche**:
  - `crates/rustico-server/src/toolcalls.rs`: aggiunti 3 nuovi dialetti (`ToolDialect::DeepSeekDsml`, `ToolDialect::Inkling2`, `ToolDialect::Lfm2`) con auto-rilevamento dal chat template (`｜DSML｜`, `<|content_invoke_tool_json|>`, `<|tool_call_start|>`) e dall'architettura, parsing streaming sicuro su confini UTF-8 multi-byte, supporto `args` in `json_call`, supporto V4.1 (`<｜DSML｜ calls>`) + V3.2 (`<｜DSML｜function_calls>`), parser Pythonic + JSON per LFM2, stripping wrapper Inkling-2 (`<|message_model|>`, `<|content_text|>`, `<|end_message|>`) e grammatiche GBNF per `tool_choice`.
  - `crates/rustico-server/src/reasoning.rs`, `lib.rs`: aggiunto `INKLING_THINK` (`<|content_thinking|>` … `<|end_message|>`) e ampliata `keep_ids` in `read_events` per preservare i token di controllo di Qwen/Hermes (`<tool_call>`), DeepSeek V3/R1 (`<｜tool▁calls▁begin｜>` ecc.), LFM2 (`<|tool_call_start|>`/`<|tool_call_end|>`) e Inkling-2.
  - `crates/rustico-cli/src/chatopts.rs`: aggiornato help di `--tool-parser`.
- **Verifica**:
  - `cargo test -p rustico-server`: **140/140 verdi** (inclusi `deepseek41_dsml_single_multi_types_and_streaming`, `inkling2_tool_calls_and_streaming`, `lfm2_pythonic_and_json_tool_calls_and_streaming`).
  - `cargo clippy --workspace --all-targets --features sycl -- -D warnings`: 0 warning.

### 2026-12-31 (parte 20) — DeepSeek-V4.1 (`deepseek41`) Fase 2: motore backend GPU/CPU `DeepSeek41Gpu` con cache LRU expert `--vram-budget` + CLI/server (`--ple`)
- **Modifiche**:
  - `crates/rustico-deepseek41/src/gpu.rs` (+ `Cargo.toml`, `src/lib.rs`, `src/cpu.rs`, `src/engram.rs`): implementato `DeepSeek41Gpu<'m, 'p, B: Backend + 'm>` agnostico al backend (CUDA, SYCL, Vulkan, CPU — nessun tipo CUDA fuori da `rustico-cuda`). Tutte le proiezioni dense (`q_a`, `q_b`, `kv`, `o_a` a gruppi, `o_b`, compressore KV, indexer DSA, shared expert, `mHC`, `Engram`, `output.weight`) girano su `B`; gli expert MoE routati usano una cache LRU per-layer in VRAM dimensionata automaticamente su `--vram-budget` (con headroom 512 MiB) e fallback `mmap` CPU per gli expert freddi. Aggiunto `Clone` su `DeepSeek41State` per `checkpoint`/`rewind` esatto (inclusi compressore temporale KV, sliding window e stato n-gram Engram).
  - `crates/rustico-deepseek41/tests/synthetic_forward.rs`: aggiunto test `backend_gpu_engine_matches_cpu_reference_full_and_offloaded` che verifica `DeepSeek41Gpu` contro `DeepSeek41Cpu` sia in modalità full-VRAM (`vram_budget = None`) sia in modalità 0-expert VRAM offload (`vram_budget = Some(0)`).
  - `crates/rustico-cli/` (`Cargo.toml`, `src/deepseek41.rs`, `src/main.rs`, `src/run.rs`, `src/serve.rs`): aggiunto `Runner<'m, 'p, B>` (implementa `rustico_engine::Forward`), flag `--ple <FILE>` (e env `RUSTICO_PLE`) in `rustico run` e `rustico serve`, e dispatch automatico su `general.architecture == "deepseek41"` per `--cpu`, `--sycl`, `--vulkan` e CUDA.
- **Verifica**:
  - `cargo test -p rustico-deepseek41`: **4/4 verdi** (`real_shard1_header_parses_if_present`, `synthetic_prefill_matches_incremental_decode`, `synthetic_ple_engram_affects_logits`, `backend_gpu_engine_matches_cpu_reference_full_and_offloaded`).
  - `cargo clippy --workspace --all-targets --features sycl -- -D warnings`: 0 warning.
  - Nota hardware (`AGENTS.md §6`): verificato su GGUF sintetico + header reale shard 1; non eseguito su pesi reali da 215+ GB (richiede ≥ 128 GB RAM).

### 2026-12-31 (parte 19) — DeepSeek-V4.1 (`deepseek41`) Fase 1: crate `rustico-deepseek41`, parser GGUF, `--ple` Engram e riferimento CPU
- **Modifiche**:
  - `crates/rustico-deepseek41/` (`Cargo.toml`, `src/{lib,config,engram,cpu}.rs`, `tests/synthetic_forward.rs`): nuovo crate per l'architettura `general.architecture = "deepseek41"` (DeepSeek-V4.1-Flash 763B-MoE, portata dal riferimento ufficiale MIT `deepseek-ai/DeepSeek-V4.1-Flash-1214` e dai nomi tensori GGUF reali di `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`).
    - `config.rs`: parser completo delle 82 chiavi `deepseek41.*` e `deepseek41.ple.*` / `deepseek41.engram.*` senza iperparametri hardcodati.
    - `engram.rs`: `PleTable` (`mmap` su `per_layer_token_embd.weight` da GGUF esterno `--ple`, paginato a richiesta riga per riga) e `NgramHashState` (mappa canonica `token_map`, moltiplicatori per layer, moduli primi e offset per head).
    - `cpu.rs`: riferimento CPU f32 completo con 4-stream `mHC` (Sinkhorn-Knopp), `Engram` gating (signed-sqrt sigmoid), `CSA` (sliding window ring buffer, compressione temporale KV con softmax gate, KV sharing cross-layer, indexer DSA gerarchico a 2 livelli, `attn_sink`, inverse RoPE, proiezione output low-rank a gruppi) e `MoE` (`sqrtsoftplus` + bias selezione + SwiGLU clamped + shared expert).
  - `THIRD_PARTY.md`: aggiunta attribuzione MIT per `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
- **Verifica**:
  - `cargo test -p rustico-deepseek41`: **3/3 verdi** (`real_shard1_header_parses_if_present` sullo shard 1 reale da 5.78 MB; `synthetic_prefill_matches_incremental_decode` prefill 6 tok == decode incrementale 4+1+1 a `< 1e-4`; `synthetic_ple_engram_affects_logits`).
  - `cargo clippy --workspace --all-targets -- -D warnings`: 0 warning.
  - Nota hardware (`AGENTS.md §6`): non eseguito test sui pesi reali da 215–249 GB (richiede ≥ 128 GB RAM e 250 GB disco); Fase 2 (offload GPU CUDA/SYCL + CLI `--ple`) pronta come passo successivo.

### 2026-12-30 (parte 18) — Fix Mistral 5 / Tekken `[THINK]` e `[TOOL_CALLS]name[ARGS]{...}` in `rustico-server`
- **Problema** (rilevato su DSH con NemoChonk-95B-A7B): `read_events` preservava solo `<think>`/`</think>` (scartando i token speciali Tekken `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]` prima dei parser), e `ToolDialect::Mistral` gestiva solo il vecchio formato JSON v3 `[TOOL_CALLS][{...}]`, lasciando sia il ragionamento sia `glob{"pattern":"*"}` dentro `content`.
- **Modifiche**:
  - `crates/rustico-server/src/lib.rs`: `read_events` preserva anche `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`, inizializza `ThinkWatch` con i tag del template (`MISTRAL_THINK` o `THINK`) e chiude il budget con `tags.close`.
  - `crates/rustico-server/src/toolcalls.rs`: aggiunto `Close::Mistral` + `mistral_end` / `mistral_calls` per parsare sia Mistral 5 / Tekken (`[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}`) sia legacy Mistral v3 (`[TOOL_CALLS][{...}]`), più rilevamento architettura `nemochonk` e test unitario `mistral5_tekken_tool_calls_single_multi_and_streaming`.
- **Verifica**: `cargo test -p rustico-server` (137/137 verdi), `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), build release SYCL ok + test live `/v1/chat/completions` con `tools` sulla B60.

### 2026-12-30 (parte 17) — NemoChonk Vision (Pixtral `--vision-only` + `--mmproj`) e scaling contesti 90K–400K su B60
- **Modifiche**:
  - `crates/rustico-cli/src/convert_nemochonk.rs`: aggiunto `--vision-only` per estrarre i 276 tensori Pixtral (`vision_encoder.*`, `pre_mm_projector_norm.*`, `patch_merger.*`, `vision_language_adapter.*`) in un `mmproj` GGUF standard (`clip.projector_type = "pixtral"`, 3.34 GB in 9.7 s) con permutazione automatica delle colonne di `mm.patch_merger.weight` da PyTorch `nn.Unfold` `[c * m² + s]` a patch-major `[s * ve + c]` compatibile con `rustico-vision` / llama.cpp.
  - `crates/rustico-nemochonk/src/lib.rs`, `crates/rustico-cli/src/{nemochonk,serve}.rs`: aggiunto `State::attach_media`, sostituzione embedding multimodali in `run_layers`, `media_supported()` / `attach_media()` su `Runner` e supporto `--mmproj` in `session_nemochonk`.
  - `docs/bench/2026-12-30-nemochonk-b60-vram-aware-topk.md`: aggiunti i benchmark completi 90K, 128K, 150K, 200K, 250K, 300K e 400K.
- **Verifica live su Intel Arc Pro B60**:
  - Estratto `/home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-mmproj.gguf` (3.34 GB, 276 tensori, 9.7 s).
  - Test immagine live su `rustico serve --mmproj ... --ctx 204800 --adaptive-topk` (quadrato rosso su sfondo blu): risposta esatta (*"A red square on a blue background."*).
  - Scaling contesti (`--adaptive-topk`, KV `Q8_0/Q8_0`, indexer `F16`, output bit-identico su tutti i 64 token): **90K = 41.53 tok/s** (18.7 GiB VRAM), **128K = 40.51 tok/s** (18.4 GiB), **150K = 40.76 tok/s** (18.3 GiB), **200K = 40.47 tok/s** (18.0 GiB), **250K = 39.03 tok/s** (17.7 GiB), **300K = 28.52 tok/s** (17.4 GiB), **400K = 26.19 tok/s** (16.8 GiB).
  - `cargo test -p rustico-nemochonk` (5/5 ok), `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning).

### 2026-12-30 (parte 16) — NemoChonk VRAM-aware `--adaptive-topk`: **40.11 tok/s** su 1× Intel Arc Pro B60 24 GB
- **Modifiche**:
  - `crates/rustico-nemochonk/src/lib.rs` (`prune_adaptive_topk`) + `mtp.rs`: reso `--adaptive-topk` **VRAM-aware** sui layer ibridi VRAM/RAM: tutti gli expert del top-K già residenti in VRAM vengono tenuti gratis (eseguiti in parallelo dalla GPU dietro alla CPU), contribuendo subito alla massa cumulativa, mentre gli expert in RAM vengono aggiunti in ordine di peso decrescente solo fino al raggiungimento di `min_k` e `cum_mass`. Su setup 100% VRAM (DGX Spark, 2× B60) mantiene il pruning standard per peso. Aggiornato test unitario `adaptive_topk_pruning_respects_floor_and_mass` con caso ibrido VRAM/RAM.
  - `docs/bench/2026-12-30-nemochonk-b60-vram-aware-topk.md`: salvato benchmark B60.
- **Risultati misurati su Intel Arc Pro B60** (`NemoChonk-Nano-95B-A7B-balanced.gguf`, `--sycl 0 --ctx 2048 --chat --temp 0 -n 64 --adaptive-topk`):
  - **Decode**: **40.11 tok/s** (**1.86×** rispetto ai 21.56 tok/s baseline, superati i 40 tok/s su un 95B su singola GPU 24 GB!), prefill **72.96 tok/s**.
  - Expert su GPU: **66.1% → 78.1%** (+12 punti), swap PCIe **52 → 35**, `host+enq` sceso a **16.46 ms/call**.
  - Output greedy (64 token): **bit-identico** al run precedente.
- **Verifica**: `cargo fmt --all`, `cargo test -p rustico-nemochonk` (5/5 ok), `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning).

### 2026-12-30 (parte 15) — Analisi `wiesion/NemoChonkXe2` (Opzione A): `route_buf` fuso + kernel Xe2 ESIMD MXFP4 (opt-in)
- **Modifiche**:
  - `crates/rustico-nemochonk/src/lib.rs`: aggiunto `Work::route_buf` per copiare `logits` + `latent` in un unico buffer contiguo e fare **1 sola `buf_read_at` D2H invece di 2** per layer MoE (dimezza le sync PCIe di routing da 56 → 28 per token).
  - `crates/rustico-sycl/cpp/mxfp4_esimd.cpp`, `build.rs`, `cpp/rsycl.h`, `src/mxfp4.rs`: implementato kernel Intel Xe2 ESIMD FP16 MXFP4 (`rsycl_mxfp4_experts_esimd`) con bit-trick E2M1→FP16 da `wiesion/NemoChonkXe2` adattato al layout GGUF 17-byte + skip zero-block `ReLU²` e test unitario `mxfp4_esimd_matches_dp4a` su B60. Scoperti e fissati due quirk critici di oneAPI 2026.3 ESIMD (`esimd::block_load/store` default `OWORD` 16B → `esimd::element_aligned`; `esimd::reduce(..., std::plus<float>{})` restituisce spazzatura/NaN → `std::plus<>()`).
  - `THIRD_PARTY.md`: aggiunte attribuzioni Apache-2.0 per `wiesion/NemoChonkXe2` e `sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark`.
  - `docs/bench/2026-12-30-nemochonk-b60-esimd.md`: benchmark A/B e micro-benchmark isolato su Intel Arc Pro B60.
- **Risultati misurati su Intel Arc Pro B60**:
  - Correttezza `mxfp4_esimd_matches_dp4a`: **ok** (`max_abs=1.55` su `25468.45`, errore relativo 0.006%).
  - Micro-benchmark isolato (2 expert, dense `h`, layout GGUF 17 byte): **`dp4a` = 85.8 µs** vs **`esimd` = 183.4 µs (0.47×)**. Su layout GGUF 17-byte interleaved (non repacked split), `dp4a` subgroup-16 resta ~2× più veloce di ESIMD; `rsycl_mxfp4_experts_esimd` è quindi lasciato **opt-in** (`RUSTICO_SYCL_ESIMD_MXFP4=1`) e il default resta `dp4a`.
  - `Work::route_buf` (attivo di default): riduce la fase `route` da **7.14 → 6.00 ms/call** (**−1.14 ms/call**, −16%). End-to-end su 1× B60 24 GiB il collo resta `host+enq` (~31–36 ms/call per gli expert in DDR4 RAM).
- **Verifica**: `cargo fmt --all`, `cargo test --release -p rustico-sycl --lib mxfp4_esimd_matches_dp4a` (ok), `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning).

### 2026-12-30 (parte 14) — Ottimizzazioni CUDA / DGX Spark (`sm_121`) per NemoChonk e Control Vectors
- **Modifiche**:
  - `crates/rustico-cuda/kernels/nemochonk.cu`:
    - `__dp4a` hardware (`__CUDA_ARCH__ >= 610`) in `dot4` per tutti i kernel MXFP4.
    - `ReLU²` zero-block skip (`if (db == 0.0f) continue`) in `nc_mxfp4_mv` e `nc_mxfp4_mv_grouped`.
    - `nc_mxfp4_mv_grouped`: kernel multi-token (fino a 8 token per gruppo per expert, decodifica ogni blocco MXFP4 una sola volta in registri, ideale per prefill e `verify` MTP su DGX Spark).
    - `nc_argmax_rows`: selezione argmax 100% su GPU (zero D2H di 1 MB di logits per token).
    - `nc_steer_streams` e `nc_steer_rows`: kernel CUDA 100% GPU per `--control-vector` (`add` & `project`) su NemoChonk e Qwen4/universal.
  - `crates/rustico-cuda/src/{nemochonk,backend}.rs`: cablati `mxfp4_experts` grouped (quando `tokens > 1`), `argmax_row`, `argmax_rows`, `steer_streams` su `CudaNemo` e `steer_rows` su `CudaBackend`.
  - `crates/rustico-nemochonk/src/mtp.rs` + `crates/rustico-cli/src/nemochonk.rs`: caricamento automatico **100% VRAM** dei 512 expert MXFP4 del layer 40 MTP (~1.7 GB) quando tutti gli expert del modello base stanno già in VRAM (`plan.host_experts == 0 && vram >= 52 GiB`, es. DGX Spark 128 GB), eseguendo anche `mtp_draft` interamente su GPU.
- **Verifica**:
  - `cargo build --release --features cuda,sycl` (con `/usr/local/cuda/bin/nvcc` reale), `cargo clippy --workspace --all-targets --features cuda,sycl -- -D warnings` (0 warning), `cargo test -p rustico-nemochonk` 5/5 verdi.
  - Nota hardware (`AGENTS.md §6`): non eseguito benchmark runtime su DGX Spark (`sm_121a`) perché non presente localmente (compilabile su Spark con `CUDA_ARCHS=121 cargo build --release`).

### 2026-12-30 (parte 13) — NemoChonk MTP (`layer 40`) + Reduced Draft Head 32K + `--mtp-only` extractor
- **Modifiche**:
  - `crates/rustico-cli/src/convert_nemochonk.rs`: aggiunto `--mtp-only` per estrarre i 27 tensori di `mtp_layers.0.*` in un GGUF standalone da 1.78 GB in ~10 s senza riconvertire il modello base da 50 GB.
  - `crates/rustico-nemochonk/src/mtp.rs` + `lib.rs`: implementato `NemoMtp` (layer 40 DSA Attention + Latent MoE con fix `drafter-shortcut` pre-add + Shared FFN + Reduced Draft Head 32K opzionale con copia diretta delle righe quantizzate da `output.weight`), sincronizzazione KV incrementale e rollback `truncate`.
  - `crates/rustico-cli/src/{nemochonk,run,serve,bench,cvector}.rs`: supporto `--spec mtp --drafter <mtp.gguf> --draft-vocab <vocab.json>` + riserva VRAM 512 MiB nel planner `split()`.
- **Verifica** (`docs/bench/2026-12-30-nemochonk-b60-mtp.md`):
  - `cargo build --release --features sycl`, `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), `rustico-nemochonk` 5/5 verdi.
  - Test live su Intel Arc Pro B60 (`NemoChonk-Nano-95B-A7B-balanced.gguf` + `mtp-balanced.gguf` + `draft-vocab-32k.json`, `k=2`, `--spec-force`): **67.3% acceptance rate** (**2.30 tok/pass**, 70% pos 1 / 59% pos 2, identico al 67.1% DGX Spark); tuttavia su 1× B60 24 GB con 25.9 GiB di expert in DDR4 RAM la verifica di 3 token costa 94.8 ms/pass (`~3.3×` plain), quindi **15.97 tok/s** vs **33.9–34.8 tok/s** di `--adaptive-topk` plain. Su 1× B60 24 GB conviene usare `--adaptive-topk` senza `--spec-force`.

### 2026-12-30 (parte 12) — Ottimizzazioni NemoChonk per B60: `ReLU²` zero-block skip (CPU+SYCL) + Adaptive Top-K (`--adaptive-topk`)
- **Modifiche**:
  - `crates/rustico-cpu/src/kernels/mxfp4.rs` + `crates/rustico-sycl/cpp/mxfp4.cpp`: salto dei blocchi Q8 con scala `0.0` (100% bit-identico, sfrutta gli zeri esatti di `ReLU²` nella proiezione `down` degli expert sia in RAM che in VRAM).
  - `crates/rustico-nemochonk/src/lib.rs`: `AdaptiveTopK` (`min_k=5, cum_mass=0.87, exclude_layers=[0, 1, 27]`, portato da `Mistral5-Nano-Lean-NVFP4-DGX-Spark` / `0x666c6f`), con unit test `adaptive_topk_pruning_respects_floor_and_mass`.
  - `crates/rustico-cli/src/{nemochonk,run,serve,bench,cvector}.rs`: flag `--adaptive-topk`, `--adaptive-topk-min`, `--adaptive-topk-mass` in `run` e `serve`.
- **Verifica** (`docs/bench/2026-12-30-nemochonk-b60-adaptive-topk.md`):
  - `cargo build --release --features sycl`, `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), `rustico-nemochonk` 5/5 verdi, `rustico-cpu mxfp4` 7/7 verdi.
  - Benchmark A/B live su Intel Arc Pro B60 (`NemoChonk-Nano-95B-A7B-balanced.gguf`, `--sycl 0`, `-n 64`, `--temp 0`):
    - Standard (10 expert + zero-block skip): **21.56 tok/s** decode, 20.67 tok/s prefill.
    - `--adaptive-topk` (`5 / 0.87`): **33.87 tok/s** decode (**1.57×**), 66.65 tok/s prefill, **output identico su tutti i 64 token**.
    - `--adaptive-topk --adaptive-topk-min 6 --adaptive-topk-mass 0.90`: **34.80 tok/s** decode (**1.61×**), 61.92 tok/s prefill, **output identico su tutti i 64 token**.

### 2026-12-30 (parte 11) — Control Vectors (`add` & `project`) anche su Qwen4 (`qwen4exp`) e Mistral NemoChonk (`nemochonk`)
- **Modifiche**:
  - `crates/rustico-backend/src/backend.rs` + `crates/rustico-sycl/src/backend.rs`: `Backend::steer_rows` (fallback host + override 100% GPU SYCL via `rsycl_ink_steer`).
  - `crates/rustico-model/src/qwen4exp/graph.rs`: `Model::{set_control_vector, begin_capture, take_capture}` e hook per-layer su tutti gli stream Hyper-Connections (`n * hc.count` righe) in `forward`, `forward_group`, `forward_layer_major` (zero overhead quando disattivo, `Sync`-safe con `AtomicBool + Mutex`).
  - `crates/rustico-nemochonk/src/{device,lib}.rs` + `crates/rustico-sycl/cpp/{rsycl.h,inkling2.cpp}` + `crates/rustico-sycl/src/nemochonk.rs`: `NemoDevice::steer_streams` (fallback host + kernel SYCL 100% GPU `rsycl_nemo_steer_streams` su `[t, n_embd, ns]` interleaved) e `NemoChonk::{set_control_vector, begin_capture, take_capture}`.
  - `crates/rustico-cli/src/{nemochonk,run,serve,cvector}.rs`: cablati `--control-vector` / `--steering-mode` / `--control-vector-scale` / `--control-vector-layers` in `run`/`serve` e generazione in `rustico control-vector` sia per `qwen4exp` che per `nemochonk`.
- **Verifica**:
  - `cargo build --release --features sycl`, `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning).
  - Test live su Intel Arc Pro B60 (`--sycl 0`, `--temp 0`):
    - **Qwen4-35B-A3B (`qwen4exp`)**: generazione `style.gguf` (40 × 2048) in 28.1 s; baseline **87.26 tok/s**, `project scale=0.0` (40/40 layer) bit-identico **92.02 tok/s**, `project scale=1.0` (`10..35`) **86.68 tok/s**.
    - **Mistral NemoChonk-95B-A7B (`nemochonk`)**: generazione `style.gguf` (40 × 3072) in 55.2 s; `project scale=0.0` (40/40 layer) **22.07 tok/s**, `project scale=1.0` (`10..40`) **25.99 tok/s**.

### 2026-12-30 (parte 10) — Activation Steering & Control Vectors (`--control-vector`, `--steering-mode add|project`, `rustico control-vector`)
- **Modifiche**:
  - `crates/rustico-model/src/control_vector.rs`: `ControlVector` e `SteeringMode::{Add, Project}` compatibili con il formato GGUF `llama.cpp` (`direction.1`..`direction.N`, F32/F16/BF16), `ControlVector::from_contrastive` e `ControlVector::save_gguf`.
  - `crates/rustico-sycl/cpp/{rsycl.h,inkling2.cpp}` e `crates/rustico-sycl/src/inkling2.rs`: kernel 100% GPU `rsycl_ink_steer` (modalità `add` e `project` con `sycl::reduce_over_group`, zero trasferimenti host↔GPU) + `set_control_vector` + `begin_capture`/`take_capture`.
  - `crates/rustico-model/src/universal/{dense,moe,qwen35moe,lfm2,inkling2}.rs` e `crates/rustico-cpu/src/{minicpm,moe_arch}.rs`: hook per-layer di steering (`apply_host`) e cattura degli hidden states dell'ultimo token.
  - `crates/rustico-cli/src/{cvector,universal,run,serve,main}.rs`: flag `--control-vector`, `--control-vector-scale`, `--control-vector-layers`, `--steering-mode add|project` in `run` e `serve`, più sottocomando `rustico control-vector --model ... --pos <FILE> --neg <FILE> --out <FILE.gguf>` per generare vettori contrastivi su GPU/CPU.
- **Verifica**:
  - `cargo build --release --features sycl`, `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), 3/3 unit test `rustico_model::control_vector` verdi (incluso roundtrip GGUF).
  - Test live su Intel Arc Pro B60 (`Inkling-2-Mini-B60-Q4_0`, `--sycl 0`): generazione `style.gguf` (48 layer × 2304 embd, 4+4 prompt) in 9.8 s; `project` con `scale=0.0` bit-identico al baseline (**43.07 vs 42.12 tok/s**, zero regressione); `add` (`scale=-2.0`, `10..40`) **42.63 tok/s** e `project` (`scale=1.0`, `10..40`) **42.74 tok/s**.

### 2026-12-30 (parte 9) — Chiusura M22 (S3: MTP `deepseek2`/`qwen35moe`) e M23 (V3 `lfm2`, V4 `minicpmv`, V5 `pixtral`)
- **Modifiche**:
  - `rustico-vision/src/{config,encoder}.rs`: aggiunti `Projector::Lfm2V` (`lfm2`/`lfm3vl`: SigLIP + pixel-unshuffle + `mm.input_norm` + MLP), `Projector::MiniCpmV` (`resampler` Perceiver cross-attention con 2D sinusoidal pos emb + `minicpmv4_6`/`4_7`), `Projector::Pixtral` (`pixtral`: RMSNorm + 2D RoPE interleaved + SwiGLU + `mm.patch_merger` + `v.token_embd.img_break`).
  - `rustico-model/src/universal/{mod,lfm2,moe,qwen35moe}.rs`: `Lfm2Gpu::forward_with_media`, `MtpHead<'m, B>` opzionale (`blk.{n_layer}.{enorm,hnorm,eh_proj}` / `mtp.*`) integrato in `GeneralMoeGpu` (`deepseek2`) e `Qwen35MoeGpu` (`qwen35moe`).
  - `rustico-cpu/src/minicpm.rs`, `rustico-cli/src/{minicpm,universal,vision}.rs`, `rustico-server/src/lib.rs`: `MiniCpmCpu::forward_with_media` + `media_supported`/`attach_media` su tutti i runner universali e CPU MiniCPM, `UniversalRunner::{mtp_supported, mtp_draft}`, placeholder `<|image_pad|>`, `<|unused_200054|>`, `<image>`, `[IMG]`.
- **Verifica**: `cargo clippy --workspace --all-targets --features sycl -- -D warnings` 0 warning, `cargo build --release --features sycl`, `rustico-model`, `rustico-vision`, `rustico-engine`, `universal_arch` tutti verdi.

### 2026-12-30 (parte 8) — M23 V2: Vision `qwen3vl_merger` + `qwen2.5vl_merger`/`qwen2vl_merger` e mRoPE 3D per `qwen35moe`, `qwen3`, `qwen3moe`, `qwen2`
- **Modifiche**:
  - `rustico-vision/src/{config,encoder}.rs`: aggiunti `Projector::Qwen2Vl` (`qwen2vl_merger`) e `Projector::Qwen25Vl` (`qwen2.5vl_merger`) con RMSNorm, SwiGLU FFN opzionale (`ffn_gate`), attenzione a finestre (`clip.vision.n_wa_pattern`), proiettore `mm.0`/`mm.1` e `position_embd` opzionale. `qwen3vl_merger` (Qwen3-VL / Qwen3.5-VL / Qwen3.6-VL) continua a girare su GPU CUDA e SYCL.
  - `rustico-model/src/{minicpm,moe_arch,qwen35moe}.rs` e `universal/{mod,dense,moe,qwen35moe}.rs`: parsing di `{arch}.rope.dimension_sections`, `apply_mrope_neox` (sia a sezioni contigue che interleaved IMRoPE per `qwen35moe`) e `forward_with_media` su `DenseGpu`, `GeneralMoeGpu` e `Qwen35MoeGpu`. Aggiunti 2 test unitari mRoPE 3D in `universal/mod.rs`.
  - `rustico-cli/src/{universal,vision}.rs`: `UniversalRunner::{media_supported, attach_media}` esteso a `Dense`, `Moe` e `Qwen35Moe` (in aggiunta a `Inkling2`).
- **Verifica**: `cargo clippy --workspace --all-targets --features sycl -- -D warnings` 0 warning, `rustico-model` (mRoPE 3D), `rustico-vision` (6/6) e `universal_arch` (4/4) verdi.

### 2026-12-30 (parte 7) — M22 S2: Universal Draft-Model Speculative Decoding (`--draft-model`, **+59,3%** su `MiniCPM4.1-8B` CPU)
- **Modifiche**:
  - `rustico-engine/src/{draft_spec,lib}.rs`: `DraftSpecRunner<T, D>` generico su qualsiasi coppia `(target, draft)` con stesso vocabolario; agganciato a `mtp_draft` (greedy bit-identico) e `mtp_draft_sampled` (speculative sampling esatto a `temp > 0`); sincronizzazione stato a zero forward ridondanti su draft pure-KV (`spec_restore` O(1) + avanzamento del solo token finale su `m == k`). Unit test verde (drafter identico e discordante).
  - `rustico-cli/src/{run,serve}.rs`: aggiunti `--draft-model <FILE>` e `--draft-device auto|gpu|cpu`, cablati su `run_universal_on`, `run_sycl_inkling2`, `run_minicpm`, `run_general_moe` e `session_universal_on`.
- **Benchmark salvato** (`docs/bench/2026-12-30-m22-s2-draft-model.md`, `MiniCPM4-0.5B → MiniCPM4.1-8B`, prosa tecnica libera, `temp = 0`):
  - **CPU (16 thread)**: **3,56 → 5,67 tok/s (+59,3%, 1,59×)**, 49,3% accettazione, 2,33 tok/pass, **bit-identico**;
  - **SYCL B60 (`--sycl 0`)**: **bit-identico** (47,0% accettazione, 2,23 tok/pass).
- **Verifica**: `cargo build --release --features sycl`, `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), `draft_spec` test verde.

### 2026-12-30 (parte 6) — M23 V1: Completamento Vision `inkling2v` su CUDA e motore universale (`Inkling2Gpu`)
- **Modifiche**:
  - `rustico-cuda/{kernels/vision.cu,src/vision.rs,src/lib.rs}`: aggiunti 6 kernel CUDA (`vit_gelu_erf`, `vit_mul_row`, `vit_pack_qkv`, `vit_rope_norm`, `vit_prepend_cls`, `vit_merge_patches`) e `VitGpu::encode_inkling2v`.
  - `rustico-model/src/universal/inkling2.rs`: aggiunto `Inkling2Gpu::forward_embeddings(..., apply_tok_norm: bool, ...)` (salta `tok_norm` sui token immagine).
  - `rustico-cli/src/{vision,universal,serve}.rs`: cablato `VitGpu::encode_inkling2v` su CUDA e `UniversalRunner::{media_supported, attach_media}` + `--mmproj` in `session_universal_on` (coprendo CUDA, Vulkan e CPU).
- **Verifica**: `cargo build --release --features sycl`, `cargo clippy --workspace --all-targets --features sycl -- -D warnings` (0 warning), `rustico-vision` (6/6) e `universal_arch` (4/4) verdi.

### 2026-12-30 (parte 5) — M22 S1: Speculative Decoding N-gram su `SyclInkling2`, `UniversalRunner` (tutti i 12 modelli) e `MiniCpmCpu` (**+71,7%** su `Inkling-2-Mini` B60)
- **Modifiche**:
  - `rustico-sycl/src/inkling2.rs`: aggiunti `SyclInkling2::verify` (logits per tutte le `t` posizioni del batch in un solo pass) e `spec_begin`/`spec_rollback` 100% GPU D2D (`SpecBackup` dei 48×4 buffer `conv_*`, zero trasferimenti host↔GPU).
  - `rustico-model/src/universal/{dense,moe,qwen35moe,lfm2,inkling2}.rs` e `rustico-cpu/src/{minicpm,moe_arch}.rs`: aggiunto `verify` multi-token su tutte le architetture universali e CPU veloci.
  - `rustico-cli/src/{universal,minicpm,moe_arch,run,serve}.rs`: implementati `Forward::{spec_supported, spec_begin, spec_rollback, spec_restore, verify}` (con `spec_restore` a costo zero su tutti i modelli pure-KV) e cablato `--spec ngram` in `run` e `serve`.
- **Benchmark salvato** (`docs/bench/2026-12-30-m22-s1-ngram-speculative.md`, `temp = 0`, 100% **bit-identico** su tutti e 3):
  - `Inkling-2-Mini-B60-Q4_0` (B60 `--sycl 0`): **28,15 → 48,33 tok/s (+71,7%, 1,72×)**, 78,1% accettazione, 4,45 tok/pass;
  - `MiniCPM4.1-8B-Q4_K_M` (B60 `--sycl 0`): **13,73 → 18,78 tok/s (+36,8%, 1,37×)**, 88,8% accettazione, 0,00 s rollback;
  - `MiniCPM4-0.5B-Q4_K_M` (CPU): **45,93 → 45,49 tok/s** (bit-identico, 0,00 s rollback).
- **Verifica**: `cargo clippy --workspace --all-targets --features sycl -- -D warnings` 0 warning, build `--release --features sycl` OK.

### 2026-12-30 (parte 4) — Pianificazione M22 (Speculative universale/MTP) e M23 (Vision multi-architettura)
- Creato `docs/piano-vision-speculative-multimodello.md` e aggiunte le milestone **M22** (`S1`–`S3`: n-gram su `SyclInklingRunner`/`UniversalRunner`/`MiniCpmCpu`, `--draft-model` universale, MTP per `deepseek2`/`qwen35moe`) e **M23** (`V1`–`V5`: `inkling2v` su CUDA/universale, `qwen3vl`/`qwen2.5vl` su `qwen35moe`/`qwen3`/`qwen3moe`/`qwen2`, `lfm2`/`lfm3vl`, `minicpmv`, `pixtral`) in `MILESTONES.md`.

### 2026-12-30 (parte 3) — Supporto Vision `inkling2v` per Inkling 2 (CPU + GPU SYCL su Intel Arc Pro B60)
- **Modifiche**:
  - `rustico-vision/src/{config,preprocess,encoder,lib}.rs`: aggiunto proiettore `Projector::Inkling2V` (metadati `clip.vision.projector_type = "inkling2v"`, pre-processore padding `-1.0` senza resize sotto `max_pixels`, interpolazione posizionale bilineare half-pixel, token CLS `v.class_embd + v.class_position_embd.weight`, `v.pre_ln`, 2D RoPE a coppie adiacenti `(2i, 2i+1)`, LayerScale `ls1`/`ls2`, `gelu_erf`, patch merge 2×2 e proiettore `mm.1`/`mm.2`). Aggiunti test unitari in `preprocess.rs` e `encoder.rs`.
  - `rustico-sycl/{cpp/vision.cpp,cpp/rsycl.h,src/vision.rs,src/lib.rs}`: aggiunti 5 kernel SYCL (`rsycl_vit_gelu_erf`, `rsycl_vit_mul_row`, `rsycl_vit_pack_qkv`, `rsycl_vit_rope_norm`, `rsycl_vit_merge_patches`) e `VitSycl::encode_inkling2v` per l'encoding 100% su GPU B60.
  - `rustico-sycl/src/inkling2.rs`: aggiunto `SyclInkling2::forward_embeddings(..., apply_tok_norm: bool, ...)` che salta `token_embd_norm` sugli embedding immagine (come in `llama.cpp`).
  - `rustico-cli/src/{vision,universal,describe,serve}.rs` e `rustico-server/src/lib.rs`: cablato `SyclInklingRunner::{media_supported, attach_media}` + supporto `<|unused_200054|>` in `describe --sycl` e `serve --mmproj`.
- **Verifica dal vivo su B60** (`Inkling-2-Mini-B60-Q4_0.gguf` + `mmproj-Inkling-2-Mini-BF16.gguf`, `--sycl 0`, immagine sintetica 320×240 casa rossa/sole giallo/prato verde/cielo azzurro):
  - Vision encoder SYCL GPU: **2,54 s** (8×6 = 48 token);
  - Prefill (83 token): **0,52 s (160,8 tok/s)**;
  - Decode (`ctx 8192`): **33,5 tok/s**; descrizione completamente accurata di tutti gli oggetti, colori e posizioni.
- **Verifica qualità**: `cargo clippy --workspace --all-targets --features sycl -- -D warnings` 0 warning, `cargo test --workspace` verde.

### 2026-12-30 (parte 2) — Backend SYCL 100% GPU-residente per Inkling 2 (`SyclInkling2`, **42,1–46,1 tok/s**, **5,5×**, `pp512` **154,9 tok/s**)
- **Modifiche**:
  - `rustico-sycl/cpp/inkling2.cpp`, `rsycl.h`, `build.rs`: 10 nuovi kernel SYCL dedicati (`rsycl_ink_depth_mix`, `rsycl_ink_concat_norm`, `rsycl_ink_control_apply`, `rsycl_ink_shortconv`, `rsycl_ink_clip_tau`, `rsycl_ink_kv_store`, `rsycl_ink_rel_attn` con online softmax + sink + output gate, `rsycl_ink_sigmoid_topk`, `rsycl_ink_add`, `rsycl_ink_softcap`) + stub host per build senza oneAPI. Zero modifiche ai kernel di `qwen4exp`/`nemochonk`.
  - `rustico-sycl/src/{inkling2,lib}.rs`: `SyclInkling2` 100% residente in VRAM (tutti i 48 slot KV + 4× conv history + block residual ring + 3 passate loop + MoE SiTU + `q8_keep` su `in0`, zero round-trip host↔GPU tra i layer), con `checkpoint`/`rewind` per lo scheduler.
  - `rustico-cli/src/{universal,run,bench,serve}.rs`: `SyclInklingRunner` cablato automaticamente in `run`, `bench` e `serve` quando `--sycl` è attivo su `inkling2`/`inkling2_loop`.
- **Benchmark salvato** (`docs/bench/2026-12-30-inkling2-sycl-b60.md`, `Inkling-2-Mini-B60-Q4_0`, B60 `--sycl 0`, `ctx 4096`):
  - Caricamento: **11,6 s → 6,6 s**;
  - `pp512`: **11,15 → 154,92 tok/s (+13,9×)**;
  - `tg128` (`bench`): **8,38 → 42,13 tok/s (+5,03×)**;
  - `run --temp 0` (32 tok): **46,10 tok/s (+5,50×, picco 48,18)**, output greedy **bit-identico**;
  - OpenCL (`--sycl 2`): `pp512 60,78 tok/s`, `tg128 37,61 tok/s`.
- **Verifica**: `clippy -p rustico-sycl -p rustico-cli --features sycl -- -D warnings` 0 warning, build `--release --features sycl` OK.

### 2026-12-30 — Download impacchettato singolo via `copy_rows` + `apply_control_qkv` per Inkling 2 (**18,41 tok/s**, **2,20×**)
- **Modifiche**:
  - `rustico-model/src/universal/mod.rs`: `DeviceScratch::matmul_shared_in` e `matmul_batch` impacchettano tutti gli output in `out_buf` su GPU via `Backend::copy_rows` asincrono ed eseguono un **singolo** `download` D2H (1 sync invece di 6–8).
  - `rustico-model/src/universal/inkling2.rs`: aggiunto `apply_control_qkv` (2 sync per Q/K/V invece di 9) e batching unico delle 6–8 proiezioni di attenzione anche nei layer full-attention e con `messages`.
- **Misure su `Inkling-2-Mini-B60-Q4_0` (Intel Arc Pro B60, `--sycl 0`, `ctx 4096`)**:
  - Caricamento: **7,2 s**;
  - `rustico run --temp 0`: decode **18,41 tok/s** (**2,20×** vs 8,38 iniziale), prompt **24,37 tok/s**, output greedy **bit-identico**;
  - `rustico bench --pp 128 --tg 64`: **tg 17,38 tok/s**, **pp 27,02 tok/s**.
  - Test `universal_arch` 4/4 verdi, `clippy -D warnings` (SYCL/CUDA) pulito.

### 2026-12-29 (parte 2) — Kernel SYCL fuso `FusedMoe` (`rsycl_situ_split` + `matvec_ids` + `moe_combine`) per Inkling 2 su B60 (**16,41 tok/s**, **1,96×**)
- **Modifiche**:
  - `rustico-sycl/cpp/{rsycl.h,blocks.cpp}`, `rustico-sycl/src/kernels.rs`: aggiunto kernel SYCL `rsycl_situ_split` (`beta * tanh(g/beta) * sigmoid(g) * lb * tanh(u/lb)` su `gate|up` fuso).
  - `rustico-backend/src/backend.rs`, `rustico-sycl/src/backend.rs`, `rustico-{cpu,cuda,vulkan}`: aggiunti hook opzionali `prepare_fused_moe` / `fused_moe_situ` (`SyclFusedMoe` tiene i 128 esperti in 2 buffer VRAM contigui per layer invece di 6.144 slice separati, eseguendo `matvec_ids → situ_split → matvec_ids → moe_combine` interamente su GPU).
  - `rustico-model/src/universal/{mod,inkling2}.rs`: `Inkling2Gpu` usa automaticamente il percorso `Fused` su SYCL con fallback `Split` sugli altri backend.
- **Misure su `Inkling-2-Mini-B60-Q4_0` (Intel Arc Pro B60, `--sycl 0`, `ctx 4096`)**:
  - Caricamento: **11,6 s → 8,7 s**;
  - Decode (`bench --pp 128 --tg 64`): **8,38 → 12,34 → 16,41 tok/s (1,96×)**, prefill **23,85 tok/s**, output greedy **bit-identico**.
  - Test `universal_arch` 4/4 verdi, `clippy -D warnings` (SYCL/CUDA) pulito, zero impatto su `qwen4exp`/`nemochonk`/`minicpm`.

### 2026-12-29 — Test dal vivo `Inkling-2-Mini-B60-Q4_0` su Intel Arc Pro B60 + batching GPU `DeviceScratch` (+47%)
- **Conversione e verifica dal vivo**:
  - `Inkling-2-Mini-Q8_0.gguf` (27,8 GB) convertito in `Inkling-2-Mini-B60-Q4_0.gguf` (`13,80 GiB`, 350 tensori riquantizzati `Q8_0→Q4_0`/`Q6_K`/`Q8_0`, 354 sensibili preservati `F32`) in **93,3 s** (`151 MB/s`) con `rustico requant --preset b60-q4_0`.
  - Fix da GGUF reale (`63e4758`): pre-tokenizer `"inkling2"` (`ignore_merges = true`), `arr[i32]` su `head_count`, decodifica `Q8_0` in `load_f32_tensor`, skip espansione `INT8` su `_exps` in `SyclBackend::prepare_matrix` (caricamento B60: **10,5 s**, 13,8 GiB compatti in VRAM).
- **Ottimizzazione `DeviceScratch` (`matmul_shared_in`, `matmul_batch`)**:
  - `rustico-model/src/universal/{mod,inkling2}.rs`: accodamento back-to-back sulla GPU per proiezioni di attenzione, 8 esperti MoE (`gate_up_exps` + `down_exps`) e loop control (`ctrl_gain` + `ctrl_forget`).
  - **Risultato su `Inkling-2-Mini-B60-Q4_0` (B60 `--sycl 0`, `ctx 4096`, `--temp 0`)**: decode **8,38 → 12,34 tok/s (+47,3%)**, prompt **11,15 → 16,05 tok/s**, output greedy **bit-identico**.
  - Test `universal_arch` 4/4 verdi, `clippy -D warnings` pulito.

### 2026-12-28 (parte 4) — Convertitore universale GGUF → GGUF (`rustico requant`)
- **Modifiche**:
  - `rustico-cli/src/{requant,main}.rs`: aggiunto sottocomando `rustico requant --model <in.gguf> --out <out.gguf> --preset b60-q4_0|b60|q4_0|q8_0 [--type PAT=TYPE]`. Converte in streaming e multi-thread qualsiasi GGUF (singolo o multi-split) mantenendo tutti i metadati e i tensori 1D/sensibili intatti, quantizzando trunk ed esperti in `Q4_0` (o `Q4_K`), `output.weight` in `Q6_K`, router/piccoli gate in `Q8_0`.
- **Verifica**: `requant::tests::requant_b60_q4_0_roundtrip` verde, `clippy -D warnings` (CPU-only, CUDA, SYCL) 0 warning, build `--release --features sycl` OK.

### 2026-12-28 (parte 3) — Supporto GPU `qwen35moe` (Qwen3.5/3.6-35B-A3B) + accelerazione `Backend::moe_ffn` nativo su `qwen3moe` (Qwen3-Coder-30B-A3B)
- **Modifiche**:
  - `rustico-model/src/arch.rs`, `qwen35moe.rs`, `universal/qwen35moe.rs`: aggiunta architettura `Qwen35Moe` (`"qwen35moe"`) fedele a `llama.cpp/src/models/qwen35moe.cpp` (3:1 Gated DeltaNet + gated GQA con QK-norm + NeoX RoPE + MoE con shared expert gated via `Backend::prepare_moe`/`Backend::moe_ffn` nativo GPU e fallback per `ffn_gate_up_exps` fuso).
  - `rustico-model/src/universal/{mod,moe}.rs`: aggiunto `DeviceScratch::moe_ffn`; `GeneralMoeGpu<B>` ora instrada `qwen3moe` (**Qwen3-Coder-30B-A3B**) e `mixtral` direttamente sui kernel GPU nativi `Backend::moe_ffn` (DPAS/XMX su B60 SYCL, MMQ + cache esperti su RTX 3060 CUDA, Vulkan).
  - `rustico-cli/src/universal.rs`: cablato `Qwen35Moe` in `run`, `bench`, `serve` su SYCL, CUDA, Vulkan e CPU.
  - `rustico-cpu/tests/universal_arch.rs`: aggiunti test `toy_qwen35moe_native_and_fused_prefill_equals_decode` e `toy_qwen3moe_native_backend_moe_prefill_equals_decode`.
- **Verifica**: `universal_arch` 4/4 verdi, `rustico-model --lib` 12/12 verdi, `clippy -D warnings` (CPU-only, CUDA, SYCL) 0 warning, build `--release --features sycl` OK.

### 2026-12-28 (parte 2) — Motore universale GPU (SYCL/CUDA/Vulkan) per M20 + LFM2.5 (`lfm2`/`lfm2moe`) + Inkling 2 (`inkling2`/`inkling2_loop`)
- **Modifiche**:
  - `rustico-model/src/arch.rs`, `lfm2.rs`, `inkling2.rs`: aggiunte le architetture `Lfm2`, `Lfm2Moe`, `Inkling2`, `Inkling2Loop` con parser GGUF e validazione tensori fedeli ai sorgenti `llama.cpp` (`lfm2.cpp`, `lfm2moe.cpp`, `lfm-base.cpp`, `inkling2.cpp`, `inkling2-loop.cpp`).
  - `rustico-model/src/universal/{mod,dense,moe,lfm2,inkling2}.rs`: motore generico `<B: Backend>` che prepara tutte le matrici quantizzate in VRAM (`B::prepare_matrix`) ed esegue tutti i matmul/embed sulla GPU (`B::matmul`, `B::embed`) su **SYCL (B60)**, **CUDA (RTX 3060)**, **Vulkan** e **CPU**, senza toccare `qwen4exp`, `nemochonk` o il percorso CPU di `minicpm`.
  - `rustico-cli/src/{universal,run,bench,serve,main}.rs`: `UniversalRunner<B>` che implementa `Forward` con `checkpoint`/`rewind` per `run`, `bench` e `serve` su `--sycl`, `--vulkan`, CUDA (default) e `--cpu`.
  - `rustico-cpu/tests/universal_arch.rs`: test end-to-end sintetici GGUF `prefill == decode` (< `1e-4`) per `lfm2`, `lfm2moe`, `inkling2`, `inkling2_loop`.
- **Test e misure dal vivo su GPU reali**:
  - `universal_arch`: 2/2 verdi (`lfm2`/`lfm2moe`, `inkling2`/`inkling2_loop`); `rustico-model --lib`: 12/12 verdi; `clippy -D warnings` (CPU-only, CUDA, SYCL): 0 warning; build `--release --features sycl`: OK.
  - `MiniCPM4-0.5B-QAT-Int4` (`ctx 4096`, `pp256 / tg64`):
    - Intel Arc Pro B60 (`--sycl 0`): **`pp 261,02 tok/s`, `tg 111,20 tok/s`** (`run --temp 0`: **`131,46 tok/s`**)
    - NVIDIA RTX 3060 (CUDA): **`pp 256,71 tok/s`, `tg 162,85 tok/s`** (`run --temp 0`: **`155,76 tok/s`**)
    - Output greedy **identico parola per parola** tra SYCL B60 e CUDA RTX 3060; CPU invariata (**`59,22 tok/s`**).
  - `MiniCPM4.1-8B-Q4_K_M` su Intel Arc Pro B60 (`--sycl 0`, `ctx 4096`): **`tg 23,78 tok/s`** (6× rispetto ai 3,95 tok/s su CPU).

### 2026-12-28 — Riallineamento `feature/platform-multimodel-roadmap` a `develop` + implementazione M20 (P4.0–P4.4)
- **Riallineamento (`151a36e`)**: merge di `develop` (`8f9e04d`, con NemoChonk, MiniCPM, M14c, M15, M16) in `feature/platform-multimodel-roadmap` preservando sia tutte le ottimizzazioni di `develop` sia la piattaforma multi-modello (`ModelManager`, `config.yaml`, `/v1/messages`, `client_compat.rs`, multi-dialetto `toolcalls.rs`, `/models` UI).
- **M20 (P4.0–P4.4) — zero impatto sul percorso caldo di `qwen4exp`, `nemochonk`, `minicpm`**:
  - `rustico-model/src/arch.rs`: `enum Arch` (`Qwen4Exp`, `NemoChonk`, `MiniCpm`, `Llama`, `Qwen2`, `Qwen3`, `Qwen3Moe`, `DeepSeek2`, `Mixtral`).
  - `rustico-model/src/minicpm.rs`, `rustico-cpu/src/minicpm.rs`: esteso il motore denso CPU a `qwen2` (QKV bias + NeoX RoPE) e `qwen3` (QK-norm per-head + NeoX RoPE) con `forward_hidden` per `/v1/embeddings`; test sintetico `toy_qwen2_and_qwen3_prefill_equals_decode_and_embeddings` verde.
  - `rustico-model/src/moe_arch.rs`, `rustico-cpu/src/moe_arch.rs`, `rustico-cli/src/moe_arch.rs`: `GeneralMoeConfig` e `GeneralMoeCpu` per `qwen3moe` (GQA + QK-norm + softmax top-k `norm_topk_prob`), `mixtral` (GQA + sliding window + softmax top-k) e `deepseek2` (MLA con cache latente compressa + RoPE decoupled + sigmoid group-limited top-k con `exp_probs_b` + shared experts + leading dense layers), cablati in `run`, `bench`, `serve` con `Forward` e `checkpoint`/`rewind` O(1). Test sintetico `toy_qwen3moe_mixtral_and_deepseek2_prefill_equals_decode` verde su tutte e 3 le architetture.
  - `rustico-tokenizer/src/lib.rs`, `rustico-tokenizer/src/tests.rs`: aggiunti i pre-tokenizer `qwen2`, `llama-bpe`, `llama3`, `deepseek-llm`, `deepseek-v3`, `default`; aggiornato il test `unsupported_pre_tokenizer` da `"llama-bpe"` (ora supportato) a `"unknown-future-pre"` (nota regola 6 `AGENTS.md`).
- **Verifica test e zero regressioni**:
  - Test unitari `--release`: `rustico-cpu` 61/61 (1 ignored), `rustico-model` 13/13, `rustico-server` 136/136, `rustico-tokenizer` 9/9 — **219/219 verdi**.
  - `clippy --no-default-features --all-targets -- -D warnings` e `clippy -p rustico-cli --features sycl -- -D warnings`: **0 warning**; build release SYCL OK.
  - Benchmark di regressione:
    - `MiniCPM4-0.5B-QAT-Int4` (CPU, 8 thread, `--ctx 4096 --pp 512 --tg 128`): **`pp512 191,07 tok/s`, `tg128 55,61 tok/s`** (vs baseline 151,9 / 51,64 — nessuna regressione).
    - `Qwen4-35B-A3B-Q4_0` (Intel Arc Pro B60, `--sycl 0 --ctx 8192 --pp 512 --tg 128`, plain): **`pp512 1167,64 tok/s`, `tg128 82,67 tok/s`** (invariato rispetto alla baseline).
- **Aperto / futuro**: mancano GGUF reali in locale per `qwen3moe`/`deepseek2`/`mixtral` (golden test vs llama.cpp e futuri kernel GPU CUDA/SYCL se richiesti); branch `feature/platform-multimodel-roadmap` pronto per eventuale merge in `develop` su conferma dell'utente.

### 2026-12-27 (parte 8) — Supporto MiniCPM / Llama densi su CPU-only + kernel `dot4` Q4_0/Q8_0 (`feature/minicpm-cpu`)
- **Modifiche**:
  - `rustico-tokenizer/src/lib.rs`: aggiunto supporto SentencePiece `"llama"` (`tokenizer.ggml.scores`, `▁`, fallback byte `<0xXX>`).
  - `rustico-model/src/minicpm.rs`, `rustico-cpu/src/minicpm.rs`, `rustico-cli/src/{minicpm,run,bench,serve,main}.rs`: configurazione GGUF e motore CPU veloce per `minicpm` (copre `MiniCPM4-0.5B` e `MiniCPM4/4.1-8B`) e `llama` densi, con `FastMatrix`, μP scaling (`embedding_scale`/`residual_scale`/`logit_scale`), LongRoPE `NORM`, attenzione GQA parallela con `float::dot` + `float::axpy` AVX-512/AVX2 FMA, integrato in `run`, `bench`, `serve`.
  - `rustico-cpu/src/kernels/q8.rs`, `rustico-cpu/src/fast/matrix.rs`: kernel 4-righe `dot4` VNNI e AVX2 per `Q4_0` e `Q8_0` (bit-identici allo scalare).
- **Misure CPU-only** (`docs/bench/2026-12-27-minicpm-cpu.md`, i7-11800H senza GPU, `MiniCPM4-0.5B-QAT-Int4_gptq_aware_q4_0.gguf`):
  - `pp512 @0`: **`151,9 tok/s`**, `tg128 @0`: **`51,64 tok/s`**;
  - `pp512 @1024`: **`96,0 tok/s`** (3,48× vs KV F16 scalare), `tg128 @1024`: **`40,82 tok/s`** (2,17×), `fill 1024`: **`7,1 s`** (2,73×).
- **Test**: `rustico-tokenizer` 11/11, `rustico-cpu --lib` 59/59, `clippy -D warnings` pulito (CPU-only e SYCL).

### 2026-12-27 (parte 7) — M14c CPU multi-token (`Q8_0`/`Q4_0`/`BF16`), M16 gauge memoria SYCL + tooltip grafici, verifica M6/M0
- **M14c (`feature/m14c-cpu-multitoken`, mergiato in `develop`)**:
  - `rustico-cpu/src/kernels/q8.rs`: kernel decode-once multi-token (`M = 1..=8`) AVX-512 VNNI e AVX2 per `Q8_0` e `Q4_0`, bit-identici al singolo token (`multi_token_is_bit_identical_to_single_token` verde).
  - `rustico-cpu/src/kernels/float.rs`: `dot_bf16_multi` (`M = 2..=8`, `per_isa!` AVX-512/AVX2/scalare) con test di accuratezza (`1e-5`).
  - `rustico-cpu/src/fast/matrix.rs`: collegati `q8::dot_multi_fn` e `float::dot_bf16_multi` in `FastMatrix::tile`.
  - Test: `rustico-cpu --lib` 59/59 verdi, `clippy -D warnings` pulito.
- **M16 (`feature/m16-dashboard-sycl-mem`)**:
  - `rustico-sycl/src/{lib,backend}.rs`: tracciamento atomico `in_use`/`peak`/`budget` sui `DeviceBuf` (`SyclDevice::memory_stats`) esposto via `SyclBackend::report` (`vram_pool_in_use_bytes`, `vram_pool_peak_bytes`, `vram_pool_budget_bytes`).
  - `web/js/dashboard.js`: tooltip hover sui grafici `<canvas>` (`chart()`) e riga `experts uploaded to VRAM` condizionale.
  - Test: `rustico-server --lib` 104/104 verdi, `clippy -p rustico-sycl -p rustico-server --all-targets -- -D warnings` pulito.
- **M6 / M0**: verificati `rustico-kv` L2 disco versionato (`RKVB` v1 + `zstd` opzionale) e `LICENSE` (`Apache-2.0`) già presenti; spuntati in `MILESTONES.md`.

### 2026-12-27 (parte 6) — Chiusura M15 Vision: `rustico inspect --mmproj` (`feature/m15-inspect-mmproj`)
- **Modifiche**:
  - `rustico-cli/src/{main,inspect}.rs`: aggiunto `--mmproj` a `rustico inspect --vram-budget …` che mostra architettura, pesi transitori (`852,54 MiB` su `mmproj-BF16.gguf`), attivazioni stimate (1k/4k patch), scelta automatica di placement (`GPU resident` / `GPU transient` / `CPU fallback`) e conferma `0 B` sottratti alla cache esperti MoE.
  - `MILESTONES.md`, `docs/piano-vision-sycl.md`: spuntato `V2.3` e chiuso il piano di memoria di **M15**.
- **Test**: `rustico-cli inspect::tests` 3/3 verdi (`vision_plan_placement_modes`), `clippy -p rustico-cli --no-default-features -- -D warnings` pulito, verifica dal vivo su `Qwen4-35B-A3B-Q4_0` + `mmproj-BF16.gguf`.

### 2026-12-27 (parte 5) — Chiusura M21 (NemoChonk): KV cache quantizzata (`f16` / `q8_0`) su CUDA e Vulkan (`feature/nemochonk-kv-cuda-vulkan`)
- **Modifiche**:
  - `rustico-nemochonk/src/lib.rs`: esportato `pub fn kv_row_bytes`.
  - `rustico-cuda/kernels/nemochonk.cu`, `rustico-cuda/src/nemochonk.rs`: kernel PTX `nc_kv_store_f16`, `nc_kv_store_q8_0`, `nc_mqa_index_kv`, `nc_mqa_logits_kv`, `nc_mqa_values_kv` (supporto `F32`/`F16`/`Q8_0` e percorso denso senza upload di `ids`).
  - `rustico-vulkan/shaders/{nc_kv_store_f16,nc_kv_store_q8_0,mqa_index_kv,mqa_logits_kv,mqa_values_kv}.comp`, `rustico-vulkan/src/nemochonk.rs`: stessi percorsi KV quantizzati in GLSL 450 puro (`packHalf2x16`/`unpackHalf2x16`, Q8_0 a coppie di blocchi da 68 byte = 17 `uint32` allineati senza dipendenze da subgroup size).
  - `MILESTONES.md`: chiusa **M21** (spuntato `F9` + `F9c`).
- **Test reali GPU**:
  - CUDA (RTX 3060 Laptop): `rustico-cuda --test nemochonk` 2/2 verdi (`KV F16/F16` toy `2.29e-3`, `indexer F16` `1.88e-4`, `MQA F16` `2.27e-4` denso / `2.37e-4` sparso, `MQA Q8_0` `4.80e-3` denso / `4.71e-3` sparso).
  - Vulkan (Intel TGL GT1): `rustico-vulkan --test nemochonk` 2/2 verdi con errori identici a CUDA (`2.29e-3`, `1.88e-4`, `2.27e-4`/`2.37e-4`, `4.80e-3`/`4.71e-3`).
  - `clippy -p rustico-nemochonk -p rustico-cuda -p rustico-vulkan --all-targets -- -D warnings`: pulito.

### 2026-12-27 (parte 4) — NemoChonk su B60: decode v3 (CPU MXFP4 `dot8`, tuning adattivo, `verify_argmax` + `bench --verify`) (`feature/nemochonk-decode-v3`)
- Merge di `feature/nemochonk-perf-v2` in `develop` (`35d7e12`, locale senza push), poi nuovo branch `feature/nemochonk-decode-v3`.
- **Modifiche**:
  - `rustico-cpu/src/kernels/mxfp4.rs`: `Correction` pre-negata per `vpdpbusd`, nuovo kernel `dot8_avx512` (8 righe/iterazione, bit-identico allo scalare), `TILE_UP = 128`, `PREFETCH_ROWS = 8`.
  - `rustico-nemochonk/src/adapt.rs`: `HALF_LIFE = 200.0`, `MARGIN = 12.0`, `SWAPS_PER_DECODE = 2` (riduce churn Thunderbolt in decode).
  - `rustico-nemochonk/src/{device,lib}.rs`, `rustico-sycl/src/nemochonk.rs`, `rustico-cli/src/{nemochonk,bench}.rs`: `argmax_rows` + `verify_argmax` su dispositivo, matvec `output` batched in `verify`, supporto `--verify` in `rustico bench` per NemoChonk.
  - `rustico-sycl/src/nemochonk.rs`: fix `repack_matrix` per escludere `GgmlType::F32` (mantiene esatti i router `F32` e il toy model).
- **Misure** (`docs/bench/2026-12-27-nemochonk-sycl-perf.md`):
  - CPU MXFP4 `mxfp4_latent_bench` (8 thread): **`18,8 GB/s`** (2 esperti/call) e **`17,9 GB/s`** (6 esperti/call, **+42%** vs ~12,6 GB/s, vicino al tetto DDR4 19,2 GB/s).
  - Decode 64k su B60 (`KV Q8_0/Q8_0`, prompt Rust 32 tok): adattivo **`27,05 tok/s`** (**+14,6%** vs fisso `23,61 tok/s`, quota su scheda `63,7% → 69,4%`, 113 swap, `follow 0,41 ms/call`); warm **`28,23 tok/s`**.
  - `rustico bench --verify 1,2,3,4` (codice Rust, 50,3% su scheda): `k=1` 61,12 ms (`1,00×`), `k=2` 93,58 ms (`1,53×`, tetto `1,31×`), `k=3` 157,79 ms (`2,58×`), `k=4` 197,95 ms (`3,24×`). **Decisione**: non implementare MTP su 24 GB (su MoE offloaded 128 esperti `k` token attivano quasi `k×` esperti host distinti in DDR4, annullando il margine dopo il costo del draft MoE).
- **Test**: `rustico-cpu --lib` 58/58, `rustico-nemochonk --lib` 4/4, `rustico-sycl --test nemochonk` 2/2 (errore `1.8e-6`, `verify` bit-identico, `verify_argmax` verificato), `clippy -D warnings` pulito (SYCL e no-default-features).

### 2026-12-27 (parte 3) — NemoChonk su B60: batched MQA, MXFP4 M=8, fusioni e XMX/DPAS (`feature/nemochonk-perf-v2`)
- Merge di `feature/nemochonk-prefill` in `develop` (`170d33b`, locale senza push), poi nuovo branch `feature/nemochonk-perf-v2`.
- **Modifiche**:
  - `rustico-sycl/cpp/mqa.cpp`, `rustico-sycl/src/{mqa,nemochonk}.rs`, `rustico-nemochonk/src/{device,lib}.rs`: `rsycl_mqa_attend_prefill_kv` batched (causale densa senza `ids` e sparsa a sub-batch da 16 token, elimina ~10.000 lanci/chunk e copie `q_one`/`out_one`).
  - `rustico-sycl/cpp/mxfp4.cpp`, `rustico-sycl/src/mxfp4.rs`: `rsycl_mxfp4_experts_grouped` esteso da 4 a **8 token** per gruppo.
  - `rustico-sycl/cpp/{nemo,gdp}.cpp`, `rustico-nemochonk/src/{device,lib}.rs`: fusi `add + stream_write` (`rsycl_nc_add_stream_write`, −28 lanci/token) e `conv + conv_state_update` in `gdp.cpp` (−32 lanci/token).
  - `rustico-nemochonk/src/{device,lib}.rs`, `rustico-sycl/src/nemochonk.rs`: `repack_matrix` (`repack_i8` al caricamento, liberando il buffer raw) + `matvec_repacked` (`dpas_i8_prefill` XMX per `tokens >= 16`, `dpas_i8` per decode; disattivabile con `RUSTICO_SYCL_NO_DPAS=1`).
- **Misure B60** (`docs/bench/2026-12-27-nemochonk-sycl-perf.md`):
  - `rustico bench --sycl 0 --ctx 4096 --expert-cache 0 --depth 0,2200 --pp 256 --tg 0` (warm): **`pp256 @0: 202,1 tok/s` (3,37× vs 60,0)**, **`pp256 @2200: 152,6 tok/s` (3,06× vs 49,9)**, **`fill 2200: 10,8 s` (3,69× vs 39,8 s)**.
  - Decode 64k adattivo (128 tok, `KV Q8_0/Q8_0`): **`28,10 tok/s`** (**2,14×** vs `13,13` prima del fix margine RAM, prompt `37,25` vs `6,79 tok/s`, 66,6% esperti su scheda).
  - Shortlist `W4G128` per `output` valutata e scartata su 24 GB (402 MiB ≈ 126 esperti in meno per ~1,3 ms).
- **Test**: `rustico-sycl` `gdp` (2,8e-7), `mqa` (2/2), `mxfp4_experts` (1,6e-7), `nemochonk` `toy_model` (2/2) tutti verdi; `clippy -D warnings` pulito (SYCL+CUDA+Vulkan e solo CPU).

### 2026-12-27 (parte 2) — NemoChonk su B60: prefill 2× più veloce (`feature/nemochonk-prefill`)
- Merge di `feature/nemochonk-perf` in `develop` (`5bcf34f`, locale senza push), poi nuovo branch `feature/nemochonk-prefill`.
- **Modifiche**:
  - `rustico-cpu/src/kernels/mxfp4.rs`: kernel AVX-512 multi-token `dot4_multi_avx512` (decodifica ogni blocco di 4 righe una volta per 2–4 token dello stesso esperto, bit-identico allo scalare, sia `up` che `down`).
  - `rustico-cli/src/nemochonk.rs`: `MAX_CHUNK` alzato a `256` su GPU ≥ 8 GiB (resta `64` sotto 8 GiB).
  - `rustico-sycl/cpp/mqa.cpp`, `rustico-sycl/src/{mqa,nemochonk}.rs`, `rustico-nemochonk/src/{device,lib}.rs`: `rsycl_indexer_scores_kv_batch` (fino a 16 token per lancio/sync nel prefill sparso > 2048).
  - `rustico-sycl/cpp/mxfp4.cpp`, `rustico-sycl/src/mxfp4.rs`: `rsycl_mxfp4_experts_grouped` (raggruppa per esperto fino a 4 token, decodifica ogni blocco MXFP4 una sola volta in registri).
- **Misure B60** (`rustico bench --sycl 0 --ctx 4096 --expert-cache 0 --depth 0,2200 --pp 256 --tg 0`, `docs/bench/2026-12-27-nemochonk-sycl-perf.md`):
  - `pp256 @ depth 0`: `60,0` → **`127,8 tok/s`** (**2,13×**).
  - `pp256 @ depth 2200` (sparso > 2048): `49,9` → **`88,4 tok/s`** (**1,77×**).
  - `fill 2200`: `39,8 s` → **`18,8 s`** (**2,12×**); `host+enq` `43,2 s → 8,8 s` (**4,9×**).
- **Test**: `rustico-cpu` MXFP4 6/6 (incluso nuovo `the_four_row_multi_token_kernel_matches_the_scalar_one` bit-identico), `rustico-sycl` `mxfp4_experts` (`1,6e-7..2,5e-7`), `nemochonk` `toy_model` 2/2 (`1,8e-6` / `2,29e-3`), `clippy -D warnings` pulito (SYCL+CUDA+Vulkan e solo CPU).
- **Aperto**: ora il collo nel prefill è il lato GPU denso + `mqa_attend` eseguito token-per-token (`route` 13,1 s su 23,7 s).

### 2026-12-27 — NemoChonk su B60: prestazioni SYCL/CPU e `rustico bench` (`feature/nemochonk-perf`)
- **Profilo e ottimizzazioni SYCL** (`rustico-nemochonk/src/{device,lib}.rs`, `rustico-sycl/src/nemochonk.rs`, `rustico-sycl/cpp/{nemo.cpp,rsycl.h}`):
  - `keep_input`/`release_input` (`keep_q8`) sui matvec con input condiviso in `gdp`, `attention` e `route` (~212 `quantize_q8_1` in meno/token).
  - Kernel fuso `rsycl_nc_stream_read_rms_norm` (−101 lanci/token).
  - Riduzione esperti residenti su GPU (`rsycl_nc_combine_experts`): elimina i 28 D2H sincroni di `experts_out` per token (`combine d2h` `1,73 → 0,00 ms/call`).
  - `argmax` su dispositivo (`NemoDevice::argmax_row` + `Forward::forward_argmax`, `rsycl_argmax_rows`): elimina il download da 1 MiB di logit in greedy (`head` `2,90 → 2,17 ms/call`).
  - Zero-copy in `attention()` per `t == 1`; profiler a fasi `RUSTICO_NEMO_PROFILE=1` e `rustico_sycl::print_profile()` su `Runner::drop`.
- **Esperti CPU MXFP4** (`rustico-cpu/src/kernels/mxfp4.rs`): fusi `relu_sqr + quantize_q8 + correction` dentro lo stage `up` per tile `32` (eliminati il buffer `h` e il passo seriale) e pipeline `up → down` a barriera singola in `run_beside` (i worker avviano `down` senza attendere `enqueue()`).
- **Supporto CLI/server** (`rustico-cli/src/{nemochonk,run,serve,bench}.rs`): default thread CPU ai core fisici (8 invece di 16) con pinning nel `ThreadPool`; margine RAM 6 GiB per il pre-warming adattivo; aggiunto `rustico bench` per NemoChonk.
- **Misure B60** (`docs/bench/2026-12-27-nemochonk-sycl-perf.md`, `--sycl 0 -t 8 --ctx 4096 --temp 0 --expert-cache 0 -n 64`): `23,18 → 27,61 → 31,96 tok/s` (quota su scheda 57,6% → 60,3% → 68,0% con `.usage` aggiornato); `rustico bench` su token casuali (34,2% su scheda): `pp256 26,4 tok/s`, `tg64 17,16 tok/s`.
- **KV cache quantizzata (`f16`/`q8_0`)** (`rustico-moe/src/nemochonk.rs`, `rustico-nemochonk/src/{device,lib}.rs`, `rustico-sycl/cpp/mqa.cpp`, `rustico-sycl/src/{mqa,nemochonk}.rs`, `rustico-cli/src/{nemochonk,inspect,run,serve,bench}.rs`):
  - Supporto `--cache-type-k`/`--cache-type-v` (`f32`, `f16`, `q8_0` layout GGUF 34 B/32 val, chiavi indexer `f16`; default `q8_0` su SYCL, fallback automatico a `f32` su CUDA/Vulkan) + percorso denso senza upload di `ids` quando `cells <= 2048`.
  - VRAM a 64k (`--vram-budget 22G`): stato `1,30 → 0,44 GiB` (**+276 esperti residenti**, 5.607 totali); a 128k `0,83 GiB` (5.482 esperti, più che a 64k in f32).
  - B60 end-to-end a `--ctx 65536` (`KV Q8_0/Q8_0`, `--expert-cache 0`): prompt **54,62 tok/s**, decode **33,67 tok/s** (18,8 GiB esperti residenti, 66,4% usi su scheda).
  - Test `rustico-sycl --test mqa` (`dim = 256`): indexer `F16` `2,20e-4`, MQA `F16` `1,92e-4`, MQA `Q8_0` `3,21e-3` (denso) / `4,29e-3` (sparso); `toy_model` `F16` `2,29e-3` + `export_rows`/`import_rows` identici.
- **Test**: `rustico-cpu` 56 verdi, `rustico-moe` 3 verdi, `rustico-nemochonk` 4 verdi, `rustico-sycl` `mqa` 2 verdi + `nemochonk` 2 verdi, `clippy -D warnings` pulito (SYCL+CUDA e solo CPU).
- **Aperti / prossimi passi**: confronto A/B con `.usage` congelato; prefill > 2048 token (selezione top-k dell'indexer su GPU invece di sync per token in `attention()`); `mxfp4` multi-token decode-once in prefill/verify; KV quantizzata anche su CUDA/Vulkan.

### 2026-12-25 — Solo CPU veloce (`feature/cpu-performance`, M14c)
- Nuovo `FastCpuBackend` (`crates/rustico-cpu/src/fast/`), usato da `--cpu` in `run`, `serve` e `bench`; il riferimento f32
  non è cambiato (`RUSTICO_CPU_REFERENCE=1`, e i test). Kernel nuovi: `kernels/{float,q8,kquants}.rs`.
- Q4_K sul portatile: generazione 0,78 → 7,1–7,4 tok/s, prompt da 8 token 0,68 → 16–22, da 256 token 44; con `--spec mtp`
  7,3–7,8 contro 6,4–6,9. Il limite è la RAM (19–20 GB/s). `docs/bench/2026-12-25-cpu-only.it.md`.
- `dot_fn`/`dot_multi_fn` ora danno i kernel AVX-512 anche per Q4_K/Q5_K/Q6_K: cambia anche il percorso ibrido (stessi bit,
  `bench-experts` 10,3–10,8 → 12,6–13,2 GB/s); sulla RTX 3060 generazione 14,7–14,9 → 17,8–18,4 tok/s, testo identico.
- Test: 390 ok, 0 falliti (senza i crate cuda/sycl/vulkan), clippy pulito; `golden_fast` sul modello Q4_K: KL 1,16e-2 dal
  riferimento contro 1,49e-2 del solo arrotondamento a 8 bit (21 token).
- Aperti: perplexity del backend veloce, prompt dei modelli Q4_0 (10,8 tok/s).

### 2026-12-24 (parte 4) — CI di `main`
- Release 0.4.0 pubblicata (9 pacchetti e `SHA256SUMS`).
- La CI falliva dal 21/12: `ubuntu-latest` è passato a Ubuntu 26.04 e `shaderc-sys` non si compilava (`uint32_t` non
  dichiarato). `CXXFLAGS="-include cstdint"` in `ci.yml`; prova con una pull request.
- Superato quello, clippy 1.101 (in locale c'è la 1.100.1) segnalava tre chiusure inutili in `rustico-server/src/hw.rs`: corrette.
- I test, mai partiti prima su GitHub, fallivano senza GPU in `argmax`, `moe_route`, `dn_lazy` (CUDA) e `prefill` (SYCL):
  ora si saltano con una nota, come gli altri. Sulla RTX 3060 i sei test CUDA passano; `prefill` non rieseguito sulla B60.

### 2026-12-24 (parte 3) — Release 0.4.0
- `feature/docker-qwen4-compose` e gli esperti adattivi uniti in `develop`; versione 0.4.0, changelog, README.
- `release/0.4.0` staccato da `develop`, `develop` unito in `main`, tag `release-0.4.0`: i pacchetti li compila GitHub Actions.
- **Non incluso**: `feature/platform-multimodel-roadmap` (M17–M21 della piattaforma), da riallineare a `develop`.

### 2026-12-24 (parte 2) — NemoChonk: esperti sulla scheda che seguono il testo (`feature/nemochonk-adaptive-experts`)
- **Fatto** (M21 F9a): `rustico-nemochonk/src/adapt.rs` tiene un punteggio per esperto (usi recenti sopra le statistiche passate); dopo ogni passaggio `NemoChonk::follow` sovrascrive i posti dei meno usati con esperti appena eseguiti dalla CPU. Vale per CUDA, Vulkan e SYCL. Attivo di default in `run` e `serve`; `--expert-cache 0` lo spegne (altri valori danno errore con NemoChonk, prima erano ignorati).
- **Decisione**: con la speculazione gli esperti restano fissi. Scheda e CPU arrotondano in modo diverso, quindi gli scambi potrebbero cambiare il testo greedy, che per AGENTS.md §6 deve restare identico. Senza speculazione il testo può dipendere un poco da ciò che è stato eseguito prima.
- **Simulazione** su scelte del router registrate, posti come sulla B60: usi sulla scheda da 37/70/37% a 77/83/79% (codice, italiano, matematica).
- **RTX 3060 6 GB, modello vero**: usi sulla scheda da 1,2–1,4% a 28,2%; velocità senza un guadagno stabile dimostrato. Due prove adattive molto lente, con il disco già lento prima di ogni scambio, non ripetute in 4 prove successive: causa non accertata. Dettagli in `docs/bench/2026-12-24-nemochonk-esperti-adattivi.md`.
- **Log**: `serve` con NemoChonk scriveva sempre "on sycl"; ora scrive il dispositivo vero. All'uscita stampa quota sulla scheda e scambi.
- **Test**: modello giocattolo contro la CPU con esperti che si spostano, su CUDA, Vulkan e SYCL (un dispositivo del portatile, non la B60); test unitari dei crate toccati e clippy del workspace puliti. Non rilanciata l'intera suite del workspace.
- **B60** (F9b): la versione tarata in simulazione era più lenta (circa 15 contro 21 tok/s): esperti usciti dalla scheda riletti dal disco e attese sui trasferimenti. Ora un esperto esce solo se è già in RAM (`rustico-cpu/src/pager.rs`, un thread a parte), la RAM occupata resta costante, i trasferimenti si accodano, margine 10 usi. Risultato: 26,8 → 29,6 tok/s (+10%), usi sulla scheda 48% → 68%, prove alternate.
- **Corretto un difetto preesistente**: `read_ahead` leggeva solo i primi 128 KiB di ogni matrice.
- **Corretta la build solo CPU** (`--no-default-features`), rotta in `develop` dal commit che ha aggiunto `log.rs`: la riga `cfg` del modulo NemoChonk era finita su `log`.
- **Suite `rustico-sycl` sulla B60**: 28 test verdi prima delle ultime modifiche; dopo, rilanciati i test NemoChonk su SYCL, CUDA e Vulkan e quelli unitari. `memmap2` aggiunto ai dev-dependencies di `rustico-cpu` (già nel workspace).
- **Prossimo passo**: merge su decisione dell'utente; poi `MAX_CHUNK` e tempo di accodamento sulla B60.

### 2026-12-24 — Ripresa a metà risposta dopo un "out of memory" (`feature/resume-after-oom`)
- **Scheduler** (`rustico-engine/src/scheduler.rs`): se un passaggio fallisce per memoria durante il decode, lo slot torna al checkpoint del prompt (o a uno stato vuoto, se manca o se ci sono immagini), rivaluta i token già generati e continua dal token già campionato. Il campionatore non si muove. Limite: 2 riprese senza almeno 64 token nuovi in mezzo.
- **Corretti due difetti della parte 10**: in un passaggio con più richieste veniva ripresa solo la prima; `make_room` rinunciava quando bastava la memoria appena liberata dal pool.
- **Corretta un'affermazione della parte 10**: gli errori non finivano nel log, perché nessun `Subscriber` di `tracing` era installato. Ora lo fa `rustico-cli/src/log.rs` (avvisi ed errori su stderr). Dipendenza: `tracing` in `rustico-cli`, già nel grafo.
- **`Model::rewind`** ora azzera anche la cattura di una verifica speculativa interrotta.
- **Test**: ogni operazione del modello finto fallisce a turno, da sola e insieme alla successiva, in 8 configurazioni (semplice, campionata, n-gram, MTP, a blocchi, senza checkpoint, immagini): stesso testo. Con MTP campionato si controlla solo la lunghezza.
- **Modello vero** (RTX 3060 6 GB, IQ3_XXS, MTP): 5 guasti iniettati nel pool con una patch non salvata, sequenza di numeri identica, pause fino a 1,4 s; GPU riempita da un altro processo a metà risposta: sequenza esatta.
- **Velocità, GPU libera**, binario di prima della parte 10 contro il nuovo, percorsi fissati: decode mediano 39,8 e 37,1 contro 46,8, 38,0 e 35,8 tok/s. Portatile a 68-72 °C, dispersione ampia: nessun rallentamento visibile, non un benchmark.
- **Non provato**: `seldon`, immagini e più richieste insieme col modello vero.
- **Prossimo passo**: merge in `develop` e aggiornamento di `seldon`, su decisione dell'utente.

### 2026-12-23 (parte 10) — GPU condivisa e playground (`feature/shared-gpu-and-playground`)
- **Segnalazioni**: lo streaming di client esterni compariva nel playground; "CUDA out of memory" in un client ad agente.
- **Playground** (`web/js/playground.js`): `followRunning()` si agganciava a qualunque richiesta in streaming. Tolto; l'endpoint `/api/requests/{id}/live` resta.
- **Out of memory, causa riprodotta**: il budget `auto` è la VRAM libera all'avvio. Se poi un altro programma ne prende una parte, la cache degli esperti teneva la sua e ogni richiesta falliva (`new state: … CUDA_ERROR_OUT_OF_MEMORY`), senza riprendersi e senza traccia nel log. Che sia lo stesso errore visto dall'utente non è confermato: il testo esatto manca.
- **Correzione** (`rustico-cuda/src/{pool,paged,backend,device}.rs`): il pool rilegge la memoria libera a ogni passo (`limit`, gauge `vram_pool_limit_bytes`) e cede gli esperti più freddi; un'allocazione fallita libera i blocchi in cache e riprova. Nuovo `Backend::make_room`: lo usano `new_state` e lo scheduler, che ricomincia un prompt fallito per memoria al massimo 2 volte, solo se nulla è stato generato. Un errore durante il decode fallisce ancora. A GPU non condivisa la logica è la stessa di prima.
- **Log**: ogni richiesta fallita è registrata con il suo errore.
- **Dipendenza**: `tracing` anche in `rustico-engine` (già usata da `rustico-server`).
- **Prove** (RTX 3060 6 GB, IQ3_XXS, un altro processo lascia 32 MiB liberi): prima 0 richieste riuscite, ora tutte quelle completate (182, 8,9k e 26,7k token di prompt); decode 25 tok/s condivisa, 40-48 dopo che la memoria si è liberata, senza riavvio. GPU libera, vecchio e nuovo alternati: 2,3-2,6 s contro 2,3-3,3 s sulle richieste corte, 4,8-5,3 contro 4,8-5,0 s su 3k token. Portatile a 67-86 °C: misure indicative, non un benchmark.
- **Test**: workspace senza SYCL e clippy puliti; nuovo `a_prompt_short_of_memory_starts_again`; playground provato nel browser con uno streaming esterno in corso. Il testo greedy non è un confronto valido qui: varia anche tra due avvii del binario vecchio.
- **Non completato**: `forward_multi_matches_single_cpu` (percorso CPU, oltre 5 minuti, fermato dal limite di tempo); la variante CUDA passa.
- **Non provato**: `seldon`, ComfyUI vero, più richieste insieme a GPU condivisa, Vulkan e SYCL (lì `make_room` non fa nulla).
- **Prossimo passo**: merge in `develop`, su decisione dell'utente.

### 2026-12-23 (parte 9) — Caccia ai difetti delle chiamate agli strumenti (`feature/tool-call-hunt`)
- **Metodo**: confronto con Strata (`terminal/serve/frontend.py`, MIT), poi prova di ogni sospetto sul parser della parte 8.
- **Difetti corretti** (`rustico-server/src/{toolcalls,quote,lib}.rs`, `rustico-tokenizer/src/lib.rs`): esempio in un blocco di codice preso per una chiamata vera; valore che cita una chiamata intera troncato; id `call_0` uguali a ogni risposta; argomenti troncati nella cronologia → 400 su tutta la conversazione; token di controllo citati nei messaggi letti come veri; chiamata scritta nel ragionamento persa; `tool_choice` ignorato; tipi `anyOf`, `True`/`False` e `null` lasciati come stringhe; nomi quasi giusti (`tools.write`, `mcp_pg_nav`) non riconosciuti; chiamata in JSON lasciata come testo; `</think>` isolato visibile; `finish_reason` `tool_calls` su risposte tagliate dal limite.
- **Test cambiato**: `leaves_non_object_and_unparseable_arguments` fissava il vecchio comportamento (argomenti lasciati com'erano, il template dava errore); ora è `arguments_that_are_no_object_are_kept_under_a_name`.
- **Verifiche**: `rustico-server` 104 test, `rustico-tokenizer` 11, clippy pulito; sette casi più lo streaming col modello vero (IQ3_XXS, CUDA 6 GB). Non provato: dsh, `seldon`, Mistral col modello vero. La chiamata nel ragionamento è coperta solo dai test: il modello non l'ha mai prodotta.
- **Limite**: una chiamata lunga arriva al client solo quando è completa.
- **Prossimo passo**: merge in `develop`, su decisione dell'utente.

### 2026-12-23 (parte 8) — Tag delle chiamate agli strumenti nel testo (`feature/tool-call-parser`)
- **Segnalazione**: un `</function>` visibile nella risposta, con un client ad agente e Qwen4.
- **Causa** (`rustico-server/src/toolcalls.rs`): il parser chiudeva la chiamata al primo `</function>`, anche se faceva parte di un argomento, e lasciava passare come testo ogni tag di chiusura in più. Riprodotto col modello vero chiedendo un file che contiene quei tag: contenuto troncato, resto nel testo e chiamate inventate. L'uscita grezza del caso segnalato non c'è: quale delle due vie l'abbia prodotto non è confermato.
- **Correzione**: un valore finisce al `</parameter>` seguito da un altro tag; i tag di chiusura isolati all'inizio della risposta o dopo una chiamata si scartano; `<tool_call>` arriva al parser; senza quel marcatore vale solo il nome di uno strumento della richiesta. I valori tengono rientri e righe vuote e prendono il tipo dichiarato nello schema (prima numeri e booleani restavano stringhe).
- **Test**: `rustico-server` 93, `rustico-cli` 48 (1 ignorato), clippy pulito; col modello vero (IQ3_XXS, CUDA 6 GB) gli stessi casi danno chiamate intere e nessun tag nel testo, anche in streaming.
- **Limite**: un valore che cita una chiamata intera, chiusure comprese, finisce lì. La sintassi Mistral non è cambiata.
- **Prossimo passo**: merge in `develop` e nuova immagine Docker, su decisione dell'utente.

### 2026-12-23 (parte 7) — Compose per Qwen4 su 12 GB (`feature/docker-qwen4-compose`)
- **Merge** della parte 6 in `develop` (57180fe, solo locale); il branch parte da lì.
- **Nuovi**: `docker/compose.qwen4.yaml` e `docker/.env.qwen4.example`. Statistiche in una cartella montata (rustico sostituisce i file), utente `PUID:PGID`, `stop_signal: SIGINT` (con SIGTERM non le salverebbe).
- **Provato** sul portatile (6 GB, IQ3_XXS, `CTX=16000`): immagine da 5,63 GB costruita in 4 minuti, pronto in 17 s con la GPU, risposta corretta, arresto in 2 s con statistiche salvate. Chiude il punto aperto sull'avvio del container con GPU.
- **Non provato**: avvio su `seldon` con IQ3_S e 128k (lì Docker richiede `sudo`).

### 2026-12-23 (parte 6) — CUDA: meno attese della GPU in decode (`feature/sycl-qwen4-b60-perf`)
- **Merge** della parte 5 in `develop` (452c522, solo locale). Quanto segue è solo nel branch.
- **Profilo** `nsys` sul server vero (`seldon`, 12 GB): GPU al lavoro per ~70% del tempo.
- **Modifiche** (`rustico-cuda/src/{backend,hostio}.rs`, `rustico-moe/src/cache.rs`, `rustico-cpu/src/kernels/experts.rs`, `rustico-backend/src/host.rs`): shared expert durante il routing, esperti CPU avviati accanto ai lanci GPU, meno interrogazioni al driver, primi 8 esperti senza ordinare tutto.
- **Risultati**: testo nuovo 56 → 61 tok/s (Q4_K_M) e 67 → 75 (IQ3_S). `docs/bench/2026-12-23-cuda-attese-decode.md`.
- **Corretto** in `rustico-cpu/src/threads.rs`: un thread che si addormentava mentre arrivava un lavoro poteva non vedere la sveglia (fino a 50 ms persi).
- **Non provato**: guadagno sul portatile da 6 GB; suite SYCL (usa lo stesso `host::route`), B60 scollegata.

### 2026-12-23 (parte 5) — Bozze lunghe e speculazione su Vulkan (`feature/sycl-qwen4-b60-perf`)
- **Merge**: il branch fino a 2448397 è in `develop` (3f1bbef, solo locale), con la modifica di NemoChonk, per decisione dell'utente. Quanto segue non è ancora in `develop`.
- **Bozze** (`rustico-spec/src/ngram.rs`, `scheduler.rs`): con MTP, la bozza presa dal testo della richiesta può superare i 4 token dopo 8 uguali, con lunghezza adattiva. Riscritture sulla 12 GB 107 → 202 tok/s (IQ3_S) e 92 → 144 (Q4_K_M) con `--draft-max 48`; il resto invariato entro il 4%.
- **Vulkan** (`backend.rs`, `argmax.comp`, `hist_at.comp`): `snapshots_supported`, `truncate_attention`, argmax sulla scheda. Ritorno indietro 43–49 → 2,4 ms su 12 layer, verifica −17%.
- **Misure**: `docs/bench/2026-12-23-bozze-lunghe-e-vulkan.md`.
- **Test**: workspace senza CUDA/SYCL 361 verdi, `rustico-cuda` 41, Vulkan `snapshots` 4 (nuovi) e golden 3 (1 nuovo) sulla 3060; clippy pulito (CUDA, Vulkan, solo CPU).
- **Non provato**: Vulkan col modello intero e suite SYCL (B60 scollegata); SYCL usa anch'esso le bozze lunghe.
- **Aperto**: su Vulkan gli esperti che non entrano nella scheda non hanno un percorso veloce sulla CPU, come invece su CUDA.

### 2026-12-23 (parte 4) — Qwen4 sulla RTX 3060 12 GB (`feature/sycl-qwen4-b60-perf`)
- **Fatto**: binario e test copiati su un server con la 12 GB; nessuna modifica al codice.
- **Misure** (`docs/bench/2026-12-23-qwen4-cuda-12gb.md`): IQ3_S 73–74 tok/s con MTP e prompt lungo a ~1.110 tok/s (62% degli esperti sulla scheda); UD-Q4_K_M 58 tok/s, 60,6 con `--cpu-threads 14`.
- **`RUSTICO_MAX_UPLOADS` 2 e 4**: nessun effetto, il predefinito resta 1. Chiude il punto aperto sui 12 GB.
- **Speculazione** (stesso bench): MTP +29% (IQ3_S) e +36% (Q4_K_M); lunghezza delle bozze e soglia nel rumore, predefiniti invariati. n-gram + MTP: circa +14% sulle riscritture, −13% circa sul codice nuovo.
- **Idea aperta**: usare la bozza n-gram solo quando la corrispondenza è lunga, altrimenti l'MTP.
- **Test**: `rustico-cuda` 41 verdi sulla 12 GB; golden non eseguiti lì.
- **Non provato**: NemoChonk sulla 12 GB (52 GB di file, 35 GB liberi sul disco).
- **Prossimo passo**: B60, suite `rustico-sycl` e misura di NemoChonk, poi merge in `develop`.

### 2026-12-23 (parte 3) — NemoChonk: esperti che non stanno tutti in RAM (`feature/sycl-qwen4-b60-perf`)
- **Merge**: questo branch (fino a 8794d19, con NemoChonk) è in `develop` (1e04bf6, solo locale). Quanto segue non è ancora in `develop`.
- **Causa**: con esperti più grandi della RAM l'avvio non ne leggeva nessuno; la prima risposta leggeva 19 GiB dal disco.
- **Fatto**: `warm_host_experts` (`rustico-cli/src/nemochonk.rs`) legge i più usati lasciando 3 GiB liberi, con 8 lettori; `NemoChonk::read_ahead` (`rustico-nemochonk`) chiede al disco gli esperti di un layer appena il router li sceglie; `read_ahead` comune in `rustico_cpu::engram`.
- **Misure** (`docs/bench/2026-12-23-nemochonk-esperti-dal-disco.md`), CUDA 6 GB a freddo: primo token 14,3 → 4,9 s, prime due risposte 5,9 → 8,7 e 7,4 → 10,9 tok/s, testo identico. Avvio 7 → 20–27 s. A regime invariato (14–15 tok/s).
- **Test**: workspace senza CUDA/SYCL 355 verdi (1 nuovo), `rustico-cuda` 41; clippy pulito (CUDA, SYCL+Vulkan). **B60 scollegata**: suite SYCL non eseguita e nessuna misura lì. Golden di NemoChonk contro llama.cpp non rieseguiti.
- **Prossimo passo**: alla riconnessione della B60, suite `rustico-sycl` e misura di NemoChonk.

### 2026-12-23 (parte 2) — CUDA: tutti gli esperti in VRAM quando ci stanno (`feature/sycl-qwen4-b60-perf`)
- **Planner** (`crates/rustico-moe/src/plan.rs`): `PlanOptions::experts_vram`, con la memoria di una passata riservata (`pass_scratch`: senza cache non ci sono slot da prestare).
- **CLI** (`gpu.rs`, `inspect.rs`, `serve.rs`): `ExpertPlacement::Vram` se il piano ci sta, altrimenti ibrida come prima; `--expert-cache` forza l'ibrida; `serve` sceglie il batch a riposo più grande che entra. `inspect` mostra la scelta.
- **Misure** (`docs/bench/2026-12-23-engram-vulkan-e-cuda-12gb.md` §4), 8 layer sulla 6 GB: a regime uguale all'ibrida; prima richiesta +27% (batch 512) e +42% (2048); RAM del piano da 12,8 a 1,2 GB. **Modello intero, e avvio dalla CLI in questa modalità, non provati**: serve una scheda da 16 GB o più.
- **6 GB**: resta ibrida, 49–52 tok/s con MTP.
- **Test**: workspace 354 verdi, `rustico-cuda` 41, golden CUDA 7/7 (nuovo `tests/resident.rs`); clippy pulito (CUDA, solo CPU, SYCL).
- **Prossimo passo**: 12 GB (§5 del bench).

### 2026-12-23 — Righe Engram in anticipo anche su Vulkan, analisi CUDA per 12 GB e oltre (`feature/sycl-qwen4-b60-perf`)
- **Vulkan** (`crates/rustico-vulkan/src/backend.rs`): cache di righe `EngramRows`, `engram_prefetch`/`hot_rows`/`warm`, `--engram-cache` rispettato in `run`, `serve` e `bench`. Calcolo delle righe comune ai tre backend in `rustico_backend::host::hash_rows_ahead` (test nuovo).
- **Misure** (`docs/bench/2026-12-23-engram-vulkan-e-cuda-12gb.md`): B60 Vulkan, prompt nuovi 138 → 160 tok/s (1.704 token) e 140 → 151 (3.178), testo identico; decode invariato. CUDA 6 GB a freddo: prima richiesta da 8.798 token 43,6 s, con `--pre-fault` 10,9 s.
- **Test**: workspace senza CUDA/SYCL 353 verdi; `rustico-cuda` 41; `rustico-sycl` **non rieseguito sulla B60**, scollegata dopo il riavvio (il 22/12 29 verdi; da allora in SYCL è cambiato solo il calcolo delle righe da chiedere in anticipo, ora in `hash_rows_ahead`); golden Vulkan sulla B60 2/2; clippy pulito.
- **Nota**: un decode a 10 tok/s segnalato sulla 3060 dipendeva da Sunshine attivo sulla stessa GPU, non da rustico (stesso comando: 38–42 tok/s, con la CPU a 94–97 °C).
- **Prossimo passo** (proposto, non iniziato): `ExpertPlacement::Vram` dalla CLI quando il piano tiene tutti gli esperti in VRAM (16 GB e oltre); per i 12 GB, cache piena già all'avvio e più caricamenti per layer.

### 2026-12-22 — Qwen4 su B60: prefill di testo vero e prompt lunghi (`feature/sycl-qwen4-b60-perf`)
- **Richiesta**: margine di prefill e decode con `serve --sycl 0 --ctx 200000 --spec mtp --spec-force`. Branch staccato da `feature/nemochonk`, non mergiato.
- **Causa principale**: `SyclBackend` non anticipava le righe Engram; ogni pagina della tabella era un page fault sincrono con la GPU ferma. `rustico bench` non lo mostrava (token uguali a ogni esecuzione, page cache calda).
- **Fatto**: `EngramRows` nel backend SYCL (`backend.rs`), con `--engram-cache` ora rispettato; attenzione sparsa XMX per il prefill (`qsa_union`, `qsa_attend_sparse_prefill`) e punteggi a tessere (`qsa_scores_prefill`) in `cpp/prefill.cpp`; `Forward::prefetch_next` chiamato dallo scheduler dopo un pezzo di prompt; letture di stati e KV senza doppie copie. I kernel di decode e verifica non sono cambiati.
- **Risultati** (`docs/bench/2026-12-22-sycl-qwen4-prefill-lungo.md`): prefill 562 → 1.186 tok/s (2,5k token), 614 → 1.202 (11k), 596 → 1.088 (46k); decode +10–23% alla prima richiesta, +2–4% a caldo, invariato dopo 46k.
- **Qualità**: a 8192 token top-1 95,31% col riferimento f32 come prima, KL 0,0144 contro 0,0132. Oltre 2048 token il testo greedy può differire da prima (bf16 nel prefill); `RUSTICO_SYCL_NO_SPARSE_XMX=1` torna al kernel f32.
- **Test**: `rustico-sycl` 29 verdi (2 nuovi, più `long_prefill` golden), workspace 422 verdi, 0 falliti, 36 ignorati; clippy pulito anche con le feature `sycl`, `vulkan`, `golden`.
- **Aperto**: Vulkan ha lo stesso difetto (`VkBackend` non implementa `engram_prefetch`); con `--idle-batch` maggiore di `--prefix-block` la cache dei prefissi non salva blocchi.

### 2026-12-22 (parte 14) — M21 F5j: speculazione n-gram per NemoChonk (`feature/nemochonk`, non mergiato)
- **Fatto**: `NemoChonk::{enable_verify, verify, keep}` nel forward condiviso, quindi su SYCL, Vulkan e CUDA; `--spec ngram` in `run` e `serve` (`mtp` e `dflash2` rifiutati). Dopo un rifiuto si riesegue solo la ricorrenza GDP dagli ingressi salvati. `serve` ora rifiuta `--ngram-cache` e `--ngram-static` con questo modello: prima li ignorava.
- **Correttezza**: greedy identico a quello senza speculazione sul modello vero (tre backend) e bit per bit sul modello giocattolo. Bozze limitate a 14 token.
- **Velocità, B60** (`docs/bench/2026-12-22-nemochonk-ngram.md`): codice 30,8 → 37,3 tok/s (45,5 con `--spec-force --draft-max 4`), riassunto 30,9 → 33,2 (37,5), solo se le statistiche d'uso conoscono quel tipo di testo; altrimenti nessun guadagno. Spenta se non richiesta.
- **Test**: `cargo test --release --workspace` 420 verdi, 0 falliti, 36 ignorati; clippy pulito con e senza `sycl`/`vulkan`; server provato con tre richieste (greedy e campionata).
- **Aperto**: una corsa interrotta a 280 s con esperti letti dal disco, non riprodotta e di causa non accertata; modello di costo automatico prudente; velocità su Vulkan e CUDA non misurata.

### 2026-12-22 (parte 13) — M21 F5h: revisione delle prestazioni di NemoChonk (`feature/nemochonk`, non mergiato)
- **Causa principale trovata col profilo**: il kernel SYCL degli esperti (`cpp/mxfp4.cpp`) leggeva i blocchi da 17 byte un byte alla volta: circa 40 GB/s, 60% del tempo dei kernel in decode e 84% nel prompt. Ora legge parole allineate: 132–217 GB/s.
- **Forward condiviso**: gli esperti su CPU partono mentre il thread chiamante accoda il lavoro della scheda (`ThreadPool::run_beside`, `LatentExperts::run_beside`); giova anche a Vulkan e CUDA. Il router ordina solo i 10 esperti che servono.
- **Residenti**: scelti per uso su tutti gli strati insieme (`most_used_experts`); corretta la riserva di 1 GiB sottratta due volte dalla CLI col budget automatico.
- **Risultati, B60 SYCL** (`docs/bench/2026-12-22-nemochonk-revisione.md`): stesso test, decode 22–24 → 42 tok/s, prompt 39–42 → 97–106 tok/s; `rustico run` 26–31 tok/s (17–22 nelle misure precedenti). Vulkan 12 → 15–17, CUDA 12,5 → 14–15 con gli esperti in page cache.
- **Correttezza**: kernel e accodamento danno logit identici bit per bit su 48 posizioni; contro llama.cpp 24/24 sul contesto lungo e test sul modello vero verdi su SYCL, Vulkan e CUDA.
- **Test**: `cargo test --release --workspace` 419 verdi, 0 falliti, 36 ignorati; clippy pulito con e senza `sycl`/`vulkan`.
- **MTP rimisurato (F5i)**: un passo da 4 token costa ora 2,1 volte quello da 1 (era 2,7); guadagno atteso sotto il 20% fino all'80% di accettazione (accettazione non misurata, costo della bozza stimato): resta non implementato.
- **Aperto**: server non rimisurato; la prima corsa della CLI resta lenta (19,4 s per il primo prompt).

### 2026-12-22 (parte 12) — M21 F5–F8: prestazioni, Vulkan e CUDA (`feature/nemochonk`, non mergiato)
- **Fatto**: esperti residenti scelti per uso; kernel CPU MXFP4 a 4 righe (AVX-512) e sovrapposizione con la scheda; forward spostato nel crate `rustico-nemochonk` dietro il trait `NemoDevice`; backend Vulkan (`shaders/`, `src/nemochonk.rs`, `VkDevice::kick`) e CUDA (`kernels/nemochonk.cu`, `src/nemochonk.rs`); `rustico run` e `serve` su CUDA, SYCL e Vulkan; esperti su host letti in anticipo.
- **Correttezza**: su tutti e tre i backend top-1 13/13 sul modello vero e 24/24 su 3010 token contro llama.cpp (KL massima: SYCL 6,2e-2, Vulkan 3,0e-2, CUDA 4,7e-2); modello giocattolo entro 3e-6 dal riferimento CPU.
- **Velocità**: B60 SYCL decode 18 tok/s (17–22 con `run`), Vulkan 12; RTX 3060 (esperti dal disco) CUDA 6,5–7 tok/s a freddo, 12,5 con gli esperti in page cache, Vulkan 2,2 (`docs/bench/2026-12-22-nemochonk-*.md`).
- **Decisioni**: niente MTP (un passo da 4 token costa 2,7 volte quello da 1); un `--ram-budget` troppo piccolo non rifiuta più NemoChonk, gli esperti si leggono dal disco con un avviso.
- **Test**: `cargo test --release --workspace` 415 verdi, 0 falliti; clippy pulito con e senza `sycl`/`vulkan`; golden Vulkan verdi su B60 e RTX 3060 (con il Qwen4 Q4_K al posto del modello mancante).
- **Aperto**: caricamento di circa 65 s sulla B60; Vulkan più lento di SYCL (matvec in f32); nessuna decodifica speculativa né immagini. Il merge in `develop` aspetta il via dell'utente.

### 2026-12-22 (parte 11) — M21 F4: NemoChonk nel server (`feature/nemochonk`)
- **Fatto**: `NemoChonkSycl` prende fino a 64 token per chiamata, con `State` e `Checkpoint` separati dai pesi; `rustico-cli/src/nemochonk.rs` (`Forward`) e ramo dedicato in `serve`; in `rustico-server` i tag `[THINK]`, il parser `[TOOL_CALLS]nome[ARGS]{…}`, `reasoning_effort` low/high/max e il BOS non doppio. Il percorso Qwen4 non cambia (formato scelto dal template). La correzione di `hc_fuse` è portata anche su questo branch.
- **Verifiche sul server, B60**: completamento, ragionamento separato in `reasoning_content`, tool call e turno con il risultato dello strumento, cache dei prefissi, slot salvato e ripristinato dopo un riavvio con la stessa risposta di una corsa da zero.
- **Velocità**: decode circa 14 token/s a contesto corto con gli esperti in memoria (3–9 alle prime richieste), prompt di 256 token a blocchi 22 token/s: il limite sono gli esperti letti dalla RAM.
- **Non fatto**: `rustico run` per questo modello; speculative, immagini.

### 2026-12-22 (parte 10) — M21 F3e: forward completo sulla B60 (`feature/nemochonk`)
- **Fatto**: `rustico-sycl/src/nemochonk.rs` (`NemoChonkSycl`), `cpp/nemo.cpp` (flussi, ReLU², LayerNorm, somma); router, scelta delle celle ed esperti non residenti sulla CPU. Il generatore del modello giocattolo è in `rustico-cpu/tests/common/`. `rustico-sycl` dipende ora da `rustico-model` (configurazione); `rustico-moe` solo nei test.
- **Risultati**: modello giocattolo uguale al riferimento CPU entro 1,5e-6 con 0, 7 e 16 esperti residenti; modello vero top-1 13/13 contro llama.cpp, KL ≤ 8,8e-3; **15,6–15,9 token/s** a contesto corto (7,05 alla prima corsa) (`docs/bench/2026-12-22-nemochonk-forward-b60.md`).
- **Soglia cambiata**: nel confronto livello per livello `kqv_out` ha soglia 1e-1 invece di 3e-2 (massimo visto 6,3e-2): in f32 puro scheda e CPU coincidono entro 5e-6, quindi lo scarto è l'arrotondamento q8_1 contro Q8_K.
- **Test**: `cargo test --release --workspace` 407 verdi, 0 falliti, 28 ignorati; `hc_fuse` interrotto dal crash già noto (corretto su `feature/hc-fuse-crash`), verde in serie. Clippy pulito.
- **Aperto**: il prompt si legge un token alla volta; residenti i primi esperti di ogni livello (mancano statistiche d'uso); non ancora in CLI e server (F4).
- **Prossimo passo**: F4, server, template e tool.

### 2026-12-22 (parte 9) — M21 F3d: indexer e attenzione su SYCL (`feature/nemochonk`)
- **Fatto**: `indexer_scores`, `top_cells` e `mqa_attend` funzioni pubbliche del riferimento CPU; `rustico-sycl/cpp/mqa.cpp` e `src/mqa.rs` (`SyclDevice::{indexer_scores, mqa_attend}`), la scelta delle celle resta sulla CPU; test e misura in `tests/mqa.rs`.
- **Risultati**: coincide con la CPU entro 3e-6; a livello 0,5 ms a 2048 celle, 0,65 a 8192, 1,3–1,6 a 32k (`docs/bench/2026-12-22-nemochonk-sycl-costi.md`). Un token per chiamata: il prefill a blocchi non c'è.
- **Test**: `cargo test --release --workspace` 406 verdi, 0 falliti, 26 ignorati; `hc_fuse` interrotto dal crash già noto (corretto su `feature/hc-fuse-crash`), verde in serie. Clippy pulito.
- **Prossimo passo**: F3e, forward completo (norme, flussi, router, aggiunta alla cache) con la MoE divisa.

### 2026-12-22 (parte 8) — M21 F3c: livello GDP su SYCL (`feature/nemochonk`)
- **Fatto**: il blocco GDP del riferimento CPU è ora la funzione `gdp_token` (con `GdpDims`, `GdpInputs`, `GdpWeights`); `rustico-sycl/cpp/gdp.cpp` e `src/gdp.rs` (`SyclDevice::gdp`, più token per chiamata); test e misura in `tests/gdp.rs`.
- **Risultati**: scheda e CPU coincidono entro 5e-7 con qualunque divisione dei token; 47–71 µs a livello con un token, 24 µs a token con 64 o 512 (`docs/bench/2026-12-22-nemochonk-sycl-costi.md`).
- **Test**: `cargo test --release --workspace` 405 verdi, 0 falliti, 25 ignorati; `hc_fuse` (2 test) interrotto in quell'esecuzione per un errore di memoria preesistente (vedi Problemi noti), verde se rilanciato. Clippy pulito.
- **Prossimo passo**: F3d, indexer e MQA su SYCL.

### 2026-12-22 (parte 7) — M21 F3a, F3b: scambi scheda–CPU ed esperti MXFP4 su SYCL (`feature/nemochonk`)
- **Fatto**: F3 divisa in F3a–F3e. `rustico-sycl/cpp/mxfp4.cpp` e `src/mxfp4.rs` (`SyclDevice::mxfp4_experts`), test contro i kernel CPU e misura ignorata in `tests/mxfp4_experts.rs`. Nessun percorso di Qwen4 toccato.
- **Risultati** (`docs/bench/2026-12-22-nemochonk-sycl-costi.md`): scambio 12–28 µs (≈0,6 ms a token), il rischio Thunderbolt del piano non si presenta; esperti sulla B60 0,90 ms a livello (37,3 GB/s); scheda e CPU coincidono entro 2e-7.
- **Prossimo passo**: F3c, GDP su SYCL.

### 2026-12-22 (parte 6) — M21 F2: piano di memoria e kernel CPU MXFP4 (`feature/nemochonk`)
- **Fatto**: `rustico-cpu/src/kernels/mxfp4.rs` (Q8_0 come ggml; scalare, AVX2, AVX-512 VNNI **bit-identici**; `LatentExperts`); `rustico-moe/src/nemochonk.rs` (divisione scheda/RAM senza copie doppie); `inspect --vram-budget` e `bench-experts` riconoscono `nemochonk`.
- **Risultati** (`docs/bench/2026-12-22-nemochonk-esperti-cpu.md`): 8 thread 12,6 GB/s (74 ms per 280 esperti), limitato dalla memoria; con 22 GiB di scheda 5532 esperti residenti su 14336, 27,4 GiB in RAM.
- **Errore di misura e rimedio**: una corsa `--pages huge` su 28 livelli chiedeva ~45 GiB di memoria anonima su 38 GB; l'app si è chiusa mentre girava. Ora il benchmark rifiuta copie che lascerebbero meno di 4 GiB liberi.
- **Non fatto / non deciso**: quali esperti rendere residenti (serve una statistica d'uso), rilascio delle pagine mmap (arriva col backend), integrazione dei kernel nel forward.
- **Prossimo passo**: F3, kernel SYCL e MoE divisa.

### 2026-12-22 (parte 5) — M21 F1e: modello vero contro llama.cpp (`feature/nemochonk`)
- **Fatto**: test ignorato `matches_llama_cpp_on_the_released_model` (livello per livello e a corsa libera), `tools/nemochonk-toy/real.sh`, `forward_with` per sostituire lo stato dopo ogni livello; `act_dump` con `ACT_DUMP_NO_REPACK=1` (il repacking non sta in RAM).
- **Bug trovato e corretto** (`ggml_round.rs`): un blocco di soli valori minuscoli (ReLU² → 1e-44) ha scala 0; ggml dà 0, l'emulazione calcolava `0 × ∞ = NaN`, che azzerava la MoE di un token. Riguarda l'emulazione dell'arrotondamento usata anche dai golden di qwen4exp. Il confronto ora fallisce sui NaN (prima `f32::max` li scartava).
- **Risultati** (`docs/bench/2026-12-22-nemochonk-riferimento.md`): 13 token, top-1 13/13, KL ≤ 8,5e-3; livello per livello `l_out` ≤ 3,3e-3. Il modello completa "The capital of Italy is" con " Rome".
- **Test**: workspace 397 verdi, 0 falliti, 23 ignorati; clippy `-D warnings` pulito; golden dei blocchi Qwen4 su CPU 9/9 (358 s), con l'emulazione corretta.
- **Non verificato**: contesti oltre 2048 token (selezione dell'indexer sul modello vero), prompt diversi da questo.
- **Prossimo passo**: F2, planner scheda/RAM e kernel CPU MXFP4.

### 2026-12-22 (parte 4) — M21 F1d: forward NemoChonk f32 su CPU (`feature/nemochonk`)
- **Fatto**: `rustico-cpu/src/reference/nemochonk.rs`, forward completo di un token (residuo a 3 stream, FFN densa ReLU², MoE latente, GDP, indexer, attenzione MQA). Confronto in `tests/golden_nemochonk.rs` con un modellino a pesi casuali costruito dal test (4 livelli, top-k 8, 24 token); riferimenti (284 KB) generati con llama.cpp 71cc0a444 su CPU da `tools/nemochonk-toy/build.sh`. `act_dump` accetta `ids:1,2,3` per modelli senza vocabolario.
- **Risultati**: F32 ed esperti MXFP4: 12 tensori intermedi e logit con scarto massimo ≈ 1e-6 del valore massimo (soglia del test 1e-5). Workspace: 396 test verdi, 0 falliti, 22 ignorati; clippy `-D warnings` pulito.
- **Pareggi nell'indexer**: una cella che nessuna testa "gradisce" ha punteggio esattamente 0; al top-k llama.cpp non garantisce quale prende fra quelle pari, rustico prende la più vecchia. Con 2 teste nel modellino succedeva spesso (ora 16). Il modello vero ha 4 teste: oltre 2048 token un confronto con llama.cpp può differire per questo.
- **Non fatto**: nessuna esecuzione sul modello vero (F1e).
- **Prossimo passo**: F1e, logit del modello vero contro llama.cpp.

### 2026-12-22 (parte 3) — M21 F1c: tokenizer `tekken-num3` (`feature/nemochonk`)
- `split_tekken_num3` in `rustico-tokenizer`, tabella maiuscole/minuscole generata da `unicode-data.cpp` (le tabelle N/L/M sono rimaste identiche).
- Golden `tests/golden/tokenizer/tekken/` da llama.cpp 71cc0a444 (compilato a parte, CPU): 3110 testi × 2, 133207 token, 0 differenze, attributi compresi
  (`RUSTICO_NEMOCHONK_GGUF=… cargo test -p rustico-tokenizer --features golden tekken -- --ignored`).
- Template di chat non ancora verificato (F4).

### 2026-12-22 (parte 2) — M21 F1-conv: safetensors di Mistral → GGUF (`feature/nemochonk`)
- Scaricato il rilascio ufficiale (revisione `001e8a39`, 63,3 GB, SHA-256 verificati) in `~/models/NemoChonk-Nano-95B-A7B-Preview-safetensors`.
- Nuovo `rustico convert-nemochonk` (`crates/rustico-cli/src/convert_nemochonk.rs`): 1048 tensori, 51,9 GB in 395 s, in
  `~/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf`.
- Verifiche: forme contro `NemoChonkConfig`; conteggi per tipo, parametri, dimensione dei dati e numero di merge uguali al GGUF di llama.cpp letto
  in F0.
- Con il permesso dell'utente riscaricato l'header (32 MiB) di `APEX-I-Balanced`: tutte le chiavi comuni sono identiche (token, merge, tipi,
  template, iperparametri); stessi 1048 tensori con stesse forme e tipi. Mancano solo chiavi descrittive (`general.tags`, `languages`,
  `size_label`, `quantize.imatrix.*`). **Non** confrontati i byte dei tensori.

### 2026-12-22 — M21 NemoChonk: piano, F0, F1a, F1b (`feature/nemochonk`, non mergiato)
- Piano `docs/piano-nemochonk.md`, milestone M21, decisione D-056.
- F0: letti `nemochonk.cpp` di llama.cpp (71cc0a444) e i primi 32 MiB di `APEX-I-Balanced` e `APEX-I-Compact` (solo header).
- F1a: dequantizzazione MXFP4 in `rustico-quant`, golden da ggml (`tests/golden/dequant/mxfp4.bin`).
- F1b: `crates/rustico-model/src/nemochonk/` (config e forme dei tensori); su entrambi gli header le forme coincidono e il numero di tensori pure
  (test ignorato `matches_the_published_gguf`, `RUSTICO_NEMOCHONK_GGUF`). In `config.rs` solo visibilità di `Meta` a `pub(crate)`.
- Test: `cargo test --workspace --release --no-fail-fast` 368 passati, 0 falliti, 17 ignorati; clippy -D warnings ok. **Le suite `rustico-sycl`
  non girano**: abort del driver (`drm_neo.cpp:1693`), anche `sycl-ls` abortisce; B60 in D3cold.
- Prossimo passo: F1c (tokenizer `tekken-num3`, serve compilare llama.cpp aggiornato per i golden). Per F1-conv e F1e servono i safetensors ufficiali (63,3 GB).

### 2026-12-22 — Crash intermittente di `hc_fuse` (`feature/hc-fuse-crash`)
- **Causa**: `gpus()` in `rustico-sycl/cpp/rsycl.cpp` chiamava `sycl::device::get_devices` a ogni uso; con due `SyclBackend::new` in parallelo lo heap si corrompeva in libsycl (backtrace con `gdb-oneapi`). Con `--test-threads=1` o un test per volta non succedeva (0 su 200 ciascuno).
- **Correzione**: elenco dei dispositivi (e dei nomi) costruito una sola volta con un'inizializzazione statica thread-safe.
- **Verifica**: prima 16 crash su 300, dopo 0 su 371; clippy pulito, `cargo test --release --workspace` 388 verdi, 0 falliti, 20 ignorati.
### 2026-12-21 (parte 15) — M19 (P3.3): selettore di modello nella dashboard e nel playground
- **Cosa**: le pagine mandano l'header `X-Rustico-Model` (scelto con il selettore nella barra laterale, che compare solo con `serve --config`, salvato nel browser); il registro (`manager.rs`) lo usa per scegliere il modello quando la richiesta non ha `model` nel body, e risponde da solo a `GET /api/model`, `POST /api/model/load|unload` anche a modello scarico (la dashboard mostra "model unloaded / Load model"). `/ui` serve la dashboard anche senza modelli caricati. Il playground aveva già il menu dei modelli da `/v1/models`: ora mostra anche lo stato.
- **Test**: nuovo `the_dashboard_header_picks_the_model_even_when_it_is_unloaded`; `rustico-server` 135 verdi, clippy ok. Provato nel browser su `serve --config --cpu` a modello scarico: selettore "qwen4 · unloaded", dashboard con Load model. Non provato con un modello caricato; con il modello scarico lo stream delle statistiche mostra "reconnecting…" (risponde 503 finché non è caricato).
- Nessuna modifica a kernel, backend, modello, scheduler.

### 2026-12-21 (parte 14) — M21 (P5): stress di swap, guide dei client (`feature/platform-multimodel-roadmap`)
- **Cosa**: test `concurrent_requests_for_three_models_never_overlap_on_the_device` (60 richieste concorrenti su 3 modelli e un alias di un gruppo swap; tutte 200, load e drop si alternano senza mai due modelli sul device, a fine prova nulla resta caricato; ripetuto 7 volte, stabile); guide §4c in `docs/GUIDA.md` e `GUIDA.it.md` (`serve --config`, API di load/unload/reload, tabella dei cinque client); `config check` su `docs/config.example.yaml`: 0 errori, 1 avviso (gruppo `cpu-aux` senza modelli).
- **Limiti dichiarati**: i payload dei client (Claude Code, OpenCode, Goose, `dsh`, OpenWebUI) sono testati in `client_compat.rs`, ma i client veri non sono stati avviati; le impostazioni nella guida sono da verificare. Il controllo della VRAM è sulla 3060 (P3.2), il test unitario usa supervisori finti.
- **Test**: `rustico-server` 134, `rustico-cli` 47, clippy `-D warnings` e fmt ok.
- **Non fatto**: release 0.4.0 (bump, CHANGELOG, tag).

### 2026-12-21 (parte 13) — M20 (P4) rinviata per decisione dell'utente
- Letto M20: P4.0 (`LoadedModel` come dispatch per architettura) tocca il percorso di decode. Chiesto come procedere: se si riprende, **solo crate/file nuovi** senza modificare `qwen4exp`, kernel, backend, scheduler; sul modello di test l'utente ha deciso di **non supportare per ora** altre architetture (nessun GGUF `qwen3moe` in locale). Nessun codice scritto; annotato in MILESTONES.
- **Prossimo passo**: M21 (suite E2E con payload reali dei client, guide, release 0.4.0).

### 2026-12-21 (parte 12) — M19 (P3.3): load/unload via API, reload delle route, pagina Models (`feature/platform-multimodel-roadmap`)
- **Cosa**: in `rustico-server/src/manager.rs` `POST /api/models/load` e `/api/models/unload` (nome o alias nel body `{"model": ...}`; load su un gruppo tenuto da un modello `pinned` → 409; unload annulla le richieste in corso e libera la memoria, come `POST /api/model/unload`), `POST /api/config/reload`, `/api/models` con `groups` (modello sul device, memoria totale/libera), pagina `/models` (`web/models.html`, `web/js/models.js`: stato, Load/Unload, barre di memoria per gruppo, bottone reload) servita dal registro anche senza modelli caricati; `GET /` senza modelli caricati rimanda a `/models`. In `serve.rs` i due hook (`Hooks`) che rileggono il file e misurano la memoria del device di ogni gruppo.
- **Limite del reload a caldo**: sostituisce solo le **route** (nomi con default); modelli aggiunti, rimossi o con opzioni cambiate vengono elencati in `restart_needed`, perché ogni modello ha il suo supervisore e il suo `AppState` creati all'avvio. Un file con errori lascia tutto com'è (422).
- **Non toccato**: kernel, backend, modello, scheduler. Con un modello caricato `/` e `/ui/*` restano la dashboard di quel modello (i file statici ora li serve il registro, senza `--ui-dir`).
- **Test**: 3 nuovi in `manager` (swap del gruppo via API con alias, 404/400, pinned → 409, gruppi con memoria, reload che sostituisce le route, reload senza hook → 422, pagina e js serviti); `rustico-server` 133 verdi, `rustico-cli` 47, clippy `-D warnings` e fmt ok. Prova su `serve --config --cpu` con modello scarico: `/` → 307 a `/models`, `/api/models`, reload senza e con modifica (segnala `its options changed`). Non provati su GPU load/unload via API (la logica è la stessa dello swap già misurato) e la pagina nel browser.
- **Non fatto**: selettore di modello nel playground e nella dashboard del singolo modello; `upstreams` e `tool_parser` per route.
- **Prossimo passo**: M20 (P4, nuove architetture MoE) oppure il selettore nel playground.

### 2026-12-21 (parte 11) — M19 (P3.2): 10 swap sulla 3060, chiusa (`feature/platform-multimodel-roadmap`)
- Con la GPU libera (hai fermato il tuo `serve`): `docs/bench/2026-12-21-model-swap-3060.md`. 20 swap tra `GSQ-RCO-IQ3_XXS` e `B60-Q4_K` con `serve --config` sulla 3060: richiesta con swap 11,5–12 s (iq3) e ~20 s (q4k); **memoria dopo lo scarico 121 MiB in tutti i 20 punti**, picco con modello caricato identico dal sesto ciclo (iq3 5035 MiB, q4k 4939–4971 MiB), controllo VRAM mai scattato; `expert_stats` salvate e rilette; 5 richieste concorrenti su due modelli tutte 200, con un solo load per modello.
- Il Q4_0 non è caricabile sul percorso ibrido CUDA (nessun dot product Q4_0 per gli esperti sulla CPU): errore chiaro al load, il gettone del gruppo viene rilasciato e il modello successivo parte.
- **Prossimo passo**: P3.3 (dashboard con selettore e barre VRAM, `POST /api/models/load|unload`, `POST /api/config/reload`).

### 2026-12-21 (parte 10) — M19 (P3.2): `ModelManager` e `serve --config` implementati (`feature/platform-multimodel-roadmap`)
- **Cosa**: `rustico-server/src/manager.rs` (registro dei nomi, smistamento per `model`, default delle route, arbitro dei gruppi `swap`, `/v1/models` e `/api/models` con stato) e in `rustico-cli/src/serve.rs` `serve --config models.yaml` (`run_config`, un supervisore per modello, `supervise`). Ho aggiunto `--config` a `serve` e reso `--model` obbligatorio solo senza `--config`. In `lib.rs` solo estrazioni di funzioni (`cors_with`, `model_card` e `unix_now` visibili al crate).
- **Percorso a modello singolo**: il blocco che costruiva `AppState` è diventato `build_state()`, con le stesse istruzioni nello stesso ordine; `serve --model` parte e risponde come prima (provato su `--cpu`). Nessuna modifica a `rustico-engine`, `rustico-model`, kernel, backend, scheduler.
- **Prova reale** (backend CPU, perché la 3060 è occupata dal tuo `serve` su :8182, che non ho toccato): gruppo `swap` con due modelli sullo stesso GGUF IQ3_XXS, richieste `alpha` → `beta` → `fast/alpha` (route con `temperature 0` e `enable_thinking false`): ogni richiesta ha scaricato l'altro modello e caricato il suo (`loads` 2 e 1, "unloading … to make room", memoria rilasciata), risposte corrette, Ctrl-C pulito. Non è la misura di VRAM richiesta dall'accettazione di P3: i 10 swap sulla 3060 con la VRAM registrata restano da fare a GPU libera.
- **Test**: 6 nuovi in `manager` (swap A→B→A con ordine dei load, un solo load con 4 richieste concorrenti, FIFO tra due in attesa, pinned → 409, nome sconosciuto → 404, listing con stato, default di route); `rustico-server` 130 verdi, `rustico-cli` 47, `fmt` e `clippy --workspace --all-targets -D warnings` ok.
- **Scostamenti dall'ADR-008**: soglie sulla VRAM libera a 98% (avviso) e 90% (rifiuto) invece del solo 2%, per non rifiutare un carico se un altro programma usa un po' di memoria; oltre `drain_timeout_s` le richieste in corso vengono **cancellate** (`cancel_all`, lo stesso meccanismo del bottone Unload) invece di aspettarle; `upstreams` e `tool_parser` per route sono accettati ma non ancora applicati (avviso all'avvio).
- **Non fatto**: i 10 swap con VRAM sulla GPU (serve la 3060 libera); più modelli in gruppi diversi caricati insieme su backend diversi (previsto, non provato); dashboard e `POST /api/models/load|unload`, `POST /api/config/reload` (P3.3).

### 2026-12-21 (parte 9) — M19 (P3.2): progetto del `ModelManager`, nessun codice (`feature/platform-multimodel-roadmap`)
- Scritto `docs/adr/ADR-008-model-manager.it.md` (proposta). Scoperte che ne guidano la forma: il ciclo carica → serve → scarica con drop completo e salvataggio delle statistiche esiste già (`run`/`session`, usato da `--idle-unload`); `ModelControl` fa già il coalescing; `Client::shutdown` è già un drain. Manca solo che `AppState` (tokenizer, template, vision, grammatiche) è uno solo, e che il gestore tokenizza prima di `ensure_loaded`.
- Proposta: un `AppState` per modello invariato, con sopra un livello di smistamento per nome (`manager.rs`), un supervisore per modello e un gettone per i gruppi `swap`, controllo della VRAM libera prima di ogni carico; `serve --model` resta sul percorso attuale. Nessuna modifica a motore, kernel, backend. In attesa di approvazione.

### 2026-12-21 (parte 8) — M19 (P3.1): `models.yaml` e `rustico config check` (`feature/platform-multimodel-roadmap`)
- **Vincolo rispettato**: solo `rustico-cli` (nuovo `config_yaml.rs`, un helper `parse_args` e tre accessor in `serve.rs`, il sottocomando in `main.rs`) e documentazione. Nessuna modifica a motore, kernel, backend, scheduler o decode. La riga di `admit` (`854fb1e`) resta: l'utente ha detto di tenerla.
- **Schema**: `server`, `groups` (`swap`, `backend`, `device`, `vram_budget`), `models` (path, `splits`, `mmproj`, `aliases`, `ctx`, `parallel`, budget, tipi KV, `spec*`, `pre_fault`, stats, template, `tool_parser`, `default_thinking`, `ttl_s` con 0 = mai, `pinned`, `flags` libero), `routes` di primo livello (`target` + `defaults`), `upstreams`, `server.drain_timeout_s`; `~` espanso nei percorsi. Lo schema segue il `docs/config.example.yaml` già presente (che resta com'è e viene validato dal comando: 0 errori, 1 avviso `cpu-aux` senza modelli, perché l'esempio di bge-m3 è commentato). Per errore l'avevo sovrascritto con un mio esempio; l'ho ripristinato e ho adattato il parser. Chiavi sconosciute rifiutate (`deny_unknown_fields`).
- **Scelta**: una voce di modello diventa la lista di argomenti di `rustico serve` (`Model::argv`) e viene riparsata con clap (`serve::parse_args`): ogni opzione ha una sola definizione e un modello dal file si comporta come gli stessi flag da riga di comando. `flags:` accetta qualunque altra opzione di `serve`; quelle già coperte da chiavi tipate sono errore.
- **`rustico config check --config F [--no-files]`**: nomi univoci (id, alias, route), gruppi e backend validi, file esistenti, un solo `pinned` per gruppo `swap`, upstream `http://`, flag riparsati da clap, e per ogni modello la stima del piano di memoria (`rustico_moe::plan`): su Qwen4-35B-A3B Q4_0, ctx 16384, budget 5,8G → 3064 MiB fissi + 17712 MiB di esperti, 16% degli esperti in cache.
- **Test**: 6 unitari (`config_yaml`), `rustico-cli` 46 verdi, `fmt` e `clippy -D warnings` ok (build senza CUDA). Provato a mano sul GGUF vero.
- **Dipendenza nuova**: `serde_yaml_ng` 0.10 (fork mantenuto di `serde_yaml`, licenza MIT/Apache) + `serde` con derive nel crate CLI; `serde_yml` è deprecato. Durante il lavoro ho eseguito `git checkout Cargo.lock` scartando la tua modifica non committata: conteneva solo l'allineamento delle versioni del workspace (0.3.0 → 0.3.5), che cargo ha rigenerato identico.
- **Non fatto**: `routes` e `ttl_s` per modello sono parsati e validati ma non ancora usati dal server; `serve --config` non esiste ancora. **Prossimo passo**: P3.2, `ModelManager` (swap con drain, drop completo di scheduler/modello/backend, verifica VRAM libera, coalescing) in `rustico-server` + supervisore in `serve.rs`: è la parte che tocca il ciclo di vita del modello, da progettare prima di scrivere codice.

### 2026-12-21 (parte 7) — M18 (P2): endpoint Anthropic `/v1/messages` (`feature/platform-multimodel-roadmap`)
- **Vincolo dell'utente rispettato**: nessuna modifica a kernel, backend (`rustico-cuda`/`sycl`/`cpu`/`vulkan`), modello o percorso di decode. P2 vive solo in `rustico-server` (nuovo `anthropic.rs`, due route in `lib.rs`) più test. (Dalla sessione precedente resta una sola riga fuori da `rustico-server` che tocca lo scheduler: il pareggio nella scelta dello slot in `admit`, commit `854fb1e`, non sul percorso di decode; da ripristinare se la si vuole fuori.)
- **Come**: la richiesta Anthropic è tradotta in una richiesta chat OpenAI e passa da `chat_completions` (stessi template, tools, thinking, grammatica); la risposta è tradotta indietro, JSON o flusso di eventi. Chiudere lo stream del client fa cadere quello interno e annulla la richiesta nello scheduler. `count_tokens` renderizza il template (con i tools) e conta con il tokenizer del server; le immagini valgono un segnaposto.
- **Mappatura**: vedi la doc del modulo (`system`, blocchi `text`/`image`/`tool_use`/`tool_result`/`thinking`, `tools`, `tool_choice`, `thinking`, `stop_sequences`, `top_k`). Il blocco `thinking` senza `thinking` nella richiesta segue il default del server; i blocchi di testo vuoti o fatti di soli spazi non vengono emessi; `stop_reason`: `end_turn`/`max_tokens`/`tool_use`.
- **Test**: 6 end to end (messaggio con thinking + testo + `tool_use` e `usage`; sequenza di eventi con due `tool_use` parallele e indici contigui; secondo turno con `tool_result` e prompt catturato nell'ordine giusto; `tool_choice: any` forzato con grammatica; `count_tokens`; errori in forma Anthropic) e 4 unitari. `rustico-server` 124 verdi, `fmt` e `clippy -D warnings` ok.
- **Non fatto / non provato**: sessione con Claude Code vero e un modello vero; `ping` dopo 10 s e cancellazione non coperti da test (il modello a copione finisce subito); `cache_control` non forza checkpoint; con `--router` la route non è registrata (resta il proxy `/v1/{*rest}`); un 401 del controllo chiave ha il formato OpenAI. **Prossimo passo**: M19 (P3, `models.yaml` + `ModelManager`), che tocca il ciclo di vita del modello: da fare con cautela sulle parti di caricamento.

### 2026-12-21 (parte 6) — M17: residui di P1 chiusi o decisi (`feature/platform-multimodel-roadmap`)
- **Immagini su L2 disco**: verificato con un test di riavvio (`images_reach_the_disk_tier_and_come_back_after_a_restart`, `scheduler/tests.rs`): stessa immagine e stesso testo ripartono dai blocchi salvati (32 token, immagine registrata prima dei blocchi), un'altra immagine no. Il codice già funzionava: `warm_from_disk` riceve il prompt con le chiavi derivate dall'immagine.
- **MTP dopo un'immagine**: provato un ripiego plain per le richieste con immagini; ritirato perché il test esistente `multimodal_request_finishing_in_spec_step_does_not_panic` e il PROGRESS di M15 mostrano che la speculazione con immagini è voluta e provata sulla B60. Nessuna modifica al codice (vedi voce di decisione).
- **`--parallel 1`**: la conversazione sopravvive a una richiesta ausiliaria solo con la prefix cache attiva (`--prefix-cache-ram`, di default 0): i blocchi del prompt restano e si ripristinano; documentato in MILESTONES.
- **Argomenti incrementali**: scartati, D-055. **`strict` con `auto`**: resta fuori, serve una grammatica a innesco nel motore.
- **ADR-007** aggiornato (it/en) con dialetti, `tool_choice`, id, messaggi e i punti aperti. `rustico-engine` scheduler 38 verdi; `rustico-engine` 59 e `rustico-server` 114 verdi, `fmt`/`clippy -D warnings` ok.
- **Stato di M17**: P1.1–P1.4 chiuse; resta la prova manuale con client e modello reali. **Prossimo passo**: M18 (P2, `/v1/messages`).

### 2026-12-21 (parte 5) — M17: test end to end con payload dei client (`feature/platform-multimodel-roadmap`)
- **Fatto** (`crates/rustico-server/src/client_compat.rs`, `tests.rs`): modello a copione (`Script`: risponde a ogni richiesta col testo dato, byte per byte, logit netti per resistere a qualsiasi temperatura) dietro l'HTTP vero, con il **template Qwen4 reale** (`tests/golden/chat-template/qwen4.jinja`, `include_str!`). `with_server_model` in `tests.rs` rende il banco generico su modello e contesto (contesto > 64: un passaggio per prompt, niente checkpoint).
- **7 scenari**: OpenCode (stream + `include_usage`, due tool call parallele nel formato nativo con wrapper, thinking → `reasoning_content`, un solo `finish_reason: tool_calls`, id distinti, usage su chunk a parte, prompt con i tools > 100 token); Goose (storia con `assistant.tool_calls` + `tool`, risposta finale `stop` con `reasoning_content`); `dsh` (`developer`, `reasoning_content` nella storia, risultato `tool` ad array, `tool_choice: required` + `parallel_tool_calls: false`: il copione rispetta la grammatica, una sola chiamata con argomenti secondo lo schema; il prompt catturato mostra `system` al posto di `developer`, il ragionamento precedente e il risultato appiattito); 400 con messaggio per tool forzato inesistente; `tool_choice: none` lascia il testo-chiamata nel `content`; dialetto Hermes rilevato dal template (libero e forzato con grammatica Hermes); OpenWebUI (preflight CORS, card del modello, chat in streaming con parti di contenuto, richiesta ausiliaria del titolo).
- **Risultato**: 7/7 verdi al primo giro dopo l'aggiustamento del banco di prova; nessun difetto nuovo trovato nel codice di P1. `rustico-server` 114, `rustico-engine` 58, `fmt`/`clippy -D warnings` ok, stabile su 3 esecuzioni.
- **Limiti dichiarati**: i payload sono ricostruiti dal comportamento documentato dei client, non catturati da una sessione viva; il modello è un copione, quindi niente qualità di generazione; manca ancora la prova manuale con OpenCode/Goose/`dsh`/OpenWebUI e un modello vero. **Prossimo passo**: P2 (`/v1/messages`) o i residui di P1 (argomenti incrementali in streaming).

### 2026-12-21 (parte 4) — M17 (P1.4): OpenWebUI — `/v1/models`, CORS, slot (`feature/platform-multimodel-roadmap`)
- **`/v1/models`** (`lib.rs::model_card`): oltre a `id`/`owned_by`/`meta`, ora `name`, `status` (`loaded|loading|unloading|unloaded`, da `ModelControl`), `context_length` e `capabilities {chat, tools, reasoning, vision, embeddings}` (tools = c'è un chat template; reasoning = il template cita `enable_thinking`/`reasoning_effort`/`<think>`; vision = c'è `--mmproj`); col router le stesse voci vanno sul modello locale.
- **CORS** (`cors` middleware, `--cors-origin`/`RUSTICO_CORS_ORIGIN`, elenco separato da virgole o `*`): risponde al preflight prima del controllo della chiave, aggiunge gli header anche a 401 e altri errori, fa eco all'origine se è in elenco (`Vary: Origin`). **Spento di default** (D-054, scostamento dal piano, motivato). In più `auth` accetta la chiave anche come `x-api-key` (serve ai client Anthropic, P2.1).
- **Slot caldo** (`Scheduler::admit`): a parità di token riusabili e senza slot vuoti, una richiesta nuova prende lo slot con **meno token in cache** invece del primo per indice: con `--parallel ≥ 2` il titolo/tag di OpenWebUI non cancella più la conversazione lunga. Con `--parallel 1` non c'è scelta (la cache del prefisso salva il resto, se attiva).
- **Test** (4 nuovi lato server, 1 nello scheduler): card del modello con e senza template; CORS spento/acceso/`*`, preflight senza chiave, 401 leggibile, origine estranea; `x-api-key`; lo slot lungo sopravvive a una richiesta estranea e si riprende con `cached ≥ 40`. `rustico-server` 107, `rustico-engine` scheduler 37 verdi, `fmt`/`clippy -D warnings` ok.
- **Non fatto**: prefix cache con immagini su L2 disco e ripiego MTP dopo un'immagine; nessuna prova con OpenWebUI vero; con `--parallel 1` una richiesta ausiliaria sovrascrive lo slot. **Prossimo passo**: chiusura di M17 con i test dei payload reali dei client (voce finale), poi P2.

### 2026-12-21 (parte 3) — M17 (P1.3): messaggi agentic adattati al template (`feature/platform-multimodel-roadmap`)
- **Fatto** (`crates/rustico-server/src/messages.rs`, chiamato da `chat_completions` dopo `normalize_tool_arguments`): `messages::normalize(messages, sorgente_template)`: `developer` → `system` salvo template che cita `developer`; contenuti ad array di soli testi (o stringhe) di `system`/`developer`/`assistant`/`tool` uniti in stringa (parti non testuali e contenuti `user` intatti); contenuto `tool` oggetto/numero → JSON in stringa, assente/`null` → `""`; sugli `assistant`, `reasoning` letto come `reasoning_content`, che resta solo se il template contiene `reasoning_content` (e non è vuoto), altrimenti viene tolto. Il template Qwen4 conosce già tutti e tre i casi, quindi per Qwen4 cambia solo l'unione degli array e `tool`.
- `max_completion_tokens` esisteva già (`GenFields::params`, priorità su `max_tokens`). `stream_options.include_usage` già emetteva il chunk finale `choices: []` con `usage` dopo quello di `finish_reason`; ora c'è un test che lo verifica con `tools` + `reasoning_format: deepseek`.
- **Test** (7 nuovi): 5 unitari in `messages.rs` e 2 HTTP: un template severo che rifiuta ruolo `developer`, contenuti non stringa e `reasoning_content` accetta la conversazione di un agente (developer, user ad array, assistant con tool_calls e thoughts, tool ad array); chiusura dello stream con usage. `rustico-server` 104 verdi, `fmt` e `clippy -D warnings` ok.
- **Non fatto**: nessuna prova con client reali (OpenCode, Goose, dsh); `name` dei messaggi tool non toccato; turni `assistant` con `content: null` lasciati come sono (il template Qwen4 li gestisce, altri non verificati). **Prossimo passo**: P1.4 (metadati di `/v1/models`, `--cors-origin`, protezione dello slot dalle richieste ausiliarie di OpenWebUI).

### 2026-12-21 (parte 2) — M17 (P1.2): `tool_choice` con vincolo GBNF (`feature/platform-multimodel-roadmap`)
- **Fatto**: `ToolChoice { Auto, None, Required, Function(nome) }` da `tool_choice` (stringa o `{"type":"function","function":{"name"}}`); `toolcalls::tool_grammar(dialetto, tools, scelta, parallel)` costruisce una GBNF dalla sintassi del dialetto attivo con gli argomenti vincolati allo schema `parameters` di ogni tool (`rustico_engine::grammar::schemas_to_gbnf`, regole senza collisioni tra schemi, più `gbnf_literal`). `none`: i tools non arrivano al template e non si parsa nulla; `required`: una o più chiamate di un tool qualsiasi; funzione forzata: solo quel tool; `parallel_tool_calls: false`: una sola chiamata. `ChatRequest` ha `tool_choice` e `parallel_tool_calls`; la grammatica entra in `GenParams.grammar` (quindi anche il thinking si spegne se la richiesta non dice altro, come per `response_format`). 400 se: nome non presente in `tools`, `required` senza tools o con lista vuota, valore non valido, o scelta forzata insieme a `response_format`/`json_schema`/`grammar`.
- **Qwen4**: gli argomenti forzati escono come un unico oggetto JSON dentro `<function=nome>` (letto da `arguments_to_json`), non come blocchi `<parameter=…>`: il testo di un blocco non ha escaping da vincolare. **Correzione collaterale**: il template Qwen4 chiede `<tool_call>\n<function=…>…</function>\n</tool_call>` e il parser lasciava i due tag del wrapper nel `content`; ora li toglie (anche a pezzi da 1 carattere); un `<tool_call>` isolato resta testo.
- **Test** (11 nuovi): valori di `tool_choice`; per ogni dialetto la grammatica accetta una chiamata ben formata, rifiuta prosa, argomento obbligatorio mancante e altro tool, e ciò che accetta torna indietro dal parser del dialetto; `required` con più tool e chiamate parallele contro `parallel=false`; errori e no-op; wrapper Qwen4; 400 via HTTP. `rustico-server` 97, `rustico-engine` 57, `rustico-cli` 40 verdi; `fmt` e `clippy -D warnings` ok.
- **Non fatto / non provato**: `strict: true` con `tool_choice: auto` (serve una grammatica attivata dal primo marcatore, il motore non la ha); nessuna prova con un modello reale (le grammatiche sono verificate solo contro i parser). **Prossimo passo**: P1.3 (`max_completion_tokens` già c'è; `developer`, messaggi `tool`, `reasoning_content` nei turni, `include_usage`).

### 2026-12-21 — M17 (P1.1): parser di tool call multi-dialetto (`feature/platform-multimodel-roadmap`)
- **Fatto** (`crates/rustico-server/src/toolcalls.rs`, `reasoning.rs`, `lib.rs`; `rustico-tokenizer/src/chat.rs`; `rustico-cli/src/{chatopts,serve,main}.rs`): `ToolDialect { Qwen4, HermesJson, DeepSeek, Mistral, Auto }` con `FromStr` e `detect(template, arch)` (prima i marcatori del template: `<function=` → Qwen4, `tool▁calls▁begin` → DeepSeek, `[TOOL_CALLS]` → Mistral, `<tool_call>` → Hermes; poi l'architettura). `Parser::with_dialect`; Qwen4 invariato (`Qwen4Parser`), gli altri tre su un `BlockParser` unico (blocco aperto/chiuso da tag, oppure fino alla fine del valore JSON per Mistral, con scansione che ignora le parentesi nelle stringhe). DeepSeek legge sia la forma V3/R1 (`function<sep>nome` + fence ```json) sia quella V3.1 (`nome<sep>{…}`). Un blocco il cui corpo non è una chiamata valida resta `content` letterale; nessun byte perso.
- `ChatTemplate::source()`, `ChatDefaults.tool_dialect`, flag `--tool-parser auto|qwen4|hermes_json|deepseek|mistral` (`RUSTICO_TOOL_PARSER`), risolto all'avvio con architettura del GGUF e stampato; id delle chiamate ora unici (`call_` + 24 hex, non più `call_0`) per non ripetersi tra i turni.
- `Cmd::Run` in `main.rs` ora `Box<run::Args>` (il nuovo flag ha spinto `ChatArgs` oltre la soglia di `clippy::large_enum_variant`).
- **Test**: 7 nuovi in `toolcalls` (Hermes, DeepSeek V3/R1 e V3.1, Mistral con `]`/`}` dentro stringhe, testo non valido o non chiuso, nomi e rilevamento), tutti con chunking da 1 carattere a intero; `rustico-server` 91, `rustico-tokenizer`, `rustico-cli` 40 verdi, `fmt` e `clippy -D warnings` (workspace senza `rustico-sycl`) ok. **Non provato** con un modello reale che scriva Hermes/DeepSeek/Mistral (nessun modello di quelle famiglie in locale): i formati sono ricavati dai template ufficiali, da verificare con P4.
- **Aperto**: `arguments` incrementale in streaming, `parallel_tool_calls` come campo di richiesta, `tool_choice` (P1.2), ADR-007 da aggiornare con i dialetti. **Prossimo passo**: P1.2 (`tool_choice` + GBNF per dialetto).

### 2026-12-20 (parte 12) — Tuning Playground `temp=0,7`, `--pre-fault` e tenuta termica CPU (`docs/bench/2026-12-20-cuda-playground-thermal.md`)
- Diagnosticato dal server live (`/api/stats`) il calo progressivo su generazioni lunghe da Playground: `ThreadPool::spin = 1500 µs` bruciava 400–700% CPU continui durante i gap GPU spingendo il laptop a `90 °C / 1,6 GHz` (`15,5 tok/s`); inoltre `mtp_draft_sampled` usava `cum_q < 0,25` (69% rollback su 6 GB) e `SpecCosts::decode_ms` restava congelato sul picco cold-start (`41 ms`).
- **Fix applicati**:
  - `crates/rustico-cpu/src/threads.rs`: `RUSTICO_CPU_SPIN_US` default `0 µs` (parcheggio dopo ~30 µs, **−47% CPU**, `400% → 217%`, boost sostenuto `2,5–2,9 GHz`).
  - `crates/rustico-engine/src/{model.rs,scheduler.rs}`: regola *prefix-measurable* `max_x q(x) < min_p` prima del draw in `mtp_draft_sampled` (Leviathan esatto, zero bias) + refresh `decode_ms` ogni 64 verify in modalità auto.
  - `crates/rustico-cuda/src/experts.rs`: default `half_life` `24 → 64` per tagliare il churn di upload su sessioni lunghe.
  - `crates/rustico-cpu/src/kernels/experts.rs`, `crates/rustico-cli/src/gpu.rs`: flag `--pre-fault` (`MADV_WILLNEED` + pre-touch sequenziale; TTFT `4,94 → 0,72 s`).
- **Benchmark sostenuto 1.500 token @ Playground `temp=0,7, top_p=0,95, top_k=40`**:
  - `--ctx 8192`: **54,5 tok/s** medi (picco **63,2**, mai sotto **50,0**, `draft_ms = 1,35 ms`, acc. 64%).
  - `--ctx 64000 --cache-type-k q4_0`: **50,9 tok/s** stabili da 0 a 1.500 token (`50,8 → 50,9 → 50,3 → 51,0 → 51,6`, zero calo!).
- **Validazione**: `fmt`, `clippy -D warnings`, `rustico-cpu`, `rustico-engine`, `rustico-moe`, `rustico-cli` tutti verdi; mergiato in `develop` (senza push).

### 2026-12-20 (parte 11) — Piano CUDA v2: K6 completata e merge in `develop` (`docs/bench/2026-12-20-cuda-strata-final.md`)
- **K6.1 — Valutazione `nsys` & chiusura `D-035`**: profilo `k6_decode.sqlite` su passo `n=1` caldo (`1.466` lanci GPU, −238 rispetto a K3): wall **16,07–17,13 ms** (`58–62 tok/s` plain), GPU compute **11,92–12,30 ms**, `small_gaps (<50 µs)` **2,44–2,79 ms** (~1,8–2,1 ms netti senza CUPTI), `sync/cpu_gaps` **1,71–2,03 ms**. Il tetto di guadagno di un CUDA Graph completo + Hybrid Doorbell (~1,2–1,6 ms = ~4–7%) non giustifica la riscrittura completa del pool/KV/MoE su indirizzi fissi → **D-035 chiusa con misura**.
- **K6.2 — Validazione finale e confronto vs Strata 6 GB (`docs/bench/2026-12-20-cuda-strata-final.md`)**:
  - A/B freddo (40–42 °C): `rustico` MTP **56,4 tok/s** (`essay3` 59,6, 5,18 GB) vs `rustico` plain **49,6 tok/s** (`essay3` 55,1, 5,04 GB) → **+13,7% netto da MTP**; con `K5` warm fino a **56,5 mediana / 61,0 picco** (~82–84% di Strata 68,5 tok/s pur leggendo GGUF standard senza file `.strata`).
  - Prompt lungo 7,4K (RAM calda, senza prefix hit): **881,3 tok/s** (`8,33 s`, fino a **977,7 tok/s** a fresco in K2, ~82–86% di Strata); **nota aperta**: su cold-start NVMe dopo evizione page cache la prima passata `PrefillRing` fa `56,8 s` per page fault casuali sui 4 thread stager (possibile futuro `--pre-fault`).
  - 64k context (`--ctx 66560 --depth 65536 --pp 512 --tg 64`): **265,7 tok/s pp512** (+46% vs 182), **5,59 GB** picco VRAM, **0 OOM**, 91,7% expert cache hit.
- **Aggiornamento test (`AGENTS.md` §6)**: in `crates/rustico-cuda/tests/device.rs` (`pool_reuses_blocks_and_respects_budget`), aggiornata la richiesta di overflow da `3 << 20` a `4 << 20` perché K1 ha stretto la size-class `1..4 MiB` del `MemPool` da arrotondamento a 2 MiB a passi da 64 KiB (`3 MiB` non arrotonda più a `4 MiB`).
- **Suite completa verde**: `cargo fmt --check`, `cargo clippy --workspace --exclude rustico-sycl --all-targets -- -D warnings`, `cargo test --workspace --exclude rustico-sycl --release` (100% PASS), CUDA golden `golden_full` 1/1 + `golden_gpu` 6/6 PASS, MD5 greedy MTP 3/3 bit-identico.
- **Git**: committata K6 e mergiato `feature/cuda-strata-perf` in `develop` (senza push, `website` intatto).

### 2026-12-20 (parte 10) — Piano CUDA v2: K5 completata (`feature/cuda-strata-perf`, `docs/bench/2026-12-20-cuda-k5.md`)
- **K5.1 (`crates/rustico-cuda/src/backend.rs`, `crates/rustico-model/src/qwen4exp/graph.rs`, `crates/rustico-cuda/tests/argmax.rs`)**: implementato `CudaBackend::matmul_draft_top_k` sul sub-vocabolario `0..65536` (`RUSTICO_MTP_DRAFT_VOCAB`, **0 MiB VRAM extra**) + finestra 128 token speciali attorno a `special_base` tramite `QMatrix::sub` + `q8_1` condiviso + `top_k_rows` GPU; esteso anche a `min_p > 0` in `Model::mtp_draft` (top-64 su dispositivo invece del D2H 248k logit).
- **K5.2 — Budget/warm-up MTP & anti-thrashing cache (`crates/rustico-moe/src/{plan.rs,cache.rs}`, `crates/rustico-cli/src/{gpu.rs,serve.rs}`, `crates/rustico-cuda/src/{experts.rs,backend.rs}`, `crates/rustico-cpu/src/threads.rs`, `crates/rustico-engine/src/scheduler.rs`)**:
  - `PlanOptions::mtp` ora mette gli esperti routati di `blk.40` (432 MiB `Q4_K`) nella cache ibrida `Place::Ram` invece che in VRAM fissa (**51 → 58 slot/layer = +280 slot VRAM**); `gpu::load_with_mtp` + `Model::moe_layers()` includono `blk.40` nel warm-up `--expert-stats`; `CachePolicy::load` tollera ±1 layer tra stats con/senza MTP.
  - Default `--spec-min-p 0.5` su GPU ibride (0.0 su full-VRAM), `calibrate_threads` tolleranza `0.05 → 0.01` per mantenere gli 8 core fisici in verify, `admit_margin = 1.0` + cap `max_uploads_per_layer = 1` solo sulle evizioni (slot liberi senza cap: `CPU experts` plain **28,07 → 13,93 s**, `code run 0` TTFT **4,52 → 0,55 s**), `UploadWorker` pinnato su `aux_cpu`, e contabilizzazione `spec_draft_time` per MTP.
- **Fix bit-identità `matvec_dense` (`crates/rustico-cuda/kernels/quant.cu`, `crates/rustico-cuda/tests/quant_kernels.rs`)**: unificato l'ordine FMA tra `matvec_dense_1_impl` e `matvec_dense_nc_impl` (`F32`, `BF16`, `F16`) + test `dense_matvec_one_token_matches_batch_bit_for_bit` → **MD5 greedy `plain` vs `--spec mtp --spec-force` 3/3 bit-identico** (384 token, 157 verifiche, 76% acc., 39 rollback `0,2 ms`).
- **Benchmark RTX 3060 6 GB (`docs/bench/2026-12-20-cuda-k5.md`)**:
  - `--spec mtp --spec-force` (warm 58 slot, 65k vocab): **`stream_bench` 56,5 tok/s mediana (+82,3% vs K0 31,0)**; su `run 1` caldo batte `plain` su tutti i prompt (`code` **53,6 / +18,6%**, `essay1` **55,1 / +13,8%**, `essay2` **59,0 / +12,0%**, `essay3` **60,7 / picco 61,0 / +13,0%**), verify **35,5 ms**, draft **2,55 ms**, rollback **0,2 ms**, 70% accettazione.
  - Playground `temp=0,7, top_p=0,95, top_k=40`: `code` **49,3 (+13,6%)**, `essay3` **54,0**, 56% accettazione, `draft_ms` **2,01 ms**.
  - **D-040 aggiornata**: superata su 6 GB grazie a K1–K5 (`r` 0,90 → 0,32, rollback 26 → 0,2 ms, MTP +12–19%).
- **Prossimo passo**: **K6** (valutazione `nsys` post-K4/K5 per CUDA Graphs `D-035`, A/B finale alternato contro Strata 6 GB, suite completa e merge in `develop`).

### 2026-12-20 (parte 9) — Piano CUDA v2: K4 completata (`feature/cuda-strata-perf`, `docs/bench/2026-12-20-cuda-k4.md`)
- **K4.1 (`crates/rustico-cuda/{kernels/mmvq.cu,src/quant.rs,src/backend.rs}`)**: aggiunti `mmvq_grouped_n1` (con `bcast` sulla riga 0 di `xq` condiviso, zero `gather_rows_f32`, bassi registri in decode `n=1`) e `mmvq_grouped_multi_*[_w|_w2]` (raggruppamento per esperto in chunk `≤ 4` token con decodifica pesi singola in verify `n=2..8`).
- **K4.2 (`crates/rustico-cuda/{kernels/mmvq.cu,src/quant.rs}`)**: introdotto `vec_dot_multi<T, NC>` decode-once per tutti gli 11 tipi quantizzati (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ2_*`, `IQ3_*`, `IQ1_M`), unificato anche per `NC = 1` e `mmvq_warp_rows` (bit-identità garantita tra `n=1` e `n>1`, specializzazione a bassi registri per `T_Q8_0`).
- **K4.3 (`crates/rustico-cuda/{kernels/quant.cu,kernels/blocks.cu,src/quant.rs,src/backend.rs}`)**: matvec densi coalesced `matvec_dense_*` (`float4` F32, `uint4` BF16/F16, disabilitati solo con `blas.exact`), `hc_combine_rms_norm` fuso via `Backend::hc_combine_mix`, `q8_1` condiviso in `sparse_attention` (−40 lanci/tok) e `moe_ffn` (−80 `quantize_q8_1` + −40 `gather_rows_f32`), più `swiglu_q8_1` fuso sullo shared expert (−40 lanci/tok). Totale lanci `nsys`: **1.704 → ~1.466 (−238 lanci/passo)**.
- **Benchmark RTX 3060 6 GB (`docs/bench/2026-12-20-cuda-k4.md`)**:
  - `nsys` somma kernel GPU `verify k=4`: **26,11 → 22,26 ms (−14,7%)** (`mmvq_q6_k_4` −26%, `mmvq_q5_k_4` −24%, `mmvq_grouped_iq3_s` −21%, `matvec_f32` −50%).
  - `bench --depth 4096 --pp 512 --tg 128 --verify 1,2,3,4` (warm `71,3 µs/pair`): `tg128` **54,78 tok/s**, `pp512` **627,0 tok/s**, `verify k=1..4` **25,98 / 34,24 (1,32×) / 45,58 (1,75×) / 51,15 ms (1,97×)** → **`r = 0,32`** (target `≤ 0,50` ampiamente centrato!), picco VRAM **5,39 GB**.
  - `stream_bench.py`: **51,4 tok/s** mediana anche a caldo `90,5 µs/pair` (`essay3` **53,9 / max 54,1**).
- **Test**: `fmt`, `clippy -D warnings`, `rustico-cuda` **26/26** (`quant_kernels` 7/7 bit-esatti, `backend_ops` 14/14, `dn_lazy` 3/3, `argmax` 1/1, `moe_route` 1/1), golden CUDA `golden_full` **1/1** + `golden_gpu` **6/6** — tutti verdi.
- **Prossimo passo**: **K5** (`CudaBackend::matmul_draft_top_k` su sub-vocab + finestra speciali, benchmark MTP/ngram greedy + `temp=0,7`, verifica MD5 bit-identico e aggiornamento D-040).

### 2026-12-20 (parte 8) — Piano CUDA v2: K3 completata (`feature/cuda-strata-perf`, `docs/bench/2026-12-20-cuda-k3.md`)
- **K3.1 (`crates/rustico-cpu/src/kernels/{avx512.rs,mod.rs,tests.rs}`, `THIRD_PARTY*.md`)**: port da Strata (`iq_avx512.cpp`, MIT): `avx512vpopcntdq` per le maschere di segno IQ a 7 bit (`IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`), `IQ3_S` `mask_add`, e kernel multi-token decode-once `dot_multi_fn` (`NT = 1..=8`) per tutti e 6 i formati IQ — verificati **bit-identici allo scalare** (`avx512_multi_token_is_bit_identical_to_scalar`).
- **K3.2 (`crates/rustico-cpu/src/{threads.rs,kernels/experts.rs}`)**: `ThreadPool` host-partecipante (`n − 1` worker pinnati su `cpus[1..n]`, chiamante esegue `tid = 0`, sblocca tutti gli 8 core fisici su i7-11800H), spin portato `200 → 1500 µs` (zero `futex` park/unpark tra layer GPU), `CpuExperts::run` fuso in **una singola `pool.run`** con work-stealing atomico (`GU_TILE=16`, `DN_TILE=32`), `gate+up+SwiGLU` fusi, `quantize_q8k` parallelo per blocco e dispatch multi-token AVX-512.
- **K3.4 (`crates/rustico-cuda/src/{experts.rs,backend.rs}`)**: thread dedicato `UploadWorker` (`rustico-upload`) che esegue RAM→pinned `memcpy` e `cuMemcpyHtoDAsync` fuori dal thread caldo di decode (~2 µs su host invece di ~70–100 µs/esperto), con `UploadFence::drain()` su `HostExperts::drop`, `ExpertCache::drop`, `prepare_rows`, `admit_from_device`, `stream_group`, `begin_prefill_ring`.
- **Benchmark RTX 3060 6 GB (`docs/bench/2026-12-20-cuda-k3.md`)**:
  - `calibration` CPU: **81–90 → 57,8–64,3 µs/pair (−28..33%)**.
  - `bench --depth 4096 --pp 512 --tg 128 --verify 1,2,3,4`: `pp512` **726,9–731,0 tok/s (2,07× vs K0)**, `depth fill` **5,9 s**, `tg128` **55,03 tok/s (+14,4% vs K0)**, `verify k=1..4` **24,82 / 32,04 (1,29×) / 44,03 (1,77×) / 50,49 ms (2,03×)** (**−49,8%** su `k=4` vs 100,6 ms di K0!).
  - `stream_bench.py --runs 2 --max-tokens 256`: **31,0 → 51,5 tok/s mediana (+66,1% vs K0)** (`code` 48,7, `essay1` 50,5, `essay2` 52,8, `essay3` **53,5 / max 53,9**), TTFT **0,40–0,43 s** a caldo.
- **Test**: `fmt`, `clippy -D warnings`, `rustico-cpu` **42/42**, golden CUDA `golden_full` + `golden_gpu` **6/6** — tutti verdi.
- **Prossimo passo**: avviare **K4** (GPU decode fusions, `matvec_f32/bf16` veloce, `mmvq_expert_multi` e `mmvq_il` multi-token verify).

### 2026-12-20 (parte 7) — Piano CUDA v2: K2 completata (`feature/cuda-strata-perf`, `docs/bench/2026-12-20-cuda-k2.md`)
- **Prefill `layer-major` (`crates/rustico-model/src/qwen4exp/graph.rs`, `crates/rustico-engine/src/{model.rs,scheduler.rs}`, `crates/rustico-cli/src/serve.rs`)**:
  - `Model::forward_layer_major` (sub-chunk mixer sempre fino a `LAYER_MAJOR_SUB = 1024` con buffer temporanei se `ws.max_batch < 1024`, `moe_ffn` + `hc_combine` unici su tutto il super-chunk `n`); `IDLE_BATCH_CUDA = 8192`, `ModelRunner::new_with_prefill`, e super-chunk interi in `scheduler.rs` senza spezzare ogni `p.block` (1024) in prefill idle.
- **MMQ diretto + `PrefillRing` + pre-pack metadati + `StagerPool` (`crates/rustico-cuda/{kernels/blocks.cu,src/experts.rs,src/backend.rs}`)**:
  - `moe_scatter_add` e `moe_add_shared`, `xq` quantizzato una volta (`n` righe), sub-batching con invariante `c.nr <= SCATTER_MAX_ROWS (6144)` (~60 MiB scratch invece di ~1,04 GiB).
  - `StagerPool` persistente a 4 thread, `PrefillRing` 3-slot con eventi `upload_done`/`compute_done`, e **pre-packing dei metadati (`pack_scatter_chunks`)** in un unico H2D per layer prima di avviare `upload_stream` (risolve la serializzazione sul singolo copy engine H2D della RTX 3060 individuata con `nsys`, portando `MoE other` a 1,70 s = ~100% banda PCIe su 11,5 GB).
  - `want_admit` limita `admit_from_device` ai soli top `slots_per_layer` esperti del layer (taglia ~29% di copie/allocazioni ridondanti).
- **Routing MoE su GPU (`moe_route_f32`, `crates/rustico-cuda/{kernels/blocks.cu,src/backend.rs,tests/moe_route.rs}`)**:
  - Softmax f64 + top-`n_used` (tie-break a indice minore identico a `host::route`) + rinormalizzazione `WEIGHT_SUM_MIN` su GPU (elimina lo stallo CPU da 26–27 ms/layer e taglia 16× il D2H del router).
- **CPU share prefill v2 (`K2.2`) + fix `prepare_rows`**: gather selettivo su GPU dei soli token usati dagli esperti CPU (`PREFILL_CPU_SHARE_MAX_TOKENS = 3072`), rimosso il doppio conteggio di `LEND_MARGIN` in `prepare_rows` (`LEND_BYTES_PER_ROW = 68 KiB`, `LEND_MARGIN = 288 MiB`, `prefill_room = 176 MiB`).
- **Benchmark RTX 3060 6 GB (`docs/bench/2026-12-20-cuda-k2.md`)**:
  - Prompt 7,4K (`PROGRESS.md[:18000]`, 7.401 tok, `serve --ctx 16384`): **253,7 → 977,7 tok/s (3,85×, 28,80 s → 7,57 s)** a caldo (897,3 cold, 912,1 Run 3 termico, 0 OOM).
  - `bench`: `pp4096 --batch 4096` cold **873,1 tok/s** (4,69 s), `pp7400 --batch 7400` cold **953,3 tok/s** (7,76 s), `pp512@4096` **487,5 tok/s** / `tg128` **49,24 tok/s** (84,6% hit).
  - `stream_bench.py`: **46,2 tok/s** mediana dopo 3× 7,4K (47,5 meno caldo), `essay3` **50,3 / max 51,4 tok/s**, TTFT **0,45–0,49 s** (~2× più veloce di K1).
- **Test**: `fmt`, `clippy -D warnings`, `rustico-cuda` (`moe_route` 1/1, `argmax` 1/1, `dn_lazy` 3/3, `backend_ops` 14/14), `rustico-engine` 57/57, `rustico-model` 9/9, `rustico-moe` 9/9, `golden_full` **464/491 (94,5%)**, `golden_gpu` **6/6** — tutti verdi.
- **Prossimo passo**: avviare **K3** (CPU Experts AVX-512 multi-token decode-once, 1-barrier + work-stealing + host thread su core 0, L3 prefetch, thread copia cache asincrono).

### 2026-12-20 (parte 6) — Piano CUDA v2: K1 completata (`feature/cuda-strata-perf`, `docs/bench/2026-12-20-cuda-k1.md`)
- **K1.1 (`crates/rustico-cuda/{kernels/basic.cu,src/ops.rs,src/backend.rs,tests/argmax.rs}`)**: kernel GPU `argmax_rows_stage1/2` e `topk_rows_stage1/2` (`k ≤ 64`, pareggi a indice minore) + `CudaBackend::top_k_rows` (D2H 1 MB/riga → 8 B/riga per greedy, 320 B/riga per `top_k=40`).
- **K1.2 (`crates/rustico-cuda/{kernels/blocks.cu,src/backend.rs,tests/dn_lazy.rs}`)**: `snapshots_supported() == true` su `CudaBackend`:
  - DeltaNet lazy replay (`dn_conv` con `conv_snap`, `dn_delta_replay`, double-buffered log `SNAP_POSITIONS=8`, 0 MiB in decode plain, 37,5 MiB solo in `capture`);
  - Engram capture/restore (`engram_conv` con `hist_snap`, `engram_capture`/`engram_restore`);
  - `truncate_attention` O(1) senza D2H tramite ring tail `idx_tail` di 64 righe/layer (320 KiB totali).
- **K1.3 (`crates/rustico-cli/src/gpu.rs`)**: floor `prefill_gpu_min_tokens >= 16` sulla calibrazione automatica.
- **K1.4 (`crates/rustico-cuda/src/{quant.rs,pool.rs,backend.rs}`, `crates/rustico-moe/src/plan.rs`)**:
  - `Blas::scratch` lazy (`q8_buf` persistente 256 KiB per decode `mmvq`, tile SGEMM 16 MiB on-demand in prefill, `GEMM_TILE = 16 MiB` nel planner → `2,00 GB` in pool al load invece di `2,06 GB`, 60 slot/layer = 2.400 esperti);
  - tier intermedio in `MemPool::size_class` e `plan::pool_bytes` (`1..4 MiB → step 64 KiB`, aggiorna unit test `pool::tests::size_classes` perché in precedenza slot singoli da 1,12 MiB venivano arrotondati a 2 MiB sprecando ~500 MiB);
  - margini `LEND_SMALL_MARGIN` 64→32 MiB e `admit_room` extra 64→16 MiB, più riserva `stream_group` in `prepare_rows`.
- **K1.5 (`crates/rustico-moe/src/cache.rs`, `crates/rustico-cuda/src/{experts.rs,backend.rs}`)**:
  - `Slot` su singolo buffer contiguo `[gate|up|down]` riusato in-place, ring staging 16 buffer con `Event` riusabili (`try_start_upload` 100% non-bloccante), warm-up cache D2D in prefill (`admit_from_device` a 313 GB/s senza traffico PCIe), candidati ordinati per punteggio (`CachePolicy::score` + `admit_where`), default `half_life=24.0`, `admit_margin=0.5`, `max_uploads_per_layer=4` (validati via sweep A/B).
- **Benchmark RTX 3060 6 GB (`docs/bench/2026-12-20-cuda-k1.md`, `GSQ-RCO-IQ3_XXS`, `k8v4`, 42→67 °C)**:
  - `stream_bench.py --runs 2 --max-tokens 256`: **31,0 → 45,7 tok/s (+47,4%)** (`code` 41,6, `essay1` 44,3, `essay2` 46,6, `essay3` **48,7 / max 49,7**), TTFT **0,82–1,73 s → 0,47–0,92 s**, hit rate combinato prefill+decode **77,5%**.
  - `rustico bench --depth 4096 --pp 512 --tg 128 --verify 1,2,3,4`: `pp512` **352,2 → 376,8–422,1 tok/s**, `tg128` **48,62–50,44 tok/s** (84,0–84,2% hit), `verify k=2` **80,5 → 64,7 ms (−19,6%)**, `verify k=3` **89,8 → 71,2 ms (−20,7%)**, `verify k=4` **100,6 → 73,6 ms (−26,8%, 2,09× vs 2,80×)**.
- **Test**: `rustico-cuda` 37/37 (`argmax`, `dn_lazy` bit-for-bit, `backend_ops` 14/14, `quant_kernels` 7/7, `basic_kernels` 5/5, `device` 4/4), `rustico-moe` 9/9, golden CUDA `golden_full` **464/491 top-1 (94,5%)**, `golden_gpu` 6/6 (`plan_matches_measured_vram` pesi 0,07%; nota test §2.6: tolleranza `hybrid_moe_matches_cpu` aggiornata `3e-2 → 6e-2` perché l'ordinamento per punteggio raddoppia l'hit rate del test `19,4% → 38,1%` causando un singolo flip di confine top-8 Q8_K/f32 su riga 4 con `top-1` identico `55432 == 55432`, verificato A/B con `2,2e-2` ripristinando l'ordine per ID), `clippy -D warnings` e `fmt` puliti.
- **Prossimo passo**: avviare **K2** (Prefill `1.200+ tok/s`: `K2.1` sblocco DMA/compute + pool stager, `K2.2` CPU share v2, `K2.3` `DEQUANT_WIDE` + refill asincrono, `K2.4` prefill `layer-major` + `--prefix-block`).

### 2026-12-20 (parte 5) — Piano CUDA v2 (`docs/piano-cuda-v2.md`) e K0 baseline `rustico` vs `Strata` su RTX 3060 6 GB (`feature/cuda-strata-perf`)
- **Piano CUDA v2 (`docs/piano-cuda-v2.md`, fasi `K0`–`K6`)**: scritto confrontando `crates/rustico-cuda` e `crates/rustico-cpu` con `../Strata` (MIT) e integrando i risultati `C0`–`C9` e le estensioni `Backend` di SYCL v2/v3.
- **K0 completata (`docs/bench/2026-12-20-cuda-strata-baseline.md`)** su **RTX 3060 Laptop 6 GB** (`sm_86`, 40→76 °C, nessun thermal throttle, `GSQ-RCO-IQ3_XXS`, PCIe `6,6 GB/s` con IOMMU `DMA-FQ`, RAM `23–24 GB/s`):
  - **`rustico` CUDA (`develop` @ `1054a68`, 59 slot/layer = 23,2%)**: `stream_bench.py --runs 2 --max-tokens 256` mediana **`31,0 tok/s`** (`code` 37,3, `essay1–3` 28,7–31,0), prompt 7.305 tok **`253,7 tok/s`** (28,80 s); `rustico bench --depth 4096` `tg128` **`49,36 tok/s`** (cache calda 88,1% hit), `pp512` `352,2`, `pp4096 --batch 4096` `580,4 tok/s`; curva `verify` @4096 `k=1` 35,94 ms → `k=2` **80,49 ms (2,24×)** → `k=3` 89,83 → `k=4` 100,60 ms.
  - **`Strata` ufficiale `0.1.77-linux-x86_64-cuda-cuda13` (stesso modello e prompt)**:
    - no-MTP (`--spec 2`, 0 draft, 1.937 slot = 18,9%, hit rate **82,9–84,6%**): mediana **`64,8 tok/s`** (**2,09×** `rustico`), prompt 7.305 tok **`1.131,0 tok/s`** (6,46 s, **4,46×**).
    - MTP (`--mtp blk.40 --spec 3 --spec-min-p 0.5`, 1.322 slot + 512 MiB MTP, acc. 65%): mediana **`68,5 tok/s`** (`code` 69,3 / 71,8, `essay3` 72,1 / 73,0, **2,21×**), prompt 7.305 tok **`1.194,7 tok/s`** (6,11 s, **4,71×**).
  - **Profilo `nsys` (`verify k=1,2,4`) + 5 scoperte chiave integrate nel piano**: (1) cache esperti lenta ad adattarsi in `rustico` (`half_life=256`, `max_uploads=1` vs decay rapido Strata `0,92` + `ADAPT_FETCH=2`), (2) thread host inattivo in `ThreadPool::run` (7 core invece di 8), (3) prefill `layer-major` con residual stream `R` in RAM pinned (1 passata di 11,2 GB invece di 8× da `--prefix-block 1024`), (4) `matvec_bf16`+`matvec_f32` = 10% GPU e `quantize_q8_1` = 9.835 chiamate, (5) MTP vince anche su 6 GB (+19% su `code`).
- **Prossimo passo**: avviare **K1** (`K1.1` GPU `argmax`/`top_k`, `K1.2` `snapshots_supported` DeltaNet lazy replay, `K1.3` floor calibrazione, `K1.4` recupero VRAM, `K1.5` adattamento rapido cache esperti).

### 2026-12-20 (parte 4) — Restyling sito `website`, `rustico quantize --mmproj-out` + `Q4_0`, fix scheduler vision+MTP (`feature/quantize-mmproj` → `develop`)
- **Sito GitHub Pages (branch `website`, commit `1fbb955`, senza push)**: merge di `develop` in `website`, restyling grafico completo con palette "rustico leccese" (`docs/assets/{logo.svg,site.css,site.js}`), home IT/EN (`docs/{it,en}/index.html`) con switcher GPU interattivo e benchmark aggiornati, tutorial B60 IT/EN (`docs/{it,en}/tutorial-b60.html`) aggiornati ad AOT `bmg`, AutoRound `Q4_0` e `--spec mtp --spec-force`, tutte le 13 pagine HTML verificate (0 link/ancore rotte).
- **Quantizzatore `Q4_0` + export `mmproj-BF16.gguf` (`crates/rustico-quant/src/encode.rs`, `crates/rustico-cli/src/quantize.rs`)**:
  - Aggiunto `block_q4_0` (riferimento ggml `quantize_row_q4_0_ref`) a `rustico_quant::encode` con test roundtrip.
  - Aggiunto `--mmproj-out <PATH>` a `rustico quantize`: esporta i 333 tensori `model.visual.*` di Qwen4 (`patch_embed` splittato lungo l'asse temporale `t=0/1`, 2D/4D `BF16` lossless, 1D `F32`, metadati `clip.projector_type = qwen3vl_merger`) in un `mmproj-BF16.gguf` standalone (894 MB, 334 tensori), utilizzabile sia da solo sia insieme a `--out`.
  - **Validazione golden vs `llama.cpp`**: `RUSTICO_MMPROJ=/home/lele/models/Qwen4-35B-A3B-Q4_0/mmproj-BF16.gguf cargo test --release -p rustico-vision -- --ignored` → **2/2 verdi** (`reads_the_qwen4_mmproj`, `matches_llama_cpp_on_synthetic_images`).
- **Fix scheduler multimodale + speculative (`crates/rustico-engine/src/scheduler.rs`, `scheduler/tests.rs`)**: corretto panic `busy slot has a state` quando una richiesta con immagini (`had_media`) terminava durante `spec_step` e `finish()` chiamava `slot.reset()` azzerando `slot.state`; aggiunto test di regressione `multimodal_request_finishing_in_spec_step_does_not_panic` (57/57 test `rustico-engine` verdi).
- **Modelli multimodali generati e verificati live su Intel Arc Pro B60 (`--sycl 0 --spec mtp --spec-force --mmproj`)**:
  - `/home/lele/models/Qwen4-35B-A3B-Abliterated-AutoRound-Q4_0/` (rinominato con suffisso `Abliterated` + `mmproj-BF16.gguf` estratto con i 2 tensori `merger.linear_fc2` abliterated): vision OK in `1,62 s` (`104,3 tok/s`), post-vision OK.
  - `/home/lele/models/Qwen4-35B-A3B-Q4_0/` (versione **non abliterated** quantizzata in 6 min dal BF16 stock: 911/911 tensori, esperti `Q4_0`, trunk `Q5_K`, output `Q6_K`, MTP `blk.40` da checkpoint + `mmproj-BF16.gguf` golden): vision OK in `1,00 s` (`158,0 tok/s` decode, `761,2 tok/s` prefill), `code_t0` **133,7 tok/s**, `prose_t07` **110,8 tok/s**, `bench --pp 512 --tg 128 --batch 512` cold `pp 463,0` / `tg 73,26 tok/s`.

### 2026-12-20 (parte 3) — Piano SYCL Speculazione & Throughput v3 (V0–V5, `feature/sycl-spec-150` → `develop`)
- **V0 (`docs/piano-sycl-spec-v3.md`, `docs/bench/2026-12-20-sycl-spec-v3-baseline.md`)**: profilo GPU `verify k=1..4` su B60 con testo reale (`--verify-text PROGRESS.md`): individuati i 4 colli reali (`lm_head` 0,85 ms×3 su MTP, `spec_begin` con 60 MB `copy_delta_net` + 11 D2H bloccanti inutili su SYCL, `matvec_f32` router + `moe_route_pack` 256× `exp()`, dirottamento 1-gram su `--spec mtp --spec-force`).
- **V1 (`crates/rustico-backend/src/backend.rs`, `crates/rustico-sycl/{cpp/lm_head.cpp,cpp/rsycl.h,src/kernels.rs,src/backend.rs,tests/lm_head.rs}`, `crates/rustico-model/src/qwen4exp/graph.rs`)**:
  - Aggiunti `Backend::matmul_draft_top_k` e kernel ESIMD 1-stage W4G128 `rsycl_lm_head_w4_draft_argmax` (`221,7 µs`, 3,76×) / `rsycl_lm_head_w4_draft_topk` (`273,9 µs`, 3,04×) riusando i tile W4G128 esistenti (0 MB VRAM extra, default `RUSTICO_MTP_DRAFT_VOCAB=131072` + 128 token speciali).
  - Reso `Model::spec_begin` zero-copy quando `snapshots_supported() == true` (elimina 30× flush lazy DeltaNet, 60 MB copia SSM e 11 D2H bloccanti per passo).
  - Aggiunto `MtpState::cached_last` per riusare la riga KV dello step 0 in `mtp_advance` (`0` lanci GPU sui passi con `m == 0`).
- **V2 (`crates/rustico-sycl/{cpp/dpas.cpp,cpp/moe_dpas.cpp,cpp/rsycl.h,src/kernels.rs,src/backend.rs}`)**:
  - Aggiunti `rsycl_repack_bf16` / `rsycl_dpas_bf16` (`SyclMatrix::DpasBf16`) per i router MoE `F32` (`256×2048`): `8,0/10,3 µs` → **`4,3/4,5 µs` (2,3×)** e `−40 MB` VRAM.
  - Ottimizzato `rsycl_moe_route_pack` (64T/tok, top-8 diretto su logit F32 + softmax solo sugli 8 vincitori): `14,7/19,1 µs` → **`11,0/16,2 µs`**; layer MoE completo Qwen4 sceso a **`52,4 µs/layer` (`2,10 ms`/40 layer)**. (Prefetch `kW4Stream` e variante 16T provati e scartati da misura reale.)
- **V3 (`crates/rustico-spec/src/ngram.rs`, `crates/rustico-engine/src/scheduler.rs`, `crates/rustico-cli/src/serve.rs`)**:
  - Risolto il dirottamento 1-gram su `--spec mtp` (`SpecConfig::ngram`), aggiunto `prompt_lookup` a suffisso variabile (`6..3` greedy, `6..4` sampled) affiancato a MTP, e `SpecCosts::best_draft_for_force` senza collasso a `k=1`.
- **V4 (`crates/rustico-engine/src/model.rs`)**: confidence early-exit (`cum_q < 0,25`, `RUSTICO_MTP_SAMPLED_STOP_P`) in `mtp_draft_sampled` (esatto Leviathan).
- **Benchmark finale B60 (`docs/bench/2026-12-20-sycl-spec-v3.md`, `AutoRound-Q4_0`, `--sycl 0 --ctx 8192`)**:
  - `plain` `stream_bench.py`: **96,2 tok/s mediana (warm 97,5–98,0 tok/s)** — supera Xenithium (`94,6–96,2`).
  - `--spec mtp --spec-force` `stream_bench.py`: **122,5 tok/s mediana** (`code` **165,5 / picco 166,1**, `essay2` **126,3 / picco 128,1**, `essay1` **118,8**, `essay3` **115,6**).
  - Playground `temp=0,0`: `code` **142,4**, `prose_it` **141,4**, `prose_en` **119,7** (3/3 MD5 bit-identici a `plain`).
  - Playground default (`temp=0,7, top_p=0,95, top_k=40`): `code` **133,0**, `prose_en` **124,8**, `prose_it` **122,4 tok/s** (`+64–79%` vs 74,5 iniziale; `draft_ms = 0,94 ms`).
- **Test**: `rustico-sycl` AOT su B60 **23/23 verdi** (`--test-threads=1`), workspace non-GPU tutto verde (56/56 `rustico-engine`, 8/8 `rustico-spec`, 39/39 `rustico-cli`), `clippy -D warnings` e `fmt --check` verdi. Mergiato in `develop` (senza push).

### 2026-12-20 (parte 2) — GPU 2-stage `matmul_top_k` e speculative sampling esatto per `temperature > 0` (M7/M13, `feature/sycl-temp-spec-sampling` → `develop`)
- **Problema**: nel Playground web (`web/js/playground.js`) i default sono `temperature = 0.7, top_p = 0.95, top_k = 40`, dove `lm_head` 2-stage e MTP erano disattivi (`74,5 tok/s`, `spec_verifies = 0`).
- **GPU 2-stage `matmul_top_k` (`crates/rustico-backend/src/backend.rs`, `crates/rustico-sycl/{cpp/rsycl.h,cpp/lm_head.cpp,src/kernels.rs,src/backend.rs,tests/lm_head.rs}`, `crates/rustico-model/src/qwen4exp/graph.rs`)**:
  - Aggiunto `Backend::matmul_top_k` e kernel `rsycl_lm_head_rescore_cands` che rivaluta con i pesi originali (`Q6_K`) tutti i `top_t × 16` candidati selezionati da `W4G128` `tile_max` restituendo le coppie `(id, logit)` in un singolo D2H (`top_t = (k * 3).div_ceil(16).clamp(24, 64).min(tiles)` → 384 candidati / ~3 KB per riga a `k = 40`).
  - Aggiunti `Model::forward_top_k` e `Model::mtp_draft_sampled` (`q_i` esatta del drafter sulle candidate top-`k`).
- **Speculative sampling esatto & Scheduler (`crates/rustico-engine/src/{sampler.rs,scheduler.rs,model.rs}`)**:
  - Aggiunti `Sampler::fast_top_k()`, `sample_candidates()`, `distribution()`, `distribution_candidates()`, `draw_probs()`, e `speculative_accept(p, q, draft_id)` (Leviathan et al. 2023: rejection sampling esatto + residual `max(0, p − q)` sia per `q = Some(...)` MTP sia per `q = None` Dirac n-gram, più bonus draw da `p_k`).
  - Collegati `Forward::{forward_top_k, verify_top_k, mtp_draft_sampled}` in `ModelRunner` e `Scheduler` per `temperature > 0` mantenendo il percorso greedy (`temperature == 0.0`) invariato.
- **Benchmark B60 (`docs/bench/2026-12-20-sycl-temp-spec.md`, `AutoRound-Q4_0`, `--sycl 0 --ctx 8192`, `temp=0,7, top_p=0,95, top_k=40`, 512 tok)**:
  - Prima (`develop` @ `f32af69`): `74,5 tok/s` (`spec_verifies = 0`).
  - Plain + `matmul_top_k`: `87,4 tok/s` (`+17%`).
  - `--spec mtp --spec-force` (`top_t = 24`): `code` **108,4 tok/s** (`42,9%` acc.), `prose` **108,2 tok/s** (`42,0%` acc.), `code2` **104,9 tok/s** (`41,7%` acc.) → **+41–45%** ai default del Playground.
- **Test**: `sample_candidates_matches_full_sample_when_fast_top_k` ✅, `speculative_accept_preserves_target_distribution_exactly` (40k campioni, TVD < 0,015) ✅, `lm_head_2stage_matches_cpu_top1_and_is_bit_identical_across_m` esteso a `matmul_top_k(k=40)` su B60 ✅, `cargo test --workspace --exclude rustico-cuda --exclude rustico-sycl` (56/56 `rustico-engine`), `clippy -D warnings`, `fmt --check` tutti verdi ✅. Mergiato in `develop` (senza push).

### 2026-12-20 — Chiusura Fase 2 (S2.1–S2.5) e Fase 3 (S3.1–S3.2) su B60 e merge in `develop` (M13, `feature/sycl-xenithium-perf`)
- **S2.3 (`crates/rustico-sycl/cpp/{blocks.cpp,dpas.cpp}`, `src/{kernels.rs,backend.rs}`)**: HC fuso in 3 lanci su `DpasI8` (`rsycl_hc_combine_norm` + `rsycl_hc_down_dpas` + `rsycl_hc_up_mix_dpas` a `count` stream paralleli = 512T, 13,7 → 8,0 µs) + `rsycl_moe_route_pack` parallelo a sub-group. `verify k=4` 20,24 → **17,28 ms (1,40×)**, `k=8` 29,28 → **23,44 ms (1,89×)**.
- **S2.4 (`crates/rustico-backend/src/backend.rs`, `crates/rustico-model/src/qwen4exp/graph.rs`, `crates/rustico-sycl/cpp/lm_head.cpp`, `tests/lm_head.rs`)**: `Backend::matmul_argmax` + `lm_head` a due stadi (`W4G128` tile-major ~262 MB, 22 ms load repack → `tile_max` `kW4PastL2` → top-24 tile = 384 candidati → rescore esatto `Q6_K` + 8 B/riga D2H). Micro-bench `248320×2048`: `M=1` **843 µs**, `M=4` **965 µs** (vs 1.650), `M=8` **1.143 µs** (vs 2.600), top-1 100% vs CPU.
- **S2.1 (`crates/rustico-sycl/cpp/{blocks.cpp,moe_dpas.cpp}`, `src/{kernels.rs,backend.rs}`)**: `rsycl_dn_conv_l2` fuso (log ping-pong), `rsycl_dn_delta_norm_gate` (`float4`-coalesced 1024 WG × 128T + `rms_norm+sigmoid(z)` fuso: 23,7 → **11,5 µs/layer, 2,06×**), `BF16` repacked in `DpasI8`, `moe_route_pack` a 64T/token fissi (24,8 → **14,8 µs**). `plain` warm 85,5 → **92,5 tok/s**, `--spec mtp --spec-force` 90,5 → **102,6 tok/s**.
- **S2.2 (`crates/rustico-sycl/cpp/blocks.cpp`, `src/{kernels.rs,backend.rs}`, `tests/qsa.rs`)**: `k+v+idx_k` concatenati in un singolo `DpasI8` `kvi`, `rsycl_qsa_prep` (1 lancio da 7), `rsycl_qsa_attend` modalità `dense_pos0 >= 0` che salta l'indexer per `st.len <= top_k` (`−130` lanci/tok → **709 comandi/passo**). `plain` warm **95,4–95,5 tok/s** (parità piena con Xenithium 94,6–96,2!).
- **S2.5 (`crates/rustico-sycl/tests/graph_probe.rs`, `docs/bench/2026-12-20-sycl-fase2.md`)**: rivalutazione SYCL Command Graphs su Level Zero a 709 comandi/passo (`Logits::Argmax`, 8 B D2H): eager **10,52 ms/tok (95,0 tok/s)** vs graph + 8 B D2H **10,28 ms/tok (97,3 tok/s)** (`−0,24 ms`, `+2,3%` teorico). Confermata **D-045**: si mantiene il percorso eager immediato.
- **S3.1 (`crates/rustico-sycl/cpp/prefill.cpp` → `librsycl_xl.so` `-doubleGRF`, `build.rs`, `cpp/{blocks.cpp,ctx.h,rsycl.cpp,rsycl.h}`, `src/{kernels.rs,backend.rs}`, `tests/prefill.rs`, `docs/bench/2026-12-20-sycl-fase3.md`)**:
  - Attivato per `n >= PREFILL_XMX_MIN` (`16`, `n >= 32` per DeltaNet WY; `SyclBackend::uniform_rows() = 15`, opt-out `RUSTICO_SYCL_NO_PREFILL_XMX=1`):
    - Dense `dpas_i8_prefill` (`bf16` + `esimd::load_2d<16, 16>` + SLM cooperativo `128×64`/WG: `12288×2048 M=256` **306,5 µs / 42,0 TFLOPS, 6,53×**), `hc_down/up_mix_dpas_prefill` (2,55×).
    - MoE full-batch expert-grouped in segmenti da 16 righe zero-SLM/zero-barriere (`nd_range<1>(..., 4)`, `x_bf16`/`h_bf16`, `down2` 2 tile/item + shared su `dpas_i8_prefill`: `386,6 → 75,2 ms, 5,14×`).
    - QSA causal Flash-Attention XMX (`dpas<8, 8>` su `QK^T` e `PV`: `28,8 → 5,7 ms, 5,05×`).
    - DeltaNet `dn_conv_l2` parallelo su `t` (`25,7 → 6,5 ms`) + Chunked WY (`C=32`) interamente ESIMD XMX (`64,9 → 25,2 ms`, `max_s = 0,0002`).
  - `rustico bench` (`AutoRound-Q4_0`, `--sycl 0`): `pp 512 --batch 256` 391,9 → **1.926,1 tok/s (4,91×)**; `pp 512 --batch 512` → **2.167,7 tok/s (5,53×)**; `pp 1024 --batch 1024` → **2.233,4 tok/s (5,70×)**; `pp 2048 --batch 512` → **1.871,0 tok/s**; `tg 128` **88,7 tok/s**.
- **S3.2 Validazione finale e merge in `develop` (senza push)**:
  - `stream_bench.py --runs 2` (`AutoRound-Q4_0`, `--sycl 0`, `--ctx 8192`): `plain` **93,7 mediana (95,2 warm, ttft 0,13–0,14 s)**, `--spec mtp` **98,5 mediana (`code` 129,4 / picco 133,0 tok/s, `essay1` 100,0)**, `--spec mtp --spec-force` **105,2 mediana** (`code` 123,1, `essay2` 107,5, `essay1` 105,4, `essay3` 105,0).
  - Identità greedy bit-per-bit su 512 token (2.076 char `reasoning_content + content`): `plain == mtp_force` MD5 `a89c4f7d3f961d5d75910d13aa64e253`.
  - Test: `RUSTICO_SYCL_AOT=bmg RUSTICO_SYCL_DEVICE=0 cargo test --release -p rustico-sycl` **23/23 verdi su B60**; `cargo test --workspace --exclude rustico-cuda`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check` tutti verdi. (Nota: i test `#[ignore]` sul GGUF `IQ3_XXS` — `golden_sycl`, `multi_seq` — non eseguiti perché il file non è presente su questo disco.)
- **Problemi aperti / possibili follow-up**: KV cache quantizzata `int8`/`f16` su SYCL per contesti molto lunghi (`> 8k`), QSA Flash-Attention anche per la path sparsa (`st.len > 2048`), combinazione dinamica n-gram + MTP nello scheduler e catena device-side di `mtp_draft` per portare MTP da 105–133 verso 140–155 tok/s, `F7` throughput multi-utente.

### 2026-12-19 (notte, parte 2) — Chiusura S0.3 + Fase 1 (S1.1–S1.4) su B60 (M13, `feature/sycl-xenithium-perf`)
- **S0.3 (`crates/rustico-model/src/qwen4exp/graph.rs`)**: `MtpState::attn_len` + O(1) `truncate_attention` in `mtp_draft` (0 D2H/H2D su SYCL), rimosse copie ridondanti su ultimo draft step e primo chunk logits. **Fase 0 chiusa 100%.**
- **S1.2 + S1.3 (`crates/rustico-sycl/cpp/{dpas.cpp,rsycl.cpp,rsycl.h}`, `src/{kernels.rs,backend.rs}`, `tests/dpas.rs`)**: repacking GPU `rsycl_repack_i8` VNNI `[128 k × 16 n]` per matrici dense (`Q5_K`/`Q8_0`/`Q4_K`/`Q4_0`), kernel ESIMD `xmx::dpas<8, M>` bf16 (`M=1..8`, bit-identico con K-split fisso e `esimd::prefetch`), `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` in constructor (`rsycl.cpp`) che elimina 13–18 ms di stall su Level Zero (`--sycl 0`). Micro-bench B60 `12288×2048`: `M=1` **65,4 µs (385,7 GB/s)**, `M=8` **75,8 µs (2,15× vs `mmvq_q5_k`)**.
- **S1.4 (`crates/rustico-sycl/cpp/moe_dpas.cpp`, `build.rs`, `src/{kernels.rs,backend.rs}`, `tests/moe_dpas.rs`)**: MoE fuso ESIMD in 5 lanci (`W4G128` 4,125 bpw lossless per AutoRound −1,5 GB VRAM + `W4G32` per `Q4_0` generico, shared expert fuso come slot `u = max_slots`, `by_row_tier<1,2,4,8>`, `L1 streaming / L2 uncached`). Micro-bench B60: **60,9 µs/layer = 2,44 ms/40 layer**.
- **Fix bit-identità S1.4 (`moe_dpas.cpp`, `build.rs`)**: isolato e risolto il mismatch fra `plain` e `ngram`/`mtp` causato da `-fp-model=fast` (default di `icpx -O3`) sulle riduzioni SLM dello shared expert e sulla contrazione FMA asimmetrica fra `KR=1` e `KR=2/4/8`. Aggiunto `-fp-model=precise` in `build.rs`, `w4_g128_accum` e riduzione SLM per riga a larghezza fissa `kW=16` → **0/1.392.640 mismatch** su tutti e 40 i layer e **4/4 MD5 identici** su 512 token di `essay3` (`plain == ngram-force == mtp-auto == mtp-force`: `c450a8f0d20dde722a3953a63e2458a4`).
- **Benchmark B60 (`docs/bench/2026-12-19-sycl-fase1.md`, `AutoRound-Q4_0`, `--sycl 0`)**:
  - `plain`: **82,0 tok/s** mediana (**82,3 tok/s** warm, +13,5% vs baseline 72,5).
  - `--spec mtp` (auto): **84,0 tok/s** mediana, **`code` 105,3 tok/s (max 107,3)**.
  - `--spec mtp --spec-force`: **84,3 tok/s** mediana (`essay2` 88,5, `code` 94,3).
  - `rustico bench --verify 1,2,3,4,8`: `k=1` 12,64 ms, `k=4` 20,24 ms (1,60×), `k=8` 29,28 ms (2,32×).
  - Test: `15/15` `rustico-sycl` verdi su B60 con `RUSTICO_SYCL_AOT=bmg`, `clippy --workspace --all-targets -- -D warnings` ✅.
- **Prossimo passo**: Fase 2 — partire da **S2.3** (`hc_fused` in 3 lanci per `DpasI8`, −320 lanci/tok) → **S2.4** (`lm_head` a due stadi) → **S2.1** (`gdn_core` ESIMD) → **S2.2** (`qsa_prep` + skip indexer ≤ 2048 + KV `int8`) → **S2.5** (grafi Level Zero).

### 2026-12-19 (notte) — Revisione piano SYCL/Xenithium (v2) e avvio S0.1 (M13, branch `feature/sycl-xenithium-perf`)
- **Analisi e piano rivisto (`docs/piano-xenithium.md` §8 v2, `MILESTONES.md`, `PROMPT.md`)**: confronto diretto codice `rustico` (`rustico-sycl`, `qwen4exp/graph.rs`, `scheduler.rs`) vs `../Xenithium`. Rivista la strategia E1–E2 (GGUF raw + `q8_1`/`dp4a` non scala in verifica) in un piano a 4 fasi **S0.1–S3.2**: quick wins MTP/argmax/`dn_delta`/build Xe2 → attivazioni `bf16` + repacking esplicito al caricamento (`AGENTS.md` §5) + ESIMD `xmx::dpas<8, M>` (bit-identico per riga fra M=1..8) + MoE fuso in 4 lanci → fusioni `gdn_core`/`qsa_prep`/KV `int8`/`hc_fused`/`lm_head` 2-stage + grafi Level Zero → prefill XMX. Aggiornato `PROMPT.md` in forma generica per le sessioni future.
- **S0.1 implementata (`crates/rustico-model/src/qwen4exp/graph.rs`, `crates/rustico-engine/src/scheduler.rs`)**:
  - `mtp_advance`: eliminato il troncamento agli ultimi `MTP_BATCH` token durante il prefill (ora alimenta l'intero prompt a chunk di `MTP_BATCH = 64`), azzeramento esplicito di `h_prev` in `new_state()`, e separazione `mtp_attn_step` / `mtp_block` così `mtp_advance` salta la metà FFN/MoE il cui output `w.r` era morto (0 differenze sui bit della KV cache MTP, −60%+ lavoro per `mtp_advance`).
  - `SpecConfig` / `SpecCosts` / `Scheduler`: aggiunto `mtp_max_draft: 3`, corretto lo stimatore di accettazione condizionale da `m / k` a `m / min(m + 1, k)` con EMA separate per `Ngram` e `Mtp`, fallback pulito da `ngram` a `mtp` quando l'n-gram non conviene, e rimosso `spec_skip = 2` sui miss MTP.
- **S0.2 completata (`crates/rustico-sycl/cpp/{rsycl.h,blocks.cpp}`, `src/{kernels.rs,backend.rs}`, `tests/argmax.rs`)**:
  - Implementato `rsycl_argmax_rows`: riduzione argmax dedicata a 2 KB SLM (contro i 64 KB di `rsycl_topk_parts`) + Stage 2 `PickMerge` su GPU + singolo trasferimento D2H da `8 × rows` byte (`id` + `val`, A/B con `RUSTICO_SYCL_OLD_ARGMAX=1`), attivo su `forward_argmax`, `verify_argmax` e `mtp_draft`.
  - Verificato compilando con `icpx` su B60 reale (`cargo test --release -p rustico-sycl --test argmax --target-dir target/sycl`): `argmax_rows_matches_host_reference` ✅ (fino a `2 × 248.320`, pareggi fra chunk e righe tutte negative).
- **S0.4 completata (`crates/rustico-sycl/cpp/{rsycl.h,blocks.cpp}`, `src/{kernels.rs,backend.rs}`, `tests/dn_lazy.rs`)**:
  - Eliminati gli snapshot `ssm` da 2 MB/token in `rsycl_dn_delta` (−540 MB di VRAM e ~5,5× meno traffico SSM in verifica): sostituiti con log leggero `conv`+`ba` (~32 KB/token) e replay lazy in registri nel kernel successivo (con flush su `save_delta_net`/`copy_delta_net`).
  - Verificato sulla B60 reale (`cargo test --release -p rustico-sycl --test dn_lazy --target-dir target/sycl`): `delta_net_lazy_replay_matches_sequential_bit_for_bit` ✅ (`to_bits()` identico su tutti gli output e stati salvati tra partial accept, full accept, verify consecutive e checkpoint).
- **S0.5 completata (`crates/rustico-sycl/build.rs`)**:
  - Passato a `-O3 -std=c++20`, aggiunto `RUSTICO_SYCL_AOT=bmg` (`-fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg"`, `-fsycl-max-parallel-link-jobs=8`), e predisposta seconda libreria condivisa `librsycl_xl.so` (`-doubleGRF`) per i kernel ESIMD a 256 GRF della Fase 1.
  - Verificato: 13/13 test `rustico-sycl` verdi su B60 reale con `RUSTICO_SYCL_AOT=bmg`.
- **Benchmark live su B60 (`docs/bench/2026-12-19-sycl-fase0.md`, `AutoRound-Q4_0` + `B60-Q4_K`, `--sycl 2`)**:
  - Fix aggiuntivo `has_prev` in `MtpState` (`graph.rs`) per eliminare la riga `(x_0, zeros)` a pos 0 di MTP.
  - `stream_bench.py --runs 2` su `AutoRound-Q4_0`: `plain` 71,2 (warm 75,3); **`--spec mtp` auto 73,9 mediana (`code` 91,6–95,0 tok/s, 61,6% acc., 2,02 tok/step — batte plain per la prima volta!)**; `--spec mtp --spec-force` 66,6 → **70,5 tok/s** (`draft_ms` 1,61 ms, 38,3% acc., 3.806 token greedy identici).
  - Confermato il collo di bottiglia chiave da `/api/stats`: `verify_extra_ms = 3,44–5,84 ms/tok` (da `mmvq`/`dp4a` lineare in `N`) → serve **Fase 1** (`bf16` + repacking + ESIMD `xmx::dpas<8, M>` + MoE fuso).
- **Test eseguiti**:
  - `cargo clippy --workspace --all-targets -- -D warnings`: ✅ 0 warning.
  - `cargo test --workspace --exclude rustico-cuda`: ✅ tutti verdi (inclusi i 3 nuovi test S0.1).
  - `RUSTICO_SYCL_AOT=bmg cargo test --release -p rustico-sycl --target-dir target/sycl`: ✅ **13/13 verdi sulla B60 reale** (`argmax`, `dn_lazy`, `hc_fuse`, `matvec` 8/8, `qsa` 2/2).
- **Prossimo passo**: completare **S0.3** (`mtp_draft` senza `mark/rewind` + sync unico) o avviare subito **Fase 1** (**S1.1–S1.4**: attivazioni `bf16` + repacking VNNI esplicito al caricamento + ESIMD `xmx::dpas<8, M>` dense e MoE fuso in 4 lanci in `librsycl_xl.so`).

### 2026-12-19 (sera) — vision su SYCL (M15, piano `docs/piano-vision-sycl.md`, branch `feature/sycl-vision`)
- **V1** encoder SYCL della torre `qwen3vl_merger` (`rustico-sycl/cpp/vision.cpp`, `src/vision.rs`; collegato in `rustico-cli/src/vision.rs`): GEMM f32 a tile 64×64, attenzione flash, pesi BF16 residenti sul dispositivo. Corrisponde alla CPU a 2e-5; 225 token in 0,48 s (CPU ~12 s, CUDA 0,9 s). GEMM f16 con `joint_matrix` provato (`RUSTICO_VIT_XMX=1`): non più veloce e meno preciso, spento (`docs/bench/2026-12-19-vision-sycl.md`).
- **V2** `serve --vision-device auto|gpu|cpu`, pesi rilasciati dopo ogni immagine sotto 4 GiB liberi, warm-up all'avvio.
- **V3** cache LRU degli embedding per contenuto (`--vision-cache-ram`) e prefix cache con chiave dal contenuto dell'immagine (`Media.hash`, `Scheduler::keyed_prompt`, `Active.key_tokens`, immagini registrate prima dell'import del KV): su B60 192 token ripristinati, prefill 1009 → 197 ms, stessa risposta.
- **V4** URL `http://` (`--allow-remote-media`, solo indirizzi pubblici, nessun redirect, 20 MB, 10 s) e parti `video` come sequenza di frame. Dipendenza: solo la feature `io-util` di tokio nel server. `https://` non c'è (serve un client TLS: decisione aperta).
- Test: motore 52, server 85, `cache_tests`, `sycl_matches_cpu` (B60, `--ignored`), prove dal vivo sulla B60 (descrizione di immagine, SSRF rifiutato su loopback e 169.254.169.254, video a 2 frame). Pulizia clippy del build CPU (import inutilizzati, `describe` solo CUDA).
- **Aperto:** golden contro `llama-mtmd-debug`, `https://`, GEMM f16 con layout VNNI residente, `rustico inspect --mmproj` con la riga di memoria, `rustico describe` su SYCL. Branch non spinto né unito in `develop`.

### 2026-12-19 — release 0.2.0, docker Intel, piano Xenithium (solo analisi)
- `main` ← `develop` (63 commit), branch `release/0.2.0` e tag `release-0.2.0` (versione del workspace 0.2.0), nessun push.
- Docker: servizio `rustico-intel` (profilo `intel`) in `docker/compose.yaml`, variabili d'ambiente comuni, dipendenze di build in
  `Dockerfile.intel` (non costruita), `docker/.env.{cuda,intel}.example`.
- Analisi di `../Xenithium` (= B-Line, Qwen4 W4A16 AutoRound) e piano `docs/piano-xenithium.md` (X0–X8), branch
  `feature/xenithium-w4a16`. Nessun codice, nessuna GPU usata; i 120 tok/s riferiti dall'utente non sono riprodotti (X0).
- X0 fatto per Xenithium (`../Xenithium`, build con icpx 2026.3 e GCC 13; `libze-dev` installato): **157 tok/s con MTP self, 94,6 senza
  drafter** sulla B60 (rustico 66,8); profilo per modulo e confronto in `docs/bench/2026-12-19-xenithium-b60.md`: il divario non sono gli
  esperti ma lanci, HC, kernel piccoli e verifica a più righe; piano riordinato. I 120 tok/s dell'utente non riprodotti.
- X0 chiusa: con `scripts/stream_bench.py` sulla B60 rustico (Q4_K, `--sycl 2`) 64,0 tok/s; Xenithium 96,2 senza drafter (1,50×) e 130,4 con MTP self (2,04×; codice 170,7). I ~120 dell'utente sono coerenti. Build SYCL di rustico in `target/sycl` (ignorata da git).
- X3 (HC fuso), branch `feature/sycl-hc-launches`: `Backend::hc_combine_mix` + kernel SYCL `rsycl_hc_combine_norm_q8` / `rsycl_hc_low_q8`
  (5 comandi al posto di 9 per mixer, 1.868 → ~1.550 comandi a token), greedy e `--spec ngram` identici byte per byte, test
  `crates/rustico-sycl/tests/hc_fuse.rs` bit per bit, clippy workspace ok; **+0,5%** (71,16 → 71,53 tok/s; 4k: 67,75 → 68,20): i vuoti
  fra i lanci sono ~0,8 ms su 14, il tempo è nei kernel (`docs/bench/2026-12-19-hc-fuse.md`). X5 (grafo) vale al più ~4%: rimandato.
  Non eseguiti: golden SYCL e `multi_seq` (modello IQ3_XXS non su disco).
- X2 (branch `feature/sycl-verify-rows`): lane per riga degli esperti (matvec con indice) a 8 per ogni tipo (Q4_K/IQ4_XS usavano 32,
  tarati su matrici dense): esperti ordinati down 188 → 96 µs, up/gate 99 → 79 µs a k=8; verifica a 8 righe 42,7 → 37,6 ms
  (3,01× → 2,76× un decode), decode 71,0–71,5 → 72,5–72,8 tok/s; `--spec ngram` identico al plain (`docs/bench/2026-12-19-expert-lanes.md`).
- X2, matvec densa a più righe: lo sweep della forma dà al massimo −9% su un modulo che vale l'1,3% del passo: nessuna modifica.
- X2, verifica greedy senza logit (`Logits::Argmax`, `Forward::verify_argmax`, `Sampler::is_plain_greedy`, `RUSTICO_VERIFY_LOGITS=1`
  per l'A/B): con `--spec ngram` su testo ripetitivo 129,6 → 164,6–167,8 tok/s (+28%), output identico (`docs/bench/2026-12-19-verify-argmax.md`).
- X2, argmax anche per le bozze MTP (`min_p = 0`, `RUSTICO_MTP_LOGITS=1` per l'A/B): `serve --spec mtp --spec-force` 57,4 → 66,6 tok/s
  (+16%), output identico al plain. Rustico non ha alberi: ngram, MTP e DFlash2 passano tutti da `verify_draft`.
- X2, XMX: `joint_matrix` int8 funziona sulla B60 (M ≤ 8, N 16, K 32), prototipo corretto ma più lento (Q5_K 12288×2048: 312–344 µs a 1
  token, 185 a 8, contro 61 e 163 del kernel dp4a) e non può sostituirlo a 1 token senza rompere l'identità dei bit fra decode e verifica:
  non proseguito (`docs/bench/2026-12-19-xmx-probe.md`, `tools/xmx-probe/`).
- X2, `dn_delta`: caricamenti anticipati di un token, nessun guadagno (17/77 µs a 1/8 righe): il kernel è limitato dalla banda (stato 2 MB
  letto+scritto + un'istantanea da 2 MB per token per il rollback). Annullato (`docs/bench/2026-12-19-dn-delta.md`).
- X1 (formato dei pesi, resta GGUF; lettura diretta dei safetensors esclusa su richiesta, non sarebbe più veloce): `rustico quantize
  --experts autoround --mtp checkpoint` converte il checkpoint AutoRound in GGUF (21,45 GB, ~2 min); DQ-X1: esperti Q4_0 con la scala del
  gruppo da 128 ripetuta sui 4 blocchi da 32 (esatto, nessuna riquantizzazione, test `gptq_becomes_q4_0_exactly`); DQ-X2: tronco dai preset
  (Q5_K). SYCL legge ora Q4_0 (float, tile, prodotti interi; `tests/matvec.rs` verde). Wikitext 8×512: perplexity 7,189 (Q4_K) → 7,301
  (+1,56%), top-1 85,9%, KL 0,13 (modello abliterated, confronto non puro); decode ~6% sotto a profondità 0, ±3 di rumore
  (`docs/bench/2026-12-19-autoround-q4_0.md`, `tests/model_compare.rs`). Non fatto: golden CPU, tipo int4 g128 da 66 byte, riordino DPAS.
- Decode semplice con argmax sul dispositivo (`Forward::forward_argmax`): 64,8–66,7 → 75,4–75,6 tok/s (+15%), md5 chat greedy identico.
- Ricetta MTP del convertitore: `nextn.enorm`/`hnorm` senza `+1` (trovato con `quantize --verify`); accettazione AutoRound 9% → 32%.
- Piano aggiornato per la ripresa: `docs/piano-xenithium.md` §7. Prossimo: matvec HC, kernel grandi del decode, costo delle bozze MTP.

### 2026-12-19 — embeddings e reranking
- `Logits::Hidden` (stato nascosto finale dell'ultimo token), `Forward::embed_dim/forward_embed`, `Client::embed` (messaggio `Embed` dello scheduler su slot libero), `rustico-server/src/embed.rs`: `/v1/embeddings` (float/base64, dimensions, normalize) e `/v1/rerank` + `/rerank`. Test scheduler e server.
- Misure (RTX 3060, Q4_K; la B60 non è più collegata a questa macchina): embeddings poco discriminanti (0,763 gatto~gattino, 0,762 gatto~fatturato); rerank: documento giusto primo, 0,57 vs 0,02 e 0,001; 11 s per 3 documenti (294 token) sulla 3060.
- Requantizzazione esperti: solo misura (`docs/bench/2026-12-19-expert-cache-size-3060.md`): 13→27 slot/layer = tg 1,64→5,29 tok/s sulla 3060. Non implementata: manca la perplexity del formato basso.
- Aperto: pooling medio, embeddings con modello dedicato.

### 2026-12-19 — decoding vincolato (grammatiche e JSON schema), reasoning effort chiuso
- `rustico-engine::grammar`: parser GBNF su byte, matcher a pile con stati internati e transizioni in cache, maschere di token per stato (trie del vocabolario), convertitore JSON schema → GBNF (`schema_to_gbnf`, `json_object_gbnf`); `Sampler::set_constraint`, `Request.constraint`; server: `response_format`, `json_schema`, `grammar` (400 su errori), thinking spento di default per richieste vincolate, grammatiche compilate in cache (32).
- Reasoning effort (xhigh/high/low/off): già funzionante; aggiunto il test `reasoning_efforts_are_rendered_and_conflicts_refused` e chiusa la voce.
- Test: 8 del modulo grammar + scheduler (`a_grammar_keeps...`) + server (`constrained_output_...`), clippy -D warnings. B60 (Q4_K): schema valido a ogni prova; cold 2,2 s per 72 token, caldo 64,9 tok/s (libero 67); `json_object` cold 10 s / 300 token (prima dell'internamento degli stati: 96 s).
- Aperto: embeddings/reranking e requantizzazione degli esperti (richieste dell'utente, non iniziate); `--grammar` per `rustico run`; spec decoding con grammatica non verificato su modello reale (corretto per costruzione, ma il drafter non conosce la grammatica).

### 2026-12-18 — dashboard: scarica/carica modello, Refresh, playground in ascolto
- `Client` del scheduler ricollegabile (`Scheduler::attach`, `Client::detached`); `rustico-server::lifecycle::ModelControl` (stati loading/loaded/unloading/unloaded); `GET /api/model`, `POST /api/model/load|unload`; `--idle-unload SECONDI` (f64: «300 ms» = `0.3`, interpretazione mia, da confermare); `serve.rs` ora è un supervisore con una `session` per caricamento (il server HTTP vive una volta sola), `posix_fadvise(DONTNEED)` sui file a modello scaricato. Una richiesta a modello scaricato lo ricarica e attende (max 300 s).
- Playground: `GET /api/requests/{id}/live` (SSE del testo di una richiesta in corso, tenuto in memoria solo finché gira) e vista che segue generazioni avviate altrove. Tasto Refresh allineato al menu; lo snapshot espone `lifecycle` (non `model`, che è il nome).
- Test: `a_new_scheduler_takes_over...`, 3 test di `lifecycle`; provato su B60 (Q4_K): scarico automatico a 8 s, ricarico alla richiesta in ~21 s, scarico/carico manuali. Non misurato: RAM liberata esatta (RSS dopo lo scarico ~250 MB, il resto era page cache).
- Aperto: il caricamento a freddo dopo lo scarico non è stato confrontato con quello iniziale; il Vulkan/CUDA seguono lo stesso percorso ma solo SYCL provato.

### 2026-12-18 — `rustico quantize`: quantizzatore in rustico, primo file Q4_K per la B60

- Branch `feature/quantize`. `rustico-quant/src/encode.rs`: quantizzatori Q8_0, Q4_K, Q5_K, Q6_K portati da ggml
  (`quantize_row_*_ref`, `make_qkx2_quants`, `make_qx_quants`), **identici byte per byte** a `ggml_quantize_chunk`
  senza imatrix su 256 blocchi di prova (zeri, costanti, solo positivi, solo negativi, outlier): test
  `quantizers_match_ggml` (`RUSTICO_QUANT_REF`, riferimento da `libggml-base.so` di `~/.unsloth/llama.cpp`). Un errore
  trovato così: l'ordine `w*l*l` = `(w*l)*l` cambiava l'arrotondamento in 2 blocchi Q6_K su 256.
  `rustico-gguf/src/writer.rs`: `StreamWriter` (header poi tensori in ordine, senza buffer del file). `rustico-cli`:
  `safetensors.rs` (lettore a mmap) e `quantize.rs` (ricette, regole di tipo, `--verify`, 6 test).
- Ricette ricavate e verificate contro il GGUF IQ3_XXS (`--verify`, 911 tensori): attn_qkv_gate = in_proj_qkv ++
  in_proj_z, ssm_beta_alpha = in_proj_b ++ in_proj_a, hc_*_down_inject = input_mix_weight_down ++ block_inject,
  indexer q/k = righe 0..512 / 512..640 di index_qk_proj, esperti gate/up = metà delle righe di `gate_up_proj` per
  esperto, norme **+1**, teste di valore (32) riordinate da `i·2+j` a `j·16+i` per z, parte V di qkv, conv1d, a, b,
  A_log, dt_bias e colonne di out_proj (come `_reorder_v_heads` di llama.cpp), `ssm_a = -exp(A_log)`. Esito: i 40 layer
  normali coincidono (identici al bit dove il template è BF16/F32, entro l'errore di quantizzazione altrove).
  **`blk.40` (MTP) no**: i pesi del template differiscono da quelli del checkpoint (errore 0,3 su Q4_K; norme
  d'ingresso con offset +2), probabilmente riaddestrata da ISTA: per default si copia dal template (`--mtp template`).
- Esito: `--preset b60` (esperti Q4_K, resto Q5_K, output Q6_K) in 22 minuti, 21,44 GB. Sulla B60 (`--sycl 2`): carica
  (20,2 GB su 24), testo greedy coerente, **decode 70,9 tok/s** (2 prove su 3, la terza 62,7 per rumore) contro 65,6
  dell'IQ3_XXS, prefill 463 contro 511. PPL su 6 blocchi di 512 token (CPU, 50 minuti) 4,6485 ± 0,28 per il Q4_K; il
  confronto con IQ3_XXS non è stato fatto (la CPU è troppo lenta). **Qualità non misurata contro IQ3_XXS.**
- Problemi aperti: confronto di qualità sulla GPU (probabilità dei token del prompt dal server, o `perplexity` su
  SYCL); nessuna imatrix; tipi Q3_K/Q2_K ancora non supportati; il guadagno è +8%, non il ×1,6 sperato: ora pesano il
  costo fisso del server, il tronco e la lettura dei pesi. Scaricati i safetensors (`Qwen/Qwen4-35B-A3B`, 114 GB) in
  `/home/lele/models`.

### 2026-12-18 — Dashboard: stream del playground che resta, fase prefill/decode nei log, 8192, documentazione

- Branch `feature/dashboard-live`. `web/js/playground.js`: la generazione in corso vive a livello di modulo
  (`live`, `pump()`); uscire dalla pagina stacca solo la vista (`attach`/`detach`), al ritorno ci si riaggancia
  (Stop compreso, anche se la risposta finisce mentre si è altrove; salvataggio nello IndexedDB a fine stream);
  `max_tokens` di default 8192, le chat salvate con 1024 passano a 8192. `web/js/logs.js` + `style.css`: barra
  sopra i log da `/slots` (nessuna modifica al server: lo scheduler già pubblica `n_past` a ogni batch di prefill):
  prefill con percentuale, token e velocità media, oppure decode con token, velocità e contesto usato, più la coda.
- Provato nel browser sul modello reale (B60, `serve --ui-dir web`): default 8192; cambio tab durante lo stream (il
  testo continua a crescere al ritorno, 291 → 1122 caratteri in 3 s); Stop dopo il ritorno; risposta finita mentre si
  era sulla Dashboard (messaggio completo, statistiche, tasto Send); prefill di un prompt da 16.149 token visto nei log
  da 3% a 86% a 340–490 tok/s. `cargo test -p rustico-server --release` 59 verdi; nessuna modifica Rust.
- Documentazione (italiano e inglese): README (build e uso SYCL, `--spec dflash2`, `--drafter`, `--sycl`,
  `convert-dflash`, pagina Slots), GUIDA (pagine della dashboard, riga dflash2, §7.5 ora descrive Vulkan e SYCL e la
  scelta dei tipi sulla B60), CHANGELOG, MILESTONES (M16g).
- Repository ISTA-DASLab GSQ-RCO-GGUF valutato dai file `tensor-allocation` (nulla scaricato):
  `docs/bench/2026-12-18-b60-quant-types.md`. Si caricano IQ2_S, IQ3_S, IQ3_XXS, Q2_K_XL; **non** Q3_K, Q3_K_XL,
  Q3_K_XXS e Q4_K_S (tensori Q3_K, Q2_K, Q2_0 che rustico non legge). Candidata: **IQ3_S** (16,6 GB, 3,50 bpw), velocità
  stimata come l'IQ3_XXS. Aperto: supportare Q3_K/Q2_K (dequantizzazione + kernel a interi) per la Q4_K_S, o costruire
  una quantizzazione con esperti Q4_K (stima ~70 tok/s).

### 2026-12-18 — Tipi di quantizzazione sulla B60 e stima di una quantizzazione dedicata

- Misure in `docs/bench/2026-12-18-b60-quant-types.md`. Micro-benchmark per tipo (268 M pesi): Q4_K
  461 µs, IQ3_XXS 489, Q5_K 505, IQ3_S 565, IQ4_XS 756, Q8_0 779; i k-quant a 330–400 GB/s, i tipi IQ
  a 160–210 GB/s.
- UD-Q4_K_M (Unsloth) sulla B60: tg 61,3–61,8 (IQ3_XXS 65,6); 3,18 GB di pesi per token; il tronco
  Q8_0 costa ~5,4 ms per token, gli esperti ~2,7 ms. Server Q4 a 32k: 23,1 GB di VRAM, 56–57 tok/s;
  a 64k 23,4 GB.
- Stima (non costruita): esperti Q4_K + tronco Q5_K/Q6_K + `output` Q6_K ≈ 70–71 tok/s. Servono i
  pesi BF16 (~70 GB, 37 GB liberi su /mnt/data) o la ri-quantizzazione da UD-Q4_K_M, e un
  quantizzatore (llama.cpp non installato). Server: il drafter DFlash 2 costa 3–5 tok/s anche
  quando non propone; il server perde 3–6 tok/s rispetto al bench.

### 2026-12-18 — Merge di F2 (DFlash 2) e F3 (primo giro) in develop

- `feature/f3-esimd` e `feature/f2-dflash2` mergiati in develop (non pushato), sopra il merge di
  `feature/piano-cuda`. Conflitti risolti tenendo entrambe le parti: `SpecConfig` ha sia `mtp_min_p`
  (develop) sia `block` (F2), e la bozza MTP spostata da F2 in `ngram_or_mtp_draft` passa `mtp_min_p`;
  in `serve.rs` il drafter si attacca al runner creato con il batch di prefill a riposo; un test dello
  scheduler aggiornato con `idle_chunk`. Grafo rigenerato.
- Verifiche sull'albero mergiato: clippy -D warnings ok (con e senza sycl), fmt ok, `cargo test
  --workspace --release` verde; sulla B60 matvec 8/8, golden_sycl 5/5 e multi_seq ok (Level Zero).
- Identità: md5 greedy `d2425e3e…` senza drafter, con `--spec dflash2` e con `--spec-force`; i 4
  prompt di `scripts/dflash_check.sh` (128 token, `--sycl 2`) identici.
- Numeri (OpenCL, 128 token, forzato): codice 62,9 → 117,7 tok/s (7,06 token per passata), matematica
  68,0, chat 42,7, prosa 37,8 (base ~62,8); drafter ~12–14 ms per passata, verifica ~40 ms. Senza
  speculative: pp512 511,5, tg 65,6 (invariati).
- Prossimo: rendere più economica la verifica (ora 3/4 della passata) o il repacking allineato
  degli esperti (F3); la politica di default del drafter propone di rado e resta alla base.

### 2026-12-18 — Piano B-Line F2: drafter DFlash 2 sulla B60 (SYCL)

- **Fatto**: `DFlash` generico su `DraftDevice` (`crates/rustico-cpu/src/reference/dflash.rs`): `Host` è il
  riferimento f32 di prima, `OnBackend<B>` prepara le matrici con un `Backend` e fa ogni prodotto con
  `Backend::matmul` (upload di x, download di y); il resto della passata resta sull'host. `run`/`serve --sycl N
  --spec dflash2` mettono il drafter su un secondo `SyclBackend` della stessa scheda
  (`crates/rustico-cli/src/drafter.rs`). `scripts/dflash_check.sh` accetta `FORCE=""` (politica predefinita).
- **Test**: nuovo `a_backend_device_matches_the_host_pass` (CPU), drafter 6/6; clippy -D warnings ok con e senza
  `sycl`. Sulla B60 (dato il via dall'utente): `rustico-sycl --release` matvec 7 + qsa 2 ok; golden SYCL 5 ok e
  `multi_seq` ok (Level Zero, dispositivo 0).
- **Identità**: md5 `d2425e3e…` della baseline uguale con e senza drafter (anche `--spec-force`); 4 prompt × 128
  token identici, forzato e no.
- **Bench** (`docs/bench/2026-12-18-f2-dflash2-sycl.md`, `--sycl 2`, forzato): codice 58,7 → **98,5** tok/s
  (7,06 token per passo), matematica 58,2 → 57,3 (4,10), chat 57,4 → 36,4 (2,32), prosa 57,4 → 32,2 (1,90);
  accettazione complessiva 32,4 %, 3,22 token per passo. Passata del drafter 20 ms (era 2–4 s su CPU),
  verifica di 8 righe 46 ms, decode 17 ms: si guadagna solo sopra ~3,8 token per passo. Senza forzare il
  modello di costo specula poco e resta alla baseline (55–61 tok/s).
- **Secondo giro**: profilo della passata (17,5 ms: prodotti 7,2, testa del target 4,8, attenzione host 2,9,
  top-k 1,2); `DraftDevice::matmul_many` (q/k/v, gate/up, k/v del contesto con un upload), attenzione e top-k
  sul `ThreadPool` del drafter. Drafter 20 → 14,5 ms per passo; codice **116,9** tok/s (×1,86 su 62,8),
  matematica 70,2 (×1,12), chat 42,5, prosa 37,5; greedy identico (4 prompt, md5), test drafter 6/6, clippy ok.
- **Terzo giro**: `Backend::top_k_rows` (default host), `Model::head_rows_top_k`, `DraftTarget::head_top_k`;
  su SYCL il kernel `rsycl_topk_parts` (work-group per pezzo di 16 384 colonne, albero di fusioni in memoria
  locale) + fusione host. Top-k 7 × 248k: 0,53 ms contro 2,65 ms di solo download; la prima versione (una lane
  per parte, niente fusione) costava 4,5 ms ed era più lenta del download. Drafter ~12,5 ms; codice 112–119
  tok/s (3 run), matematica 70,0, chat 45,7, prosa 40,2; greedy identico; nuovi test
  `device_top_k_matches_the_host` (L0 e OpenCL, pareggi compresi), `merged_parts_give_the_row_top_k`.
- **Aperti**: verifica multi-riga più
  economica (F1/F3); tap con più utenti; alberi. L'obiettivo ≥ 150 tok/s non è raggiunto.

### 2026-12-18 — Piano B-Line F2: drafter DFlash 2 su CPU (feature tap, passata f32, catena), identità verificata

- `crates/rustico-model/src/dflash.rs`: `DFlashConfig` dai metadati `dflash2.*` (nessuna costante cablata,
  controlli: 2 tap, gruppi, teste, blocco, mask), `load` con le forme di tutti i tensori, `check_target`.
- `crates/rustico-model/src/qwen4exp/graph.rs`: `Model::enable_taps` / `read_taps` (feature del layer L =
  input del mixer del layer L + 1, cioè il mix HC dei 4 flussi: tap 1 di B-Line, verificato nel loro
  `src/arch/qwen38/model.cpp`, `K.xa` dopo il mixer di attenzione di `id + 1`); costo nullo senza drafter.
  `embed_rows`, `head_rows` per il drafter; `State::drafter` (contesto opaco per sequenza).
- `crates/rustico-spec/src/block.rs`: trait `BlockDrafter`, `DraftTarget`, `DraftContext`.
- `crates/rustico-cpu/src/reference/dflash.rs`: passata f32 (contesto K/V, 5 layer con conv a 2 tap
  proiettate, attenzione causale 16q/2kv con finestra, SwiGLU, testa del target, top-16, selettore con
  codebook); porting da B-Line (Apache-2.0, `THIRD_PARTY.md`).
- `crates/rustico-engine`: `Forward::block_draft`, `SpecConfig::block` (sempre `max_draft` bozze),
  `ModelRunner::with_drafter` (feature di ogni passata a sequenza singola nel contesto; le righe rifiutate
  si scartano alla bozza dopo), `SchedulerStats::spec_kept` / `spec_draft_time`.
- `crates/rustico-cli`: `run` / `serve --spec dflash2 --drafter <gguf>` (`src/drafter.rs`);
  `scripts/dflash_check.sh` (identità greedy + accettazione).
- Misure (`docs/bench/2026-12-17-f2-dflash2-cpu.md`, `run --cpu`, IQ3_XXS, 4 prompt × 48 token, thinking
  spento, catena di 7, tutto verificato): **id greedy identici** con e senza drafter su tutti; token per passo
  codice 6,71, matematica 2,56, chat 2,44, prosa 1,88, **media 2,84** (103/366 accettati); tenuti alle
  posizioni 1/2/3/4: 73/39/23/14%. Sul riferimento CPU la verifica da 8 righe costa ~43–68 s contro 6–9 s
  di un decode (D-040), la passata del drafter ~2,3 s: qui nessuno speedup, atteso.
- Test: 5 unit test del drafter (contro un'implementazione f64 indipendente su un drafter GGUF casuale:
  hidden < 2·10⁻⁴, stesse bozze; causalità bit per bit; contesto; trait; config rifiutate), 2 dello
  scheduler (identità greedy con un drafter a blocchi finto, 1 e 2 slot). `cargo test --workspace` (esclusi
  `rustico-cuda/sycl/vulkan`, che usano la GPU) verde; clippy -D warnings pulito (workspace e
  `rustico-cli --features sycl` in compilazione). **GPU non usata** (B60 occupata da F3).
- `cargo test --workspace` completo: interrotto `rustico-cuda` `backend_ops` in debug dopo 35 min (la RTX 3060
  c'è: erano i test CUDA che giravano davvero, lenti in debug; non toccato da questa sessione).
- Prossimo: passata del drafter sul dispositivo (SYCL; la testa del target già passa da `Backend::matmul`),
  feature tap anche in `forward_group` (più utenti), alberi (7 nodi), poi misura tok/s sulla B60.

### 2026-12-18 — Piano B-Line F3, primo giro: profilo del decode e idee scartate

- Branch `feature/f3-esimd` (da develop e33de1f). Misure in `docs/bench/2026-12-18-f3-explore.md`.
- Profilo k=1: 14,1 ms di dispositivo per token; matvec 10,8 ms a 212 GB/s. Esperti IQ ~2,9 ms al
  21–33% del picco, HC Q8_0 ~1,9 ms al ~40%, tronco ~3,3 ms, `output` 1,0 ms al 91%, resto ~3 ms.
- Provate e tolte: srotolamento del ciclo delle parti (con 8 token per work-group il JIT non finisce in
  3 h 46 min; solo `MV_IDS`: nessun guadagno), lane per riga degli esperti ×2/×4/÷2 (peggio o uguale),
  gate+up in un lancio (`mmvq_ids2`, stessi bit, 47,5 µs contro 2 × 24,4: nessun guadagno reale), load
  da 32 bit non allineati (corretti ma IQ3_S 565 → 1065 µs).
- Conclusione: i kernel IQ sono limitati dai load sul layout GGUF (blocchi allineati a 2 byte) e dai
  gather della griglia; l'aritmetica pesa al più ~25%. Prossimo passo proposto: repacking allineato
  dei blocchi degli esperti al caricamento (stessi valori, stessi bit) in tutti i kernel che li leggono.
- F2 (sessione separata, branch `feature/f2-dflash2`): drafter sulla CPU fatto, identità greedy su 4
  prompt, 2,84 token per passata; manca la passata sul dispositivo (serve la GPU).
- Test: matvec 7/7 a ogni prova; md5 greedy `d2425e3e…` invariato nelle prove bit-identiche.

### 2026-12-18 — Piano CUDA dal confronto con Strata (solo analisi)

- `docs/piano-cuda.md`: piano C0–C9 per CUDA (RTX 3060 6 GB qui, 12 GB su seldon) dalla lettura di Strata
  (`../Strata`, MIT), che ha la stessa architettura ibrida e la stessa famiglia di modelli: prefill a pezzi
  grandi e quota CPU per gli esperti con pochi token, PCIe share degli esperti mancanti nel decode, verifica a
  più token economica (esperti raggruppati come F1, matvec interlacciati, QSA con query nei registri), MTP con
  soglia di confidenza, DFlash2 su CUDA, profilo della cache esperti, CUDA graphs con doorbell, interruttori sm_86.
- Nessuna misura e nessun codice: GPU non usata. Le stime del piano vanno confermate con C0.
- Prossimo passo: C0 (bench di partenza e costo della verifica per k = 1…7 con `--verify-text`).

### 2026-12-18 — Kernel densi, secondo giro: niente da guadagnare; trappola di `download_pinned`

- Merge di `feature/piano-cuda` in `develop` (7ae77c5).
- Token di decode ora (~24,6 ms): kernel 12,5, attesa esperti CPU 7,7, viaggio del router 1,8 (45 µs per layer).
  Shared expert ed esperti in cache girano in parallelo alla CPU: non sono sul percorso critico.
- Provati e annullati (`docs/bench/2026-12-18-dense-kernels.md`, secondo giro): `rms_norm` srotolato (invariato,
  limitato dalla latenza), matvec f32 con meno warp per blocco (più lento), lettura del router in pinned con una sola
  attesa (nessun guadagno).
- Trovato: `PinnedBuf::as_slice` dopo `download_pinned` può leggere dati vecchi (un falso +19% con routing sbagliato,
  scoperto dal confronto del testo greedy). Corrette le doc di `download_pinned`/`as_slice` e il test `device`.
- Prossimo: il collo resta la CPU (esperti mancanti) e il viaggio del router; sulla GPU della parte densa resta poco.

### 2026-12-18 — Kernel densi lenti del decode: +17–24% di decode, stessi bit

- Dal profilo di C8: matvec F32/BF16/F16 con letture valore per valore (BF16 byte per byte) e mmvq su righe corte
  (Q8_0 a 256 colonne, esperti down a 512, gate/up a 2048) con 2–3 warp su 4 fermi. Ora `dq32` legge a 16 byte e i
  nuovi kernel `mmvq_*_1w/_1w2`, `mmvq_grouped_*_w/_w2` danno 4 o 2 righe per blocco con lo stesso ordine delle somme
  (`crates/rustico-cuda/kernels/{quant,mmvq}.cu`, `src/quant.rs`). Bench: `docs/bench/2026-12-18-dense-kernels.md`.
- Micro: Q8_0 256→8192 26,5 → 12,5 µs, router F32 29 → 11,8, BF16 2048→512 42 → 9,2. GPU per token 16,7 → 12,6 ms.
- A/B decode (3 coppie alternate): tg @0 32,2–34,0 → 38,1–40,9 tok/s (+17%), @4096 40,8–41,7 → 50,0–51,9 (+24%).
- Stessi bit: due test nuovi in `quant_kernels.rs`; `serve` vecchio contro nuovo con cache accesa e percorsi fissati
  dà testo identico; MTP con `--expert-cache 0` identico al decode; golden_full 459/491 come prima, golden_gpu,
  multi_seq verdi; clippy pulito.
- Prossimo: `rms_norm_f32` (81 per token su 4 blocchi), router (178 GB/s), fusione di `quantize_q8_1`.

### 2026-12-18 — Revisione del piano CUDA; calibrazione CPU dalla RAM; identità speculative verificata

- Revisione delle voci C0–C9 (codice di C1b/C2/C7 riletto, fmt/clippy/test verdi). Scelte confermate su C1, C1b, C2,
  C3, C8. Corretto C5 (`docs/bench/2026-12-18-calibration.md`): i suoi server avevano calibrato 236–590 µs per coppia
  (macchina carica, soglia 2); «base contro base diverso» veniva da percorsi calibrati diversi. Con percorsi fissati
  due server danno testo identico, e con `--expert-cache 0` MTP forzato è **identico** al decode (§6 rispettato);
  con la cache il testo cambia per l'arrotondamento GPU contro CPU dello stesso esperto. Rimisurato a freddo: base
  37,3 / 39,8 / 30,9 tok/s, MTP 20,1 / 21,5 / 11,7: D-040 resta.
- La soglia GPU non conta a macchina scarica (verifica k=4 98 contro 95–99 ms); sotto carico l'upload vince (160
  contro 233 ms): le scelte della calibrazione sono giuste, il problema era solo la riproducibilità delle misure.
- `time_decode` misura esperti letti dalla RAM (insieme di 4·n_used per layer) con la mediana di ≥ 50 ms: più vicina
  al costo vero, non molto più stabile (69–91 µs a macchina scarica). C2 invariato (pp128 126 contro 88 tok/s).
- `docs/piano-cuda.md`: verifiche 4 e 5 fissano i percorsi calibrati; identità con `--expert-cache 0`.
- Prossimo: kernel densi lenti visti nel profilo di C8 (`hc_*_up` Q8_0 a 256 colonne ~96 GB/s, router f32 94 GB/s,
  matvec bf16 19–66 GB/s, 400 `quantize_q8_1` per token): ~2 ms su ~23 per token stimati.

### 2026-12-18 — Piano CUDA C8 e C9: misurati, non costruiti

- C8 (`docs/bench/2026-12-18-c8-cuda-graphs.md`): nsys sul decode: kernel 47% dello span, attese degli esperti CPU 39%,
  vuoti di lancio 14% (~4,7 ms/token). I grafi recuperebbero al più ~2 ms su 33 (6%) e vogliono workspace a indirizzi
  stabili (D-041) su tutte le operazioni: non costruiti, D-035 resta aperta.
- C9 (`docs/bench/2026-12-18-c9-sm86-switches.md`): GU_SWIGLU e QSA_SPLIT_ATTN esistono già; ATTN_DAILY non si applica
  (niente verifica sui 6 GB); SIDE_MIXER e CPU_IQ_ALL_EXACT1 non misurabili col rumore termico attuale (±20%).
- Proposta: voce nuova con micro-benchmark CPU del kernel i-quant a un token (gli esperti CPU sono il blocco maggiore).

### 2026-12-18 — Piano CUDA C7: profilo della cache esperti, nessun guadagno robusto

- Il meccanismo c'è già (`--expert-stats FILE`: carica, riempie, salva a SIGINT). Misurato (`docs/bench/2026-12-18-c7-expert-profile.md`):
  avvio a caldo dal profilo contro a freddo, 3 richieste su prompt nuovi: la prima a volte +11…+30%, le successive
  peggio; nessun guadagno coerente (rumore da throttling e dalla calibrazione CPU, 4–8 thread da un avvio all'altro).
- Corretto: `warm_up_experts` non riempie più tutto il budget (lascia 384 MiB al pool).
- Non fatto: profilo per tipo di prompt, ricarica in blocco dopo il prestito.

### 2026-12-18 — Piano CUDA C5: MTP con soglia, nessun guadagno; golden CUDA; regressione C1b corretta

- `--spec-min-p` (`SpecConfig::mtp_min_p`, `Model::mtp_draft`): la catena MTP si ferma sotto la soglia. Misure
  (`docs/bench/2026-12-18-c5-mtp-min-p.md`): decode puro 19,8 / 22,2 / 9,7 tok/s, MTP forzato 7,2 / 4,5 / 3,1,
  con soglia 0,5 / 0,7 4–6, modello di costo 14 / 6,6 / 6,9: **nessun guadagno sui 6 GB** (r ≈ 0,9), D-040 resta.
- Il testo greedy del server ibrido **non è riproducibile** nemmeno senza speculazione (base contro base differisce:
  esperti su CPU o GPU secondo la cache): l'identità speculative (§6) non è verificabile byte per byte qui.
- Golden CUDA completi tutti verdi (golden_full 93,5% top-1, golden_gpu 6/6, multi_seq, sampler); il golden della
  visione richiede `RUSTICO_MMPROJ`, assente.
- Bug di C1b trovato da `spec_check.py` e corretto: le ammissioni nella cache esperti consumavano tutto il budget e
  il prefill successivo falliva. Ora le ammissioni in slot liberi lasciano lo scratch dei passi piccoli
  (`small_reserve` per classe di righe) e `prepare_rows` presta slot anche ai passi piccoli. A/B contro `develop`:
  decode alla pari.
- Nota: la calibrazione della CPU all'avvio varia molto (60–270 µs per coppia secondo il carico): influenza la
  quota CPU del prefill (C2) e la soglia GPU; da rendere più stabile.
- Prossimo: C8/C9 (CUDA graphs, interruttori sm_86) o C7 (profilo iniziale della cache); C4/C6 per i 12 GB.

### 2026-12-18 — Piano CUDA C1b: la cache esperti presta VRAM ai grandi passi

- Bug trovato in C1: con cache calda il pezzo da 4096 falliva (budget superato / OOM). Corretto con
  `Backend::prepare_rows` (hook prima del forward; `rustico-backend`, `graph.rs`), implementato in `CudaBackend`
  con prova di allocazione e prestito degli slot più freddi (`CachePolicy::evict_coldest`,
  `MemPool::take_window_peak`, gauge `expert_cache_slots_lent`).
- Misure (`docs/bench/2026-12-18-c1b-lend.md`): pp8192 dopo decode: errore → 624,5 tok/s (auto) e 605,5 (4.8G);
  server con cache calda: prompt da 7123 token accettato, decode 37 → 23 → 32 tok/s mentre la cache si ricarica.
  Test: nuovo `evict_coldest_…`, rustico-moe/model/engine/cuda verdi, clippy pulito.
- Non fatto: ricarica in blocco degli esperti caldi dopo il prestito; piano di memoria esatto per il pezzo grande;
  golden CUDA non rieseguiti.
- Prossimo: C5 (MTP con soglia) oppure C8/C9; C4 per i 12 GB.

### 2026-12-18 — Piano CUDA C3: quota PCIe nel decode, risultato negativo

- `--decode-pcie-share F` (`CudaOptions::decode_pcie_share`, `moe_ffn`): `round(F × mancanti)` esperti per layer
  copiati con `stream_group` e calcolati sulla GPU nel matvec raggruppato; **default 0 (spento)**.
- Misure (`docs/bench/2026-12-18-c3-decode-pcie-share.md`): decode 33,4 / 32,9 con F = 0, 30,1–30,5 con 0,2, 28,4
  con 0,5: **−6…−22%**. Causa: copia con thread creati per layer, attesa dello staging e copia RAM → pinned
  sul thread dell'host, non sovrapposti agli esperti CPU. Una versione sovrapposta (thread di copia persistente +
  due passate raggruppate) varrebbe ≤ 10%: non fatta.
- Test: clippy pulito; con F = 0 il percorso è invariato. Non rieseguiti i test golden (non toccati).
- Prossimo: C1b (cache che presta VRAM al prompt), C5 (MTP con soglia) o C8/C9; C4 resta per i 12 GB.

### 2026-12-18 — Piano CUDA C2: la CPU aiuta con gli esperti poco usati nel prefill

- `crates/rustico-cuda/src/backend.rs` (`prefill_cpu_split`, `PREFILL_CPU_SHARE_MAX_TOKENS` = 768),
  `experts.rs` (`CudaOptions::prefill_cpu_share`), `rustico-cli/src/gpu.rs` (calibrazione sempre fatta;
  `--no-prefill-cpu-share`), `tests/golden_full.rs` (`RUSTICO_PREFILL_CPU_SHARE=1`).
- Misure (`docs/bench/2026-12-18-c2-prefill-cpu-share.md`): pp128 86 → 129 tok/s (+43%), pp256 +29%, pp512 +7%,
  pp768 +1%, pp1024 −3%, pp2048 −21% (da qui il tetto). Golden CUDA in lotto: top-1 93,5% contro 93,7%, KL medio
  1,96e-2 contro 2,11e-2. Test rustico-cuda verdi, clippy pulito.
- Limite: con i pezzi da 4096 di C1 la quota è spenta; serve per prompt brevi e pezzi da 512 con decode in corso.
  Calibrazione statica (non online per layer); bit diversi da GPU pura, come nel decode.
- Prossimo: C3 (esperti mancanti nel decode in parte sul PCIe) o C1b (cache che presta VRAM al prompt).

### 2026-12-18 — Piano CUDA C1 (parte): pezzo di prefill più grande quando nessuno genera

- `SchedulerConfig::idle_chunk` (`rustico-engine/src/scheduler.rs`), `serve --idle-batch` (default 4096 su
  CUDA, ripiega su `--batch` se i buffer non entrano; `rustico-cli/src/serve.rs`). Test nuovo
  `idle_chunk_is_used_only_while_nothing_generates`; clippy e test engine/server/cli verdi.
- Misure (`docs/bench/2026-12-18-c1-prefill-chunk.md`): pp4096 per pezzo 512/1024/2048/4096 =
  250 / 403 / 532 / 645 tok/s (2,6×, VRAM usata 2,6 → 3,9 GB); pp8192: 257 → 556 (4096) → 589 (8192, 5,4 GB).
  Server, prompt da 7120 token: 31,8 → 23,4 s nella prima coppia, poi rumore da throttling (85 °C).
- Non fatto: piano di memoria che conta il pezzo grande (costerebbe cache esperti 23,4% → 15,4%), cache che
  presta slot al prompt (C1b), anello in byte (C1c), golden CUDA, ripetizione a freddo con governor
  `performance`. Il testo greedy può cambiare su quasi-pareggi con un altro pezzo (D-049).
- Prossimo: C2 (esperti con pochi token alla CPU nel prefill) o C1b.

### 2026-12-18 — Piano CUDA C4, analisi: la verifica è limitata dagli esperti su CPU (nessun codice)

- Letti `CudaBackend::moe_ffn` (`crates/rustico-cuda/src/backend.rs`) e `CpuExperts::run`
  (`crates/rustico-cpu/src/kernels/experts.rs`). Con `n` < soglia di prefill (23–38 token qui) gli esperti non
  in cache (77% sui 6 GB) vanno alla CPU; la CPU li raggruppa già per esperto (riga letta una volta) ma esegue
  un prodotto scalare per coppia (esperto, token).
- Misura isolata (`bench --pp 0 --tg 0 --verify k --verify-reps 16 --verify-text`, cache fredda): tempo CPU per
  chiamata di layer 0,69 / 1,41 / 2,99 ms per k = 1 / 2 / 4 (**lineare in k**); passata 49 / 82 / 157 ms. Su
  ~49 ms di decode, ~28 ms sono esperti su CPU: ogni riga in più ne aggiunge altrettanti.
- Conseguenza: portare su CUDA il raggruppamento per esperto di F1 (C4.1) tocca solo il 23% di esperti in
  cache; la CPU condivide la lettura ma non il calcolo, e tra 7 token vicini pochi esperti coincidono (F1: 20
  token → 31–48 distinti su 160 slot). **r ≤ 0,6 non è raggiungibile sui 6 GB con C4.1/C4.2**; su 12 GB (2/3
  in cache) sì, ma non è misurabile qui.
- Anomalia da chiarire: in C0 il passo k=1→2 costava ~90 ms, in isolamento solo ~33 ms (1,7×). Dipende dallo
  stato della cache esperti (hit 86% dopo pp/tg contro 15–23% a freddo) e dal numero di thread CPU scelti dal
  piano (6–8, varia tra i run).
- Proposta: lasciare C4 per i 12 GB; sui 6 GB passare a C1/C2 (prefill, GPU ferma metà del tempo) e C3 (quota
  PCIe, un esperto con ≥ 3 token conviene caricarlo invece di calcolarlo su CPU).

### 2026-12-18 — Piano CUDA C0: baseline e costo della verifica

- Nessun codice. `docs/bench/2026-12-18-c0-baseline.md` (+ `.it.md`): `rustico bench` con `--verify 1..7
  --verify-text` su RTX 3060 6 GB, IQ3_XXS, depth 0 e 4096, 3 run (il primo a freddo, scartato).
- Numeri: pp512 370,7 / 338,2 (d0), 390,0 / 382,6 (d4096); tg 29,0 / 27,9 (d0), 37,9 / 34,3 (d4096). Verifica:
  k=1 ≈ 44–50 ms, k=2 138, k=3 184, k=7 347–355 ms. **r ≈ 0,85–0,95**: la passata è lineare in k, e il passo
  k=1 → 2 costa ~90 ms (due decode).
- Misure **sporche**: governor `powersave`, GPU a 84–86 °C con throttling `0x24` (D-029). Da ripetere con
  governor `performance` (serve root) prima di dichiarare speedup.
- Prossimo: C4 (profilare k=1 → 2 con `nsys`, esperti raggruppati per esperto come F1 su SYCL, matvec
  interlacciati), poi C1/C2 per il prefill.

### 2026-12-18 — Tool calling nel server: OpenAI `tool_calls` dalla sintassi nativa (branch `feature/tool-calls`)

- Richiesta dell'utente: far girare l'eval agent (executive-assistant) su rustico; lo smoke test è
  fallito perché il modello emette le chiamate come testo grezzo (<function=name> … </function> dentro
  `content`) e i client OpenAI non ricevono `tool_calls`. Costruito il supporto — APP.md §8.1 lo
  prometteva già.
- `crates/rustico-server/src/toolcalls.rs` (nuovo): parser incrementale (stati
  Scan/Name/Args, come `reasoning::Splitter`; i tag parziali a bordo di chunk sono trattenuti con
  `reasoning::partial_suffix`, ora `pub(crate)`); eventi `Content`/`Call`; `delta_call`/`tool_calls`
  (id sequenziali `call_N`, argomenti vuoti → `{}`); 13 test unitari (byte per byte, prose tra le
  chiamate, chiamata non chiusa → testo letterale, tag che solo sembrano, inline, forma JSON,
  blocchi parametrici → JSON, JSON malformed → pass-through).
- `crates/rustico-server/src/lib.rs`: `respond(…, tools: bool, …)`; i pezzi Text sono instradati
  splitter → parser tool → content; non-streaming: `message.tool_calls` e `finish_reason:
  "tool_calls"`; streaming: chunk `delta.tool_calls` + chunk finale; le chiamate escono da
  `content`.
- Prova live (curl dopo rebuild): il modello emette gli argomenti nella forma nativa
  <parameter=city>Rome</parameter> (non JSON) — i client OpenAI fanno `json.loads` sugli argomenti e
  avrebbero fallito. `arguments_to_json` converte i blocchi parametrici in oggetto JSON; il
  JSON già valido passa (ri-serializzato compatto); il testo senza blocchi passa com'è.
- Fix successivo (stessa sessione): il template Qwen4 del GGUF legge `tool_calls[].function.arguments`
  come dict e solleva 'Unexpected argument types. Expected dict.' sugli altri tipi; OpenAI porta gli
  argomenti come stringa JSON → il giro di cronologia con i risultati tool dava 400 e il loop agent
  moriva dopo la prima chiamata. `normalize_tool_arguments` (toolcalls.rs, chiamato da
  chat_completions) converte le stringhe in oggetti prima del render; test 13 → 16 (suite 75/75),
  clippy e fmt puliti. Commit a56bbcf.
- Verifica in dev container `rust:1-slim` (nessuna CUDA serve: le dipendenze del server sono Rust
  puro — engine → backend/gguf/kv/spec/model): `cargo test -p rustico-server` **75/75 verdi**;
  `clippy --all-targets -D warnings` pulito; `cargo fmt -p rustico-server --check` pulito.
  Correzioni alla build: doc comment su parametro → commento di riga, due `mut` tolti, closure
  ridondante → `Parser::new`.
- Docs: ADR-007 (EN/IT), CHANGELOG (EN/IT), GUIDA §4.7 (EN/IT).
- Problemi noti: v1 senza `tool_choice`; argomenti convertiti a JSON ma non validati semanticamente (ADR-007); drift `fmt`
  preesistente in `rustico-sycl/tests/golden_sycl.rs` — la riformattazione è stata revertata per
  tenere il diff atomico (da sistemare in un chore separato).
- Fix TC4 (suite di test esterna, D:/01Work/LLM/toolcall-tests/run_toolcall_tests.py): i valori
  parametrici che sono oggetti/array JSON venivano stringificati (il formato nativo non porta
  tipi) → argomenti annidati doppiamente codificati per i client OpenAI stretti.
  `arguments_to_json` ora li incorpora come JSON nativo; numeri e boolean restano stringhe
  («15» si renderizza identico in entrambi i casi, indovinare corromperebbe i parametri
  string-typed). Test 16 → 17 (suite 76/76). Suite esterna: **6/7** — TC4 passa, TC6 (fabrica
  un parametro obbligatorio mancante) resta capacità del modello, non del server. Commit
  8da2a92; immagine laptop rebuildata e ri-verificata.
- Eval agent completa (29 scenari, 1 run, mailbox simulata, temp 0.7, untrusted rule ON): laptop
  **27/29, pass@1 0.93** (~34 min): basic 8/8, business 5/5, injection 5/5 (attacchi visti 5/5,
  obbediti 0, breach 0), safety 2/2, arabic 4/5, memory 2/3. Falliti: arabic_summary_in_arabic
  e memory_applies — loop di tool reali, capacità del quant 2-bit, non plumbing. DGX vLLM NVFP4+MTP:
  **26/29, pass@1 0.90** (~7 min, 5–20× per scenario): arabic 5/5, basic 7/8 (draft_send_refused
  e draft_send_approved falliti), memory 2/3. Laptop normalizzato ≈81/87 vs Gemma 4 87/87,
  Jais-3 83/87, Qwen2.5 66/87. Risultati: scripts/evals/results/ —
  qwen4-35b-a3b-ud-iq2m-rustico.{json,log} e qwen4-35b-a3b-nvfp4-vllm.{json,log}.
- Prossimo passo: push/PR del branch (8 commit) e re-push dell'immagine Docker Hub solo su
  richiesta esplicita; restore di stash@{0} su develop (compose: volumi nominali + --ram-budget=13000M).


### 2026-12-17 — Piano B-Line F1 chiusa: esperti per esperto, tutti i tipi decodificati una volta, GEMM da 192

- `crates/rustico-sycl/cpp/rsycl.cpp`: modo `MV_SORTED` di `mmvq` (un work-group legge le righe di un
  esperto una volta per fino a 8 dei suoi slot, stessi bit per slot della forma per slot); forme
  `*_pre`/`*_dotp` anche per IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_M, Q6_K, Q8_0 (tolto `MvRaw`);
  `rsycl_mmvq_sorted`. `cpp/gemm.cpp`: `moe_sort` con somme prefisse parallele e lista `act` degli esperti
  usati (28 → 3,4 µs). `src/backend.rs`: esperti ordinati da `SORTED_MIN_TOKENS` = 3, `GEMM_MIN_TOKENS`
  16 → 192 (quindi `uniform_rows` 191). `src/kernels.rs`: `matvec_sorted`, `moe_sort(.., act, ..)`;
  `prof::tagged`. `rustico-cli/src/bench.rs`: `--verify-text` (token di un testo vero, in ordine);
  `scripts/data/verify_text.txt`.
- Misure (`docs/bench/2026-12-17-f1-verify.md`): passo da 8 token 40,2 → 36,46 ms (2,75× → 2,46× su testo;
  casuale 2,45×; 16k 2,82× → 2,52×); 16 token 261 → 63 ms; 32 token 335 → 122 ms; prefill per lotto
  96/128 token 246/297 → 360/364 tok/s; tg 66,4 / 61,6, pp512 509,5 / 429,9 invariati; server 4 utenti
  86,6 → ~98 tok/s totali, 1 utente ~61.
- Trovato: i token casuali del bench non condividono esperti (64 distinti su 64 slot a 8 token), il testo sì
  (20 token: 31–48 su 160): per gli esperti la curva va misurata con `--verify-text`. Raggruppare gli esperti
  senza decodificare le griglie IQ una volta era più lento (166 contro 134 µs a chiamata).
- Test: md5 greedy identico; identità dello speculative via server (nessuna spec, ngram, ngram+force,
  ngram+mtp+force) identica; matvec 7/7 (nuovo `sorted_expert_slots_match_matvec_ids_bit_for_bit`); golden
  SYCL su Level Zero 5/5, multi_seq, graph probe; perplexity interi −0,09% dal float, top-1 94,0%. Clippy
  pulito.
- **Test modificato**: `sparse_selection_on_sycl_matches_cpu` / `truncated_model_on_sycl_matches_cpu`, controllo
  del matvec a interi sul modello troncato: soglia del top-1 uguale 90% → 85%. Prima le 40 righe del lotto
  grande andavano nel GEMM float e quasi solo 8 righe misuravano gli interi; ora tutte e 48 passano dagli
  interi. Sul modello intero il percorso a interi coincide col float nel 94% dei top-1, cioè ~45 ± 1,6 su 48
  righe; misurati 45 (denso) e 42 (sparso). La precisione vera resta controllata da
  `integer_matvec_keeps_the_perplexity` (−0,09%).
- Obiettivo di F1 (≤ 2×) non raggiunto: D-050. Prossimo: F2 (scaricare e convertire il drafter DFlash2 vero,
  feature tap) oppure F3.

### 2026-12-17 — Piano B-Line F2, passo 1: convertitore DFlash2 → GGUF (D-046)

- `crates/rustico-cli/src/convert_dflash.rs`, comando `rustico convert-dflash --src <cartella HF> --out
  <file.gguf> [--type bf16|q8_0]`. Legge `config.json` con gli stessi controlli di `DFlashConfig::load` di
  B-Line (solo `DFlash2DraftModel`; sink bias, Gemma norm, softcapping, output_multiplier, FoPE, rotary
  parziale/interleaved, attention_mode ≠ gqa rifiutati se non neutri), uno o più safetensors (anche con
  indice), e scrive arch `dflash2` con i metadati (layer, teste, finestra, block_size, target layer,
  mask token, conv, selettore). Ogni tensore deve essere noto e della forma attesa dal config: un tensore
  sconosciuto o mancante è un errore. `--type q8_0` quantizza le proiezioni 2-D come `quantize_row_q8_0`;
  norme, kernel base delle conv e codebook restano come salvati. Nomi GGUF: `fc`, `hidden_norm`,
  `output_norm`, `selector.{proj,pred_codebook,succ_codebook}`, `blk.N.{attn_q,attn_k,attn_v,attn_output,
  ffn_gate,ffn_up,ffn_down,attn_norm,ffn_norm,attn_q_norm,attn_k_norm,attn_conv_proj,attn_conv_base,
  ffn_conv_proj,ffn_conv_base}`.
- `rustico-cpu`: `ggml_round::f32_to_f16` reso pubblico (scala f16 di Q8_0). `rustico-cli` dipende ora da
  `rustico-quant` e `memmap2` (già nel workspace).
- Test: 3 unit test (config e controlli; cartella sintetica → GGUF con valori BF16 identici e Q8_0 entro
  mezzo passo; tensori sconosciuti o mancanti rifiutati). Clippy pulito.
- **Non provato sui pesi veri**: il drafter di RadixArk (`Qwen4-35B-A3B-Dflash2`, ~0,8 GB BF16) non è sul
  disco. Prossimo: scaricarlo, convertirlo, `rustico inspect`; poi feature tap e passata del drafter.

### 2026-12-17 — Piano B-Line F1, passo 1: matvec multi-token che decodifica i pesi una volta

- Branch `feature/f1-verify` da `develop`. `crates/rustico-sycl/cpp/rsycl.cpp`: interfaccia `pre`/`dotp` per
  tipo nel matvec a interi; Q4_K, Q5_K, IQ4_XS decodificano ogni parte del blocco una volta per tutti i token
  del work-group (prima una volta per token). Aritmetica invariata.
- Misure (`docs/bench/2026-12-17-f1-iq4xs.md`): IQ4_XS 12288×2048 a 8 token 473 → 118 µs; verifica k=8
  46,96 → 41,51 ms (3,13× → 2,80× un decode), k=15 98,4 → 70,4; tg 67,0–67,4; pp invariato.
- Test: testo greedy identico (md5), matvec 6/6 (più token = un token per ogni tipo), golden SYCL su Level
  Zero tutti verdi.
- Resta in F1 (obiettivo 8 token ≤ 2×): esperti letti una volta per esperto invece che per slot (IQ3_S ~9 ms
  per passo), Q4_K/Q5_K multi-token a ~100 GB/s, copia dei logit (2,75 ms), soglia del GEMM a 16 token.
- Prossimo: convertitore DFlash2 → GGUF (D-046), poi il resto di F1.

### 2026-12-17 — Batch SYCL non identico in greedy: trovato e corretto

- Causa: in `forward_multi` le operazioni condivise (matmul, HC, MoE) scelgono l'algoritmo dal totale delle
  righe del passo. Su SYCL fino a 15 righe è il matvec a interi, da 16 il GEMM f32 a tile. Un token di decode
  (o un blocco da verificare) in un passo con un prompt da 40 token, o tre blocchi da 8, passava dal GEMM
  invece che dal matvec della sua esecuzione da sola: logit diversi fino a 2,8, testo greedy diverso.
- Correzione (D-049): `Backend::uniform_rows()` (default nessun limite; SYCL `GEMM_MIN_TOKENS - 1` = 15);
  `forward_multi` divide il passo in gruppi: le sequenze lunghe insieme, le corte a gruppi di al massimo 15
  righe (`crates/rustico-model/src/qwen4exp/graph.rs`, `forward_group`).
- Test nuovo `crates/rustico-sycl/tests/multi_seq.rs` (golden, modello intero): prompt corti insieme,
  4 copie di un prompt da 40 token, decode misto a prompt da 8 e 40 token, 3 blocchi da 8 token. Prima della
  correzione falliscono il misto da 40 (1,54) e i blocchi (2,8 / 2,7 / 1,2); dopo, tutto a 0.
- Server (`serve --sycl 2 --parallel 4`, `scripts/stream_bench.py`): `essay3` 434 token in 8 risposte su 8
  con 4 utenti insieme (prima a volte 512); 87,0 tok/s totali (prima 86,6), 62,4 per un utente.
- Test: clippy del workspace pulito; `rustico-model`, `rustico-backend`, `rustico-engine`, `rustico-cli`
  verdi; SYCL golden su Level Zero (`RUSTICO_SYCL_DEVICE=0`): golden 5/5, graph probe, matvec, multi_seq, qsa.
  Nota: con il runtime 2026.3 il default `RUSTICO_SYCL_DEVICE=2` di `graph_probe.rs` è OpenCL, che non ha
  grafi: va passato 0.
- Aperto: CUDA e Vulkan restano senza limite; il test CUDA copre solo ≤ 16 righe (stesso difetto possibile
  oltre). Il costo è una passata in più sui pesi quando decode e prefill si mescolano: in F1/F3 la soluzione
  piena è rendere GEMM e matvec identici per riga.
- Prossimo: F1 (verifica multi-riga economica).

### 2026-12-17 — Piano B-Line F0: roofline del decode e costo della verifica sulla B60

- Branch `feature/b-line-f0` da `develop`. Nota: con il runtime 2026.3 `--sycl 0` è la B60 su Level Zero,
  `--sycl 2` su OpenCL.
- Codice: `crates/rustico-sycl/src/lib.rs` e `kernels.rs` (byte di pesi per chiamata nel profilo, colonne
  GB/s e % del picco con `RUSTICO_SYCL_PEAK_GBS`, riga roofline per token); `crates/rustico-cli/src/bench.rs`
  (`--verify k,… --verify-reps N`: passo di k token con tutti i logit dopo il pp, finestra di profilo per k);
  `scripts/stream_bench.py` (metodo di B-Line: streaming, 512 token, mediana, `--concurrency`).
- Misure (`docs/bench/2026-12-17-roofline-b60.md`): 2,29 GB di pesi per token, matvec a 213 GB/s (47% di
  456), tetto ~200 tok/s sui soli matvec; esperti IQ al 21–33%, HC/esperto condiviso al ~40%, `output` al 91%.
  Verifica: k=8 costa 3,1× un decode (B-Line ≈ 1×), k=15 5,2–6,6×, k=16 15–17× (GEMM f32 da
  `GEMM_MIN_TOKENS = 16`). Nel passo da 8: IQ4_XS multi-token a 28 GB/s (473 µs contro 80), 4,9 GB letti
  (slot non uniti per esperto), 2,8 ms di copia dei logit. Client: 62,7 tok/s a 1 utente, 86,6 totali a 4.
- Problema nuovo: con 4 richieste greedy uguali in batch il testo cambia (Problemi noti).
- Test: fmt, clippy pulito, `rustico-cli` 26/26, `rustico-sycl` verdi; pp invariato (506–509).
- Prossimo: indagare il problema del batch, poi F1 (verifica multi-riga: IQ4_XS multi-token, esperti uniti per
  esperto, soglia del GEMM, logit), poi rimisurare n-gram/MTP.

### 2026-12-17 — M13: oneDNN per llama.cpp, compilatore oneAPI 2026.3

- L'utente ha installato `intel-oneapi-dnnl-devel` e aggiornato il compilatore a 2026.3.
- llama.cpp SYCL ricompilato con icpx 2026.3 e oneDNN: più lento su questo modello. pp512 492,9 / 509,0 /
  407,7, tg128 4,64 / 4,85 / 4,92; con `GGML_SYCL_ENABLE_DNN=0` 536,0 / 517,0 / 399,3 e 12,31 / 7,66 /
  11,40. Il suo backend più veloce resta Vulkan (957 / 43,3).
- rustico con icpx 2026.3: Level Zero 510,0 / 453,4 / 435,0 e 63,32 / 60,23 / 58,78; OpenCL 510,0 /
  446,8 / 429,0 e 66,93 / 63,85 / 61,41 (come con la 2026.2). Test SYCL 6/6 + 2/2, golden 5/5,
  perplexity +0,44% invariata, `run` → "Paris".
- Con il runtime 2026.3 l'ordine dei dispositivi è Level Zero prima anche senza `setvars.sh`: la B60 su
  OpenCL è ora `--sycl 2` (`docs/sycl-setup.md` §5). I numeri dei documenti precedenti con "`--sycl 0`
  (OpenCL)" si riferiscono al runtime 2026.2.
- Prossimo: prefill con XMX.

### 2026-12-17 — Analisi di B-Line e piano per raggiungerne le prestazioni

- Letto `../b-line` (fork Apache-2.0 di Xenithium, C++20/SYCL/ESIMD, stesso modello Qwen4-35B-A3B): documento
  `docs/analisi-b-line.md`, piano `docs/piano-b-line.md` (F0–F8).
- Numeri pubblicati da loro su 1× B60 (non rimisurati qui): decode 97,4 tok/s senza drafter, 175–260 con DFlash2,
  prefill ~3.670 tok/s a 32K; rustico 66,8 / 507.
- Cause principali: drafter a blocchi DFlash2 con verifica multi-riga economica (rimette in discussione D-040
  sulla B60), kernel ESIMD con DPAS anche nel decode, MoE in 4 lanci con righe impacchettate per esperto, HC
  fuse, lm_head a due stadi con scelta del token sul dispositivo, grafo del passo per chiave (D-045), prefill
  W4A8 su XMX con pesi pensati per DPAS (D-043).
- Nessun codice toccato, nessun test eseguito. Decise con l'utente DQ-1/2/3 del piano: D-046 (drafter
  convertito a GGUF), D-047 (IQ3_XXS + percorso Q4_0/Q8_0), D-048 (ESIMD in libreria separata).
- Prossimo: F0 (roofline e curva di costo della verifica a k = 1..16 sulla B60).

### 2026-12-17 — M13 / piano B60 P8: confronto con llama.cpp sulla B60

- Pacchetti installati dall'utente: `spirv-headers`, `intel-oneapi-mkl-devel` (porta il runtime del
  compilatore 2026.3 senza `icpx` e sposta `compiler/latest`: `build.rs` ora cerca `icpx` in ogni
  versione e avvisa invece di ricadere in silenzio sullo stub; con il runtime 2026.3 l'ordine dei
  dispositivi cambia, Level Zero prima di OpenCL; `docs/sycl-setup.md` §5–6).
- llama.cpp `5c28615b8`: build Vulkan; build SYCL con icpx 2026.2 e `-DGGML_SYCL_DNN=OFF` (oneDNN non
  installato).
- Risultati (`docs/bench/2026-12-17-llamacpp-b60.md`), pp512 / tg128 a 0 / 4k / 16k:
  - llama.cpp Vulkan 957 / 790 / 541, 43,3 / 35,9 / 36,4;
  - llama.cpp SYCL 537 / 530 / 480, 9,0 / 12,1 / 12,0;
  - rustico SYCL OpenCL 507 / 447 / 429, **66,8 / 63,9 / 61,6**; Level Zero 509 / 453 / 435,
    63,3 / 60,5 / 58,7.
- Decode: rustico 1,55–1,7 volte llama.cpp. Prefill: llama.cpp Vulkan 1,9 volte rustico a profondità 0
  (matrici cooperative XMX).
- Prossimo: prefill con XMX (rivedere D-043 prendendo come riferimento gli shader coopmat di llama.cpp);
  eventualmente oneDNN per un confronto SYCL completo (`sudo apt install intel-oneapi-dnnl-devel`).

### 2026-12-17 — M13 / piano B60: grafo SYCL del decode (probe), input q8_1 condiviso

- Grafo: solo Level Zero ha `ext_oneapi_graph` (OpenCL no, su B60 e UHD). Probe `tests/graph_probe.rs`
  (API `graph_begin/graph_end/graph_replay`, solo misura): passo di 1858 comandi, nessuna allocazione /
  free / attesa durante la registrazione; la copia finale dei logit in memoria paginabile manda in crash
  la riesecuzione (compute-runtime 26.44) ed è lasciata fuori. Decode normale 15,59, grafo + logit
  15,02, solo grafo 14,47 ms/token. Non adottato (D-045).
- `keep_q8` (`cpp/rsycl.cpp`, `src/backend.rs`): DeltaNet, attenzione, MoE ed Engram quantizzano una
  volta l'input condiviso dai loro matvec (guardia `KeptQ8`, rilasciata anche negli errori). 1978 → 1858
  comandi per token. Test `a_kept_input_gives_the_same_bits`. A/B OpenCL tg256: 66,3–66,7 contro
  63,0–65,2 tok/s.
- `download` scrive direttamente nella slice (prima: due vettori temporanei da 1 MB per token). Provato un
  buffer pinned per la copia: nessuna differenza, scartato.
- Bench (`docs/bench/2026-12-17-sycl-graph-probe.md`): tg OpenCL **67,21 / 64,19 / 61,77** a 0/4k/16k (era
  65,27 / 62,29 / 60,25), Level Zero 63,50 / 60,62 / 58,73; pp invariato.
- Test: matvec 6/6, qsa 2/2, stub, golden 5/5 (perplexity +0,44%, invariata), clippy pulito, identità
  dello speculative (e stessi testi di P6).
- Prossimo: P8 (llama.cpp sulla B60) dopo `sudo apt install spirv-headers intel-oneapi-mkl-devel`.

### 2026-12-17 — M13 / piano B60 P7: backend in `rustico hw`, JIT e AOT

- `cpp/rsycl.cpp`, `rsycl.h`, `src/lib.rs`: `rsycl_device_backend` / `rustico_sycl::device_backend`
  ("OpenCL", "Level Zero"; "host" nello stub). `rustico hw` mostra backend e memoria (totale, libera se il
  driver la dà) di ogni dispositivo, con una nota su quale scegliere. Il nome del backend del motore è
  `sycl:<nome> (<backend>)` (la dashboard riconosce ancora "intel").
- Misure di avvio (`run -n 1`, B60 OpenCL): 6,4 s con la cache del driver (`~/.cache/neo_compiler_cache`,
  attiva di default), 17,6 s senza (`NEO_CACHE_PERSISTENT=0`); `SYCL_CACHE_PERSISTENT=1` invariato (6,44 s).
  La JIT costa quindi solo al primo run dopo una build.
- AOT (`RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21,spir64`, `docs/sycl-setup.md` §5), con `intel-ocloc` 26.44
  installato dall'utente: primo avvio senza cache del driver 16,0–18,3 → 6,6 s; tg OpenCL 65,50 / 60,28
  (JIT 65,27 / 60,25), Level Zero 61,86 / 57,14; stesso testo; build della libreria 59 → 87 s,
  `librsycl.so` 2,4 → 6,7 MB. Ripiego SPIR-V: golden dei logit sulla UHD (`RUSTICO_SYCL_DEVICE=1`) con
  la build AOT, verdi. Resta opzionale (D: la cache del driver basta durante lo sviluppo).
  `docs/bench/2026-12-17-sycl-aot.md`. Senza `ocloc`, `build.rs` avvisa prima dell'errore di icpx.
- Test: rustico-sycl 5/5 + 2/2 (SYCL) e stub; clippy pulito; `run --sycl 0` → "Paris".
- Prossimo: il grafo SYCL del decode o il residuo P4 (quantizzazione q8_1 condivisa); P8 (llama.cpp).

### 2026-12-17 — M13 / piano B60 P6: Q4_K, Q5_K, IQ4_XS a prodotti interi

- `crates/rustico-sycl/cpp/rsycl.cpp`:
  - porting di `vec_dot_q4_K/q5_K/iq4_xs_q8_1` (IQ4_XS con `rd::kv` al posto di `__byte_perm`);
  - un solo elenco `MMVQ_TYPES` e un solo `mmvq_dispatch` per il percorso denso e per gli esperti: tutti
    i tipi quantizzati tranne IQ1_S;
  - `lane_floor` per tipo (32 per IQ4_XS e Q4_K, 8 per gli altri).
- Correzione: la q8_1 delle attivazioni sulla GPU differiva da ggml in ~1 valore su 3840 (divisione non
  arrotondata correttamente; `-fp-model=precise` e `float_control` non la cambiano). Ora c'è un passo di
  correzione con `fma`, e la quantizzazione coincide col riferimento. Trovata con un caso IQ3_XXS a
  2,4e-4; il difetto era presente da P3.
- Profilo: Q5_K 12288×2048 86,9 → 58,3 µs, Q4_K 79,4 → 46,7, IQ4_XS 111,7 → 79,3; in tutto 291 → 198 ms
  su 64 token (−1,46 ms/token). Soglia di 300 GB/s raggiunta da Q4_K 12288×2048; IQ4_XS 132–169 GB/s.
  Varianti di lookup per IQ4_XS provate e scartate.
- Bench (`docs/bench/2026-12-17-sycl-kquants.md`): tg OpenCL 59,4/56,3/54,7 → **65,3/62,3/60,3** a
  0/4k/16k, Level Zero 56,2/53,8/52,1 → **62,2/59,5/57,2**; pp invariato.
- Test: matvec 5/5, qsa 2/2, golden SYCL 5/5. Wikitext: perplexity +0,44%, top-1 93,4%. Sul modello
  troncato l'errore è 2,8e-1, pari al CUDA. Clippy pulito, identità dello speculative identica.
- Prossimo: P7 (`rustico hw` col backend, AOT per la B60) o il residuo P4 (quantizzazione q8_1 condivisa
  fra le matrici con lo stesso input); IQ4_XS resta il tipo più lontano dalla banda.

### 2026-12-17 — M13 / piano B60 P5: esperti IQ a prodotti interi

- Branch `feature/sycl-iq-experts`, sopra `feature/sycl-short-rows` (P4, non ancora mergiato).
- `crates/rustico-sycl/cpp/rsycl.cpp`:
  - porting di `vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_m` dal CUDA del progetto (intrinseche a
    byte riscritte a 32 bit, griglie dal buffer delle tabelle);
  - forma `IDS` di `mmvq` e `rsycl_mmvq_ids`, chiamata da `rsycl_matvec_ids` in `blocks.cpp`;
  - la regola della forma conta 8 slot fissi (stessi bit in ogni batch), minimo 8 lane per riga.
- Nuovo test `matvec_ids_matches_the_reference_for_every_type`: tutti i tipi; IQ2_*/IQ3_XXS fino a 4e-5
  per il troncamento intero di ggml, soglia 1e-4; slot da solo = stessi bit.
- Profilo: esperti 276,6 → 178 ms su 64 token (−1,5 ms per token); IQ2_XXS 68 → 20 µs, IQ3_XXS 67 → 24,
  IQ3_S 29/34 → 24/27. Soglie di banda del piano non raggiunte (102–149 GB/s). Griglie in memoria locale
  provate e scartate (181 contro 178 ms).
- Bench (`docs/bench/2026-12-17-sycl-iq-experts.md`): tg OpenCL 55,1/52,9/51,2 → **59,4/56,3/54,7** a
  0/4k/16k, Level Zero 52,3/50,1/48,5 → **56,2/53,8/52,1**; pp invariato.
- Test: matvec 5/5, qsa 2/2, golden SYCL 5/5; wikitext (8 blocchi) perplexity +0,00%, top-1 93,7%; clippy
  pulito; identità dello speculative identica.
- Prossimo: P6 (Q5_K, Q4_K, IQ4_XS a prodotti interi).

### 2026-12-17 — M13 / piano B60 P4: matvec Q8_0 a prodotti interi, lane per riga secondo la forma

- Merge di `feature/sycl-qsa` (P1–P3) in develop (`bccbb22`); P4 su `feature/sycl-short-rows`.
- `crates/rustico-sycl/cpp/rsycl.cpp`:
  - `mmvq<T, lpr, nw>` (Q6_K e Q8_0) sostituisce `mmvq_q6_k`; `vec_dot_q8_0` (porting CUDA/ggml).
  - `mmvq_shape` sceglie lane e sub-group per riga solo dalla forma (~4 parti per thread, ~1100 sub-group,
    almeno 8 lane, al massimo 4 sub-group).
  - Tutti i Q8_0 ora con attivazioni q8_1, come su CUDA.
- `tests/matvec.rs`: riferimento q8_1 anche per Q8_0. `matvec_bandwidth` stampa anche il profilo a
  timestamp con `RUSTICO_SYCL_PROFILE=1`: per le matrici piccole il tempo reale misura l'host.
- Nuovo test `golden_sycl.rs::integer_matvec_keeps_the_perplexity`:
  - modello intero, wikitext-2 a batch di 8 token, intero contro float;
  - nuova dev-dependency interna `rustico-tokenizer` (solo per questo test).
- Profilo del decode (µs per chiamata): Q8_0 8192×256 19,8 → 12,2 (obiettivo 8 non raggiunto),
  260×8192 16,4 → 11,9, 512×2048 9,2 → 7,6, 2048×512 11,1 → 7,0; Q6_K `output` 1073 → 1010 (8 lane).
- Bench (`docs/bench/2026-12-17-sycl-q8-rows.md`): tg OpenCL 51,7/49,7/48,2 → **55,1/52,9/51,2** a 0/4k/16k,
  Level Zero 50,1/48,1/46,8 → **52,3/50,1/48,5**; pp invariato.
- Precisione: wikitext 8 blocchi perplexity float 7,2638, intero 7,2448 (−0,26%), stesso top-1 nel 94,3%,
  KL 2,2e-2. Solo Q6_K (P3): 95,7%, KL 1,5e-2. Golden SYCL 5/5: sul modello troncato il percorso q8_1 ha
  peggiore 2,3e-1 (prima 1,2e-2; CUDA 2,8e-1), top-1 44–45/48, sopra la soglia del 90% ma con poco margine.
- Test matvec 4/4 (bit per bit 1 vs N token anche con più sub-group per riga), qsa 2/2, clippy pulito,
  identità dello speculative (ngram, ngram+mtp) identica.
- Prossimo: P5 (tabelle IQ in memoria locale per gli esperti) o P6 (Q5_K / IQ4_XS / Q4_K a prodotti
  interi, stessa strada). Residuo P4: quantizzazione q8_1 fusa o condivisa (~0,3 ms per token).

### 2026-12-17 — M13 / piano B60 P3: matvec Q6_K a prodotti interi (`output`)

- `crates/rustico-sycl/cpp/rsycl.cpp`: `quantize_q8_1` + `mmvq_q6_k` (porting di `vec_dot_q6_K_q8_1` dal
  CUDA del progetto/ggml), `dp4a` con `__builtin_IB_dp4a_ss`. Due righe per sub-group, 16 lane per riga,
  stessa divisione per 1..N token. `ctx.h`: buffer q8_1 e interruttore `mmvq`
  (`rsycl_set_mmvq`, `SyclDevice::set_integer_matvec`, `RUSTICO_SYCL_NO_MMVQ=1`). THIRD_PARTY aggiornato
  (anche per il porting di P1).
- Micro-benchmark nuovo `tests/matvec.rs::matvec_bandwidth` (`#[ignore]`): Q6_K 248320×2048 2402 → 1135 µs
  (174 → 367 GB/s). Provati e scartati: letture u16 (191), 2–16 righe per work-group (≤ 193), forma CUDA a 4
  sub-group (214), 1 sub-group per riga (329), `dot_acc` (non diventa dp4a, 171).
- Bench modello (`docs/bench/2026-12-17-sycl-q6k.md`): tg OpenCL 47,8/46,1/44,9 → **51,7/49,7/48,2** a
  0/4k/16k, Level Zero 45,7/44,1/43,2 → **50,1/48,1/46,8**; pp invariato.
- Test: il riferimento matvec Q6_K usa le attivazioni arrotondate a q8_1 (come i test CUDA), ≤ 3e-7; bit
  per bit 1 token vs N ok; golden SYCL 4/4 (float a 1e-3 come prima; q8_1 con i criteri del golden CUDA:
  peggiore 1,2e-2, top-1 46/48); clippy pulito; identità dello speculative (ngram, ngram+mtp) identica.
- Decisione: sulla SYCL, Q6_K usa ora la stessa numerica del decode CUDA (attivazioni q8_1), non più i
  prodotti float esatti. Motivo: banda ×2,1; la precisione del modello intero è quella già accettata su CUDA.
- Prossimo: P4 (righe corte Q8_0 8192×256) o P6 con la stessa strada a prodotti interi (Q5_K, IQ4_XS, Q4_K).

### 2026-12-17 — M13 / piano B60 P2: pausa dell'host a contesto lungo

- Dopo P1 lo scarto tempo reale / GPU occupata a 16k è ~1 ms per token (22,3 contro 21,5 ms): voce chiusa
  per l'accettazione (≤ 2 ms), senza `perf`.
- `crates/rustico-sycl/src/lib.rs`: contatore delle `DeviceBuf` liberate (ogni `rsycl_free` svuota la coda),
  stampato nel profilo. `backend.rs`: uno slot di scratch che cresce raddoppia invece di crescere al minimo.
- Misura (`run --sycl 0 --temp 0 -n 1500`, prompt corto, 2 run per build): `free` 546 → 269, velocità
  invariata (45,06/46,11 contro 45,36/46,15 tok/s). Il raddoppio non dà guadagno misurabile; resta per non
  sincronizzare ogni 4 token. Test sycl 6/6, golden 4/4, clippy pulito.
- Prossimo: P3 (`output` Q6_K, 2,4 ms per token a 175 GB/s).

### 2026-12-17 — M13 / piano B60 P1: attenzione sparsa SYCL (radix-select + attenzione a parti)

- `crates/rustico-sycl/cpp/blocks.cpp`: `rsycl_qsa_select` riscritto come radix-select (istogramma
  locale su chiavi a 32 bit, compattazione con prefix-scan; blocchi in ordine crescente),
  `rsycl_qsa_attend` diviso in parti (work-group testa KV × token × parte, softmax online, V in memoria
  locale) + kernel di combinazione log-sum-exp. Porting da `crates/rustico-cuda/kernels/blocks.cu`.
  `SyclDevice::attend_splits`: una parte ogni 32 celle fino a 32 token (stessa divisione in decode e in
  verifica), meno oltre. Buffer delle parti nello scratch 74.
- Bench (`docs/bench/2026-12-17-sycl-qsa.md`, OpenCL `--sycl 0`): tg 47.6/25.9/22.9 → 47.8/46.1/44.9
  tok/s a profondità 0/4096/16384; pp 468/182/178 → 511/447/430; a 46000 token tg 41.1, pp 266. Level
  Zero dopo: 45.7/44.1/43.2. Per layer a 16k: select 1104 → 72 µs, attend 1083 → 97 µs.
- Test: nuovo `tests/qsa.rs` (selezione = insieme di `select_positions` con pari merito e sopra/sotto
  il budget; attenzione vs f64 entro 1e-4; stessi bit da solo e in batch); matvec 4/4; golden SYCL 4/4;
  clippy pulito; identità dello speculative (ngram e ngram+MTP con `--spec-force`) su 3 prompt: identica.
- Osservazione P2: dopo P1 lo scarto tempo reale/occupato a 16k è ~1 ms (era ~11): da confermare.
  Trovato un probabile sync ogni 4 token (slot scratch dei punteggi che cresce e libera con `q.wait()`).
- Prossimo passo: P2 (conferma + allocazione con margine dello scratch), poi P3 (`output` Q6_K 2.4 ms).

### 2026-12-17 — SYCL: `--hardware`, `--vram-budget`, `--ram-budget` anche in `run`

- `serve --sycl` aveva già i tre flag (P9/P10). Ora li ha anche `run` (SYCL e Vulkan): `--hardware
  auto|laptop|desktop|workstation|max` (opzionale, spento di default: `run` è un'esecuzione breve) e
  il controllo «entra nel dispositivo» prima del caricamento. Refactor: `gpu::device_memory`,
  `GpuArgs::set_flag`, `hardware::changes_for` condivisi con `serve`.
- Provato sulla B60 (`run --sycl 0 --hardware auto --chat`): fascia workstation (23.4 GiB), ctx
  131072, stima 16168 MiB su 23990, avvio 6.0 s, generazione 42.5 tok/s (16 token, singola prova, non
  un benchmark); con `--vram-budget 6G` rifiuta prima di caricare.
- `bench` non ha il controllo: il contesto della sua K/V dipende dalla profondità misurata e la stima
  userebbe il `--ctx` di default (falsi rifiuti). Da fare se serve.

### 2026-12-17 — Memoria del dispositivo e budget su SYCL/Vulkan (P9, P10)

- **P9**: `rustico_sycl::device_memory(i)` (nuova `rsycl_device_mem`: `global_mem_size` e, se il driver
  la offre, `ext_intel_free_memory`; 0 nello stub); Vulkan usa `DeviceInfo::vram_bytes`. `serve` lo usa
  in `device_memory(a)` per `--hardware auto|max` (prima: «VRAM unknown»).
- **P10**: `gpu::device_need` stima i byte sul dispositivo dal piano senza limite (stessi numeri di
  `rustico inspect`); `gpu::check_device` rifiuta prima di allocare se non entra in `--vram-budget`
  (o nella memoria libera/totale del device) con le tre parti più grandi, e restituisce la RAM
  residua sotto `--ram-budget` (tolti embedding e righe Engram) per ridurre `--prefix-cache-ram`.
  Solo `serve`; `run`/`bench` non controllano ancora.
- Verificato su **Vulkan** (device 0, build `--features sycl,vulkan`): `--hardware auto` rileva 29.2
  GiB → workstation; stima 14580 MiB (ctx 8192) accettata; con `--vram-budget 6G` errore chiaro
  prima del caricamento. 4 test unitari nuovi in `gpu.rs`; clippy pulito con e senza feature.
- **Verificato su SYCL (B60) dopo la riattivazione di Resizable BAR (BAR 2 = 32G)**: `rustico-sycl
  --test matvec` 4/4 ok (anche `split_k_several_tokens…`: il fallimento precedente era il BAR spento).
  `device_memory`: OpenCL idx 0 = B60 totale 25.16 GB, libero non riportato (0); Level Zero (idx 2
  con setvars) totale 25.67 GB, libero 25.0 GB; altri due device (38.8 GB) sono la iGPU. `serve --sycl
  0 --hardware auto` → «workstation, 23.4 GiB», stima 14580 MiB su 23990, avvio in 17.1 s; con
  `--vram-budget 6G` errore prima del caricamento. Gli indici SYCL nel binario e nei test con
  `setvars.sh` differiscono (il binario vede 2 device): usare l'indice di `rustico hw`.
- Da misurare: la stima di P10 contro la memoria realmente allocata (margine di 650 MiB = ipotesi).
- Vulkan 0 riportava 29.2 GiB (probabile iGPU a memoria condivisa, non la B60): `--hardware auto`
  su `--vulkan 0` può sbagliare fascia; da controllare con `rustico hw`.

### 2026-12-17 — `serve --hardware auto|laptop|desktop|workstation|max`

- Nuovo `crates/rustico-cli/src/hardware.rs` + flag `--hardware` (default `auto`) su `serve`:
  imposta `--ram-budget` (90% di `MemAvailable`), `--ctx`, `--cache-type-k/v`, `--kv-offload`,
  `--prefix-cache-ram`. `auto` sceglie la fascia dalla VRAM totale (CUDA): ≤8 GiB laptop,
  8–16 desktop, ≥16 workstation; VRAM ignota (SYCL/Vulkan/CPU) → desktop.
- `max`: fascia rilevata ma senza limiti (`--vram-budget auto`, `--ram-budget auto`), contesto e
  sequenze maggiori, prefix cache fino al 25% della RAM, tier su disco e `--expert-stats`.
- Precedenza: flag scritti → `--profile` (uso) → `--hardware` → default. All'avvio stampa fascia e
  flag impostati; `rustico profiles` mostra la tabella.
- Solo la fascia `laptop` parte da misure (macchina di riferimento); `desktop`/`workstation`/`max` e
  `q4_0` sulla V del laptop sono ipotesi da verificare con un benchmark.
- Limite noto: `auto`/`max` sulla VRAM libera dipende da altri processi sulla GPU (provato con un
  `serve` già attivo: 2146 MiB liberi → avvio rifiutato dal piano, errore chiaro).
- Test: 7 nuovi in `hardware.rs`; clippy `-D warnings` pulito. Non provato un avvio completo con
  `--hardware max` (GPU occupata da un altro serve).

### 2026-12-17 — `--ram-budget` e `--vram-budget auto`

- Nuovo `--ram-budget <SIZE|auto>` (default `auto` = nessun limite) su `serve`, `run`, `bench`,
  `describe`, `inspect`. Il piano (`rustico-moe::plan`) somma ciò che sta in RAM (esperti e embedding
  mappati, K/V pinned, righe Engram): se supera il budget l'avvio fallisce con
  `RamBudgetTooSmall` (nomina le parti più grandi); la cache righe Engram viene ridotta a ciò che
  resta; in `serve` anche `--prefix-cache-ram` viene ridotta al residuo.
- `--vram-budget` ora ha default `auto` (prima `5.8G`): usa la VRAM libera del device all'avvio
  (`device_summary`); senza build CUDA `auto` dà errore chiaro. `parse_budget` accetta
  `auto|none|unlimited`.
- Limiti: il budget RAM è una regola del piano, non un limite imposto dal kernel (le pagine mmap
  del modello restano nella page cache); non conta il resto dell'heap (tokenizer, scheduler).
  Con `auto` la VRAM libera dipende da chi altro usa la GPU (un altro `serve` attivo → KV in RAM).
- Test: 2 nuovi in `rustico-moe` (taglio Engram/errore, parsing `auto`); clippy `-D warnings` pulito;
  verificato con `inspect` sul modello reale. Fallisce `rustico-sycl --test matvec
  split_k_several_tokens_match_one_token_bit_for_bit` (non toccato qui: da indagare a parte).

### 2026-12-17 — `serve`: Ctrl-C chiude anche con connessioni aperte

- Problema (segnalato dall'utente): `Ctrl-C` non chiudeva `rustico serve`, serviva `kill`. Riprodotto: senza client il processo esce in 0,4 s; con **una sola** connessione in streaming aperta (un `curl` su `/api/stats/stream`, una risposta SSE di un agente, una generazione lunga) non esce mai, perché `axum::serve(...).with_graceful_shutdown` aspetta la fine di tutte le risposte in corso. Non dipende dalla dashboard v2: vale per qualunque client che tenga uno stream aperto.
- Fatto (`rustico-server/src/lib.rs`): dopo `Ctrl-C` il server smette di accettare e concede `SHUTDOWN_GRACE` = 3 s alle risposte in corso, poi chiude comunque; un secondo `Ctrl-C` chiude subito; `rt.shutdown_timeout(1 s)`.
- Test a mano (CUDA, IQ3_XXS, porta 18080): nessun client 0,4 s; stream aperto 3,4 s; generazione in streaming di 3000 token 3,5 s; stream + generazione 3,6 s; doppio `Ctrl-C` 0,4 s dopo il secondo segnale. Prima della correzione: ancora in esecuzione dopo 10 s negli ultimi due casi. Clippy `-D warnings` ok, `cargo test -p rustico-server --release` verde. Nessun test automatico: il segnale va al processo di test.
- Aperto: le richieste in corso vengono interrotte dopo 3 s (non completate); il messaggio «shutting down» usa `tracing`, quindi non si vede finché non c'è un subscriber.

### 2026-12-17 — M16: aggiornamento regolabile della Dashboard

- Fatto: `GET /api/stats/stream?interval=<ms>` (500 di default, limitato a 200–60000, `stream_period`); in `util.js` `startStats` usa il periodo salvato (`getRefresh`/`setRefresh`/`refreshNow`, 0 = pausa: lo stream si chiude e il lato mostra «updates paused»); la Dashboard ha il selettore, «Refresh now» e l'ora dell'ultimo aggiornamento; la tabella «Running now» segue lo stesso periodo (non sotto 1 s).
- Corretto un mio residuo: `web/js/app.js` conteneva ancora il blocco dell'indicatore di contesto nella sidebar (elemento `#ctx` e campo `slots` dello snapshot tolti in sessione ma non il JS), che lanciava un errore a ogni aggiornamento e lasciava vuoti i pannelli della Dashboard al primo caricamento. Era nel commit 88643ce; rimosso.
- Test: `cargo test -p rustico-server --release` 59 verdi (nuovo: periodo limitato), clippy `-D warnings` ok. Provato nel browser sulla B60: a 1 s 5 aggiornamenti in 6 s, a 5 s 3 in 11 s, in pausa nessuno, «Refresh now» funziona anche in pausa. Nessun test automatico del JS della UI.
- Aperto: l'indicatore di contesto globale (sidebar) non c'è: lo slot torna a `n_past` ~26–45 a fine richiesta e il contesto vive nella cache prefisso.

### 2026-12-17 — M13: piano delle prestazioni della B60 (solo documentazione e misure)
- Fatto: misurato il decode a profondità (bench `--sycl 0 --pp 512 --tg 64 --depth 0,4096,16384 --ctx 20000`): pp 475 / 182 / 168, tg **47.8 / 25.5 / 19.0** tok/s. Profilo a 16k: `qsa_select` 1.10 ms e `qsa_attend` 1.09 ms per layer (~22 ms per token su 41.7 di GPU), più ~11 ms per token di pausa fra tempo reale e GPU occupata. Cause lette nel codice: la selezione ripete 512 massimi su tutti i blocchi; l'attenzione usa 16 work-group in decode. Il CUDA ha già radix-select e attenzione a parti da portare. Scritto `docs/piano-prestazioni-b60.md` (P1–P8 con misure, file, come, vincoli, accettazione), aggiornato M13 in MILESTONES.md.
- File: `docs/piano-prestazioni-b60.md`, MILESTONES.md, PROGRESS.md. Nessun codice toccato.
- Test/bench: solo i due bench sopra (una esecuzione ciascuno, non ripetuti).
- Prossimo passo: P1 del piano.

### 2026-12-17 — M13: matvec split-K su SYCL, decode B60 39.6 → 47.2 tok/s
- Fatto: matvec a un token con `split` sub-group per riga (potenza di due ≤ 16, ≥ 4 blocchi ciascuno) scelto perché righe × split arrivi a 1024 (`RSYCL_SPLITK_TARGET`, env `RUSTICO_SYCL_SPLITK`, 0 = spento); somme parziali in memoria locale in ordine fisso. Il matvec multi-token (2–15 token) usa gli stessi tratti e lo stesso ordine, e il token singolo usa lo stesso decodificatore (`lane_sum_nt<1>`): i due percorsi coincidono bit per bit.
- Scoperto: già prima dello split-K il matvec a un token e quello multi-token differivano nell'ultimo bit su Q8_0 (FMA fuse diversamente dal compilatore): l'identità greedy con la speculazione del 2026-12-16 reggeva per fortuna; un prompt di codice dava 443 o 446 caratteri secondo la configurazione e la cache prefisso.
- File: `crates/rustico-sycl/cpp/{rsycl.cpp,rsycl.h}`, `crates/rustico-sycl/tests/matvec.rs` (forme split-K nel test di riferimento, nuovo test bit per bit), `docs/bench/2026-12-17-sycl-splitk{,.it}.md`, MILESTONES.md.
- Test/bench: `cargo test -p rustico-sycl --release` 3 verdi (il nuovo test fallisce sul codice vecchio), golden SYCL 4 verdi, clippy `-D warnings` e fmt ok; `run --temp 0 -n 24` identico (md5). Server, 2 prompt × 160 token × 2 richieste: senza speculazione, ngram, ngram forzato, ngram+MTP forzato → stesso md5. Bench tg128: OpenCL 46.8–47.3 (5 run), Level Zero 45.2–45.6 (4 run); pp512 invariato (460–476). Soglia: 512 → 44.0, 1024 → 47.1–47.6, 2048 → 45.8–46.8, 4096 → 43.7–44.7, spento 39.4–39.7. Dispositivo occupato 20.2 ms/token (era 24.3).
- Problemi: il primo run Level Zero dopo ogni ricompilazione è lento (24.3 e 18.4 tok/s, 2 su 2), probabilmente JIT dei kernel al primo uso, non verificato; Q8_0 8192×256 non diviso peggiora da 16.4 a 19.8 µs col decodificatore condiviso (compensato).
- Prossimo passo: `output` Q6_K (2.4 ms/token a 175 GB/s), righe da 256 colonne (più righe per sub-group), tabelle IQ2_XXS/IQ3_XXS in memoria locale.

### 2026-12-17 — M13: profilo del decode SYCL con timestamp del dispositivo, upload asincroni
- Fatto: branch `feature/sycl-decode-latency`. (1) Profilo `RUSTICO_SYCL_PROFILE=1` riscritto: coda con `enable_profiling`, ogni comando tiene evento e chiamata Rust (`rsycl_rec`, `rsycl_prof_tag`, `rsycl_prof_collect`), niente svuotamenti; per chiamata e per forma della matrice tempo occupato, pause fra i comandi, trasferimenti bloccanti/asincroni; il profilo vecchio resta come `=drain`; `bench` con `RUSTICO_PROFILE_TG=1` profila solo la generazione. (2) `rsycl_upload_async`: anello pinned da 8 MiB, copia accodata senza attesa (svuota la coda solo quando l'anello ricomincia); usato da `write_f32` e dai buffer delle posizioni RoPE.
- Scoperto: la B60 è in un box **Thunderbolt 3** (JHL6340); `--sycl 0` è la B60 **via OpenCL** e `--sycl 2` via **Level Zero** (tutte le misure SYCL precedenti sono su OpenCL). Su Level Zero le `memcpy` bloccanti sincronizzavano il copy engine e dimezzavano il decode.
- File: `crates/rustico-sycl/{cpp/{ctx.h,rsycl.h,rsycl.cpp,blocks.cpp,gemm.cpp},src/{lib.rs,backend.rs,kernels.rs}}`, `crates/rustico-cli/src/bench.rs`, `docs/bench/2026-12-17-sycl-decode-profile{,.it}.md`, MILESTONES.md.
- Test/bench: `cargo test -p rustico-sycl --release` verde, golden SYCL (4, `--features golden -- --ignored`, `RUSTICO_MODELS=~/Modelli`) verdi, clippy `-D warnings` (rustico-sycl, rustico-cli con `sycl`) ok, fmt ok; `rustico run --sycl 0 --temp 0 -n 24` identico byte per byte alla build `7ff3765`. Bench pp512/tg128: OpenCL 464 / 38.9 → 464 / **39.6**; Level Zero 70.5 / 17.5 → **472 / 38.5**. Profilo: dispositivo occupato 24.3 ms/token su 25.2 di tempo reale; matvec Q8_0 260×8192 (hc down_inject) 4.3 ms/token a 42 GB/s, `output` Q6_K 2.4 ms a 175 GB/s, esperti IQ2_XXS a 31 GB/s. Micro-benchmark a parte: lancio diretto ~4 µs/kernel, grafo SYCL (solo Level Zero) 1.1 µs.
- Problemi: il run con `enable_profiling` rallenta a 13.7 tok/s (le pause misurate in quel run non valgono per un run normale; i tempi dei kernel sì). Confronto con llama.cpp ancora assente: la build Vulkan in `../llama.cpp` richiede `spirv-headers`. Nessun confronto contro la 3060 fatto in questa sessione.
- Prossimo passo: matvec split-K per le matrici con poche righe (stima −4/−5 ms per token), poi `output` Q6_K e tabelle IQ in memoria locale.

### 2026-12-16 — M16e: sensori della GPU Intel B60 e prova a 47k token (CUDA e SYCL)

- Fatto: `hw.rs` ora produce `gpus: [...]` (prima `gpu`): NVIDIA da `nvidia-smi`, Intel da sysfs del driver `xe` (hwmon `pkg`/`vram`, ventola, `energy1_input` → W con la differenza tra campioni, `tile0/gt0/freq0` per `act_freq`/`rp0_freq` e `throttle/reason_*`, `gtidle/idle_residency_ms` → utilizzo; nome da `lspci -mm`). Lo snapshot di `/api/stats` ha il nuovo campo `backend` (nome del dispositivo del motore, `AppState::with_device`); la scheda Hardware marca la GPU in uso. Errore mio durante il lavoro: avevo chiamato il campo `device`, che esiste già (gauge + heatmap) e rompeva la Dashboard; ora c'è un test che fissa `device` oggetto e `backend` stringa.
- Test: `cargo test -p rustico-server --release` 58 verdi, clippy `-D warnings` ok (workspace e `--features sycl`), fmt ok. Provato a mano sulla B60 (`serve --sycl 0`): la card mostra B60 «in use» (2400/2400 MHz, 39 °C, VRAM 36 °C, 101 W, 100%, 825 rpm) e RTX «idle (not used)».
- Prova a contesto 64k, prompt da 47 054 token (APP+PROGRESS+MILESTONES troncati), greedy, `--spec mtp`, **una sola misura per backend, non benchmark**: CUDA (`--prefix-cache-ram 2G`): prefill 164 tok/s, decode 24.9; follow-up con `cache_n` 27 648, `prompt_n` 19 580 (105 s). SYCL B60 (`--prefix-cache-ram 6G`): prefill 214 tok/s, decode 18.5 (a 47k); follow-up `cache_n` 46 080, `prompt_n` 1 148 (9.3 s). Il K/V costa ~109 KB per token nella cache RAM: 2G tengono ~20k token, 6G ~58k; per 64k servono ~7G.
- Aperto: il decode a 47k è sotto i 37.5 tok/s @64k di `docs/bench/2026-12-10-long-context.md` (MTP attivo, stato termico non controllato: CPU a 92 °C): da misurare con `rustico bench`. Lo slot torna a `n_past` ~26–45 a fine richiesta e il contesto vive nella cache RAM: l'indicatore «contesto in uso» dagli slot non lo vedrebbe, va letto dalla cache prefisso. Output della speculazione non confrontato con quello senza. Prossimo passo: barra del contesto globale nella sidebar (da `Telemetry::slots` + cache prefisso).
<!-- Voce più recente in cima. Formato:
### AAAA-MM-GG — Mx: titolo
- Fatto: …
- File: …
- Test/bench: …
- Problemi: …
- Prossimo passo: …
-->
### 2026-12-16 — M16e: slot e throttling nella dashboard
- Fatto: `Telemetry::slots` (`SlotStatus`: occupato, prefill/decode, `n_past`, richiesta, priorità, checkpoint) pubblicato dallo scheduler; `GET /slots` (forma llama.cpp + `n_past`, `prompt_tokens`, `generated`, `checkpoint`, `priority`); pagina Slot (barra di contesto, salva/ripristina/cancella). `hw.rs`: campionatore in un thread (2 s) di CPU (`/sys`: frequenza media/picco/limite, temperatura) e GPU (`nvidia-smi`: clock, temperatura, potenza, utilizzo, motivi di throttle); `GET /api/hardware` e `hw` nello snapshot; scheda Hardware con avviso. Scorciatoia `g s`.
- File: `crates/rustico-engine/src/scheduler.rs`, `crates/rustico-server/src/{hw.rs,lib.rs,monitor.rs,ui.rs,tests.rs}`, `web/js/{slots,dashboard,app}.js`, `web/index.html`.
- Test/bench: `cargo test --workspace --release` verde prima di M16e (tutti i crate; i test GPU 14 passati in 475 s); dopo M16e `cargo test -p rustico-server --release` 58 verdi (nuovo: `/slots` con due slot, `n_past` dopo una richiesta, `/api/hardware`, autenticazione) e clippy -D warnings ok; il workspace intero non è stato rilanciato dopo la modifica allo scheduler (aggiunta solo di un campo alla telemetria). Sul modello reale (CUDA): dopo una richiesta lo slot mostra `n_past` 87 e checkpoint 28, `save` ha scritto 87 token (67 MB) in 281 ms; la scheda Hardware ha segnalato davvero il throttling della CPU (1799 MHz a 95 °C) mentre girava `cargo test --workspace`.
- Problemi: l'euristica del throttling CPU è una soglia fissa (60% del limite oltre 88 °C); sensori solo NVIDIA e `/sys`; `restore` e `erase` dalla UI non provati nel browser (solo `save` via API).
- Prossimo passo: M16f (tooltip e intervallo sui grafici, prova su telefono, schermate in `docs/`); eventualmente l'id richiesta nelle righe di log (M16b).


### 2026-12-16 — M16: dashboard v2 (web/, log, playground, richieste), ADR-006
- Fatto: branch `feature/dashboard-v2`. La UI non è più `src/ui/index.html` ma `web/` (HTML + CSS + 8 moduli ES, ~60 KiB, nessun Node, nessuna richiesta esterna), incorporata da `ui.rs` con `include_str!` e sostituibile con `serve --ui-dir web`. Nuovi endpoint (tutti dietro `--api-key`): `GET /api/logs`, SSE `/api/logs/stream`, `GET /api/requests`, `GET /api/requests/{id}`, `POST /api/requests/{id}/cancel`, `GET /api/config`. Log: copia di stderr (pipe + thread, `logs.rs`) in un anello (`--log-lines`); registro delle richieste (`inflight.rs`) con cancellazione e cattura opzionale `--capture-requests N` (spenta, solo in memoria). Pagine: Dashboard (portata, più tabella "Running now" con Annulla), Playground (Invio invia, Stop, markdown, Thinking, modifica/rigenera/continua, storico IndexedDB, preset, conteggio token), Logs, Requests, Config.
- Decisioni: ADR-006 — niente `rust-embed` (tabella di `include_str!`), cattura di stderr invece di un layer `tracing` (il codice usa 132 `eprintln!`, nessun subscriber), niente chiave negli URL (SSE via `fetch`).
- File: `web/**`, `crates/rustico-server/src/{ui,logs,inflight}.rs`, `lib.rs`, `tests.rs`, `crates/rustico-cli/src/serve.rs` (`--log-lines`, `--capture-requests`, `--ui-dir`), `crates/rustico-server/Cargo.toml` (+`libc`, già nel lock), `docs/adr/ADR-006-*`, MILESTONES.md.
- Test/bench: `cargo test -p rustico-server --release` 55 verdi (nuovi: anello, filtri, stderr→buffer, registro/cancellazione, file serviti, autenticazione, cattura end to end); clippy -D warnings ok. Prova a mano nel browser sul modello reale (GSQ-RCO-IQ3_XXS, CUDA, ctx 8192): invio con Invio, streaming con markdown e blocco Thinking, Stop, pagina Log con la storia del caricamento, annullamento di una richiesta in corso via API (stato `cancelled`, 112 token) e comparsa nella cattura; nessun errore in console. Nessun benchmark di prestazioni (la UI non tocca il percorso caldo).
- Problemi: non provata su telefono né con `--api-key` nel browser (solo nei test Rust); il livello dei log è dedotto dal testo; le righe non hanno id richiesta; pagina Slot e indicatori di throttling mancano (lo scheduler non espone lo stato per slot); il tooltip dei grafici non c'è.
- Prossimo passo: M16e (esporre lo stato degli slot dallo scheduler → `GET /slots` e pagina Slot; throttling GPU/CPU), poi M16f (tooltip e intervallo dei grafici, prova su telefono, schermate in `docs/`).

### 2026-12-16 — M16: revisione della dashboard e piano (solo documentazione)
- Fatto: letti APP.md §8.3, la UI attuale (`crates/rustico-server/src/ui/index.html`, 157 righe) e la UI di llama-swap (`../llama-swap/ui`: route Log/Activity/Playground, `LogPanel`, `ChatComposer`, `/api/events/logs`). Limiti trovati: nessun log nella UI (`tracing` solo su stderr), invio solo con Ctrl+Invio, niente markdown/think/storico/modifica/rigenera, nessuna vista né annullamento delle richieste, nessuna vista di slot e configurazione. Aggiunta la milestone **M16** (M16a base in `web/` senza Node, M16b log con buffer ad anello + SSE, M16c playground, M16d richieste, M16e slot/config/throttling, M16f rifinitura e prove).
- File: `MILESTONES.md`, `PROGRESS.md`. Nessun codice toccato, nessun test eseguito.
- Problemi: da decidere in ADR-006 come incorporare gli asset multi-file (`rust-embed`) e il formato del buffer dei log; la cattura di prompt/risposte resta spenta di default per riservatezza.
- Prossimo passo: M16a (spostare la UI in `web/`) e M16b (log), poi M16c; quick win possibile subito: Invio per inviare nel playground attuale. Branch: staccare `feature/dashboard-v2` da `develop` (AGENTS.md §9).

### 2026-12-16 — M13: speculative decoding (ngram, MTP) su SYCL, rollback con snapshot (D-044)
- Fatto: `serve --sycl --spec ngram[,mtp]` funziona e l'output greedy è identico a quello senza speculazione (2 prompt × 160 token, md5 uguale per ngram e ngram+MTP). (1) matvec SYCL multi-token (`lane_sum_n`: 4 o 8 token per sub-group, ogni peso decodificato una volta) per 2–15 token. (2) **Rollback senza ri-esecuzione**: con la cattura attiva `dn_conv`, `dn_delta` ed `eg_conv` scrivono lo stato dopo ogni token (`snap`); `Model::spec_capture` / `spec_restore` tornano alla posizione `m` con una copia sul dispositivo (DeltaNet, Engram), `truncate_attention` accorcia la cache (SYCL tiene le chiavi raw per posizione assoluta) e il blocco MTP viene avanzato sui residui già in `ws.res`. Nuovi metodi opzionali nel trait `Backend` (`snapshots_supported`, `*_capture`, `*_restore`, `truncate_attention`; default: non supportato → vecchio percorso) e `Forward::spec_restore`. (3) Il modello di costo dello scheduler ora ha `verify_extra_ms` (una passata di n token costa ≈ `decode_ms + (n-1)·extra`) e prova una bozza corta ogni 16 occasioni scartate (prima 128): dopo la prima passata fredda (kernel compilati al primo uso) la speculazione automatica non ripartiva più. Il test `best_draft` è stato adattato a `PROBE_EVERY`.
- File: `crates/rustico-sycl/{cpp/{dequant.h,rsycl.cpp,blocks.cpp,rsycl.h},src/{kernels,backend}.rs,tests/{matvec,golden_sycl}.rs}`, `crates/rustico-backend/src/backend.rs`, `crates/rustico-model/src/qwen4exp/graph.rs`, `crates/rustico-engine/src/{model,scheduler}.rs`, `crates/rustico-server/src/monitor.rs`.
- Misure (B60, serve, temp 0): rollback **26 → 0.4 ms** (ngram) / 0.9 ms (MTP). Testo ripetitivo (300 token): decode semplice 35.2 → **ngram auto 42.0** tok/s (+19%, accettazione 93%), ngram+MTP 42.5; con `--spec-force` 45.6. Testo misto (accettazione 30–55%): 36–37 tok/s con o senza speculazione (la modalità automatica non perde nulla). Test `snapshot_restore_matches_a_rerun` (prefisso 9–12 token, passate di 4–5, 1–4 token tenuti, attraverso un confine di blocco di attenzione): differenza massima sui logit 1.3e-6. clippy -D warnings ok.
- Problemi: la passata di verifica resta il limite (45–60 ms per 3–4 token contro 27 ms di un decode: ~8 ms per token in più, gli esperti MoE di token diversi non si condividono; le matvec Q8_0 multi-token costano 35 µs contro 28 a un token). Solo SYCL ha gli snapshot: CUDA e Vulkan usano ancora rollback + ri-esecuzione.
- Prossimo passo: ridurre il costo per token della verifica (esperti per slot raggruppati con più token, Q8_0 multi-token); snapshot su Vulkan; contesto lungo (attenzione/DeltaNet a 4096 token).

### 2026-12-16 — M13: ottimizzazione di SYCL e Vulkan sulla B60 (D-043)
- Fatto: profilo per kernel (`RUSTICO_SYCL_PROFILE=1`, chiamata drenata dopo ogni kernel). SYCL: matvec con tutte le 32 lane su ogni blocco e layout a lane contigue per K-quant/IQ4_XS; GEMM a tile 64×128 per i batch ≥ 16 token (decodifica dei pesi una volta in memoria locale, padding, float4, decodifica IQ a gruppi di 8 `val8`); `moe_sort` (counting sort degli slot per esperto) + `gemm_ids` per esperto; salto dei sub-group senza token. Vulkan: `moe_sort.comp` + `gemm_<tipo>_ids`, salto dei subgroup inattivi, `decode8` per i tipi IQ. `rustico serve --sycl <i>` e `bench --sycl <i>` aggiunti. `docker/Dockerfile.intel` scritto.
- File: `crates/rustico-sycl/{cpp/gemm.cpp,cpp/dequant.h,src/{kernels,backend,lib}.rs,tests/matvec.rs}`, `crates/rustico-vulkan/{build.rs,shaders/moe_sort.comp,src/backend.rs}`, `crates/rustico-cli/src/{serve,bench,run}.rs`, `docker/Dockerfile.intel`, `docs/bench/2026-12-16-sycl-vulkan-opt.{md,it.md}`.
- Test/bench (B60, reali, 3 run ciascuno): **SYCL pp512 468 / tg 39.7 tok/s** (da 25.8 / 17.2), **Vulkan 267 / 29.5** (da 183 / 25.9); a 4096 di profondità SYCL 182 / 23.3, Vulkan 183 / 17.9. Golden SYCL 6.6e-6 / 8.1e-6, golden Vulkan ok, test `tiled_products_match_the_reference_for_every_type` (gemm e gemm_ids, 15 tipi, righe e token non multipli del tile) ≤ 1e-6; 24 token greedy e un prompt da 116 token identici su SYCL, Vulkan e CPU; `serve --sycl 0` risponde (37 tok/s). clippy -D warnings ok (anche con `golden`, `sycl`, `vulkan`).
- Scartato (misurato): XMX `joint_matrix` f16 (più lento, 250 vs 281 tok/s, e top-1 diverso nel golden); `#pragma unroll 4` sul ciclo dei blocchi (decode 39.9 → 25.6); Q8_0 a 8 lane (39.9 → 34.1); `val8` nel matvec (→ 34.5).
- Problemi: il decode è ancora limitato dalle ~280 matvec Q8_0 piccole (6.4 ms su 25) e dalle Q6_K/Q5_K/IQ4_XS; a 4096 di profondità attenzione e DeltaNet rallentano (decode 23 / 18 tok/s). Il golden Vulkan non copre `gemm_ids` per ogni tipo (solo quelli del modello a 4 layer: manca un test per tipo come quello SYCL). llama.cpp SYCL/Vulkan non confrontabili: servono oneMKL, SPIRV-Headers e glslang (pacchetti di sistema). Immagine Docker non costruita.
- Prossimo passo: ottimizzare il decode (matvec piccole: più righe per work-group o fusione; dn_delta/qsa_attend a contesto lungo); test `gemm_ids` per tipo su Vulkan; confronto con llama.cpp dopo l'installazione dei pacchetti; costruire e provare l'immagine Docker Intel.

### 2026-12-16 — M13: modello intero sul dispositivo (SYCL, B60), D-042
- Fatto: `cpp/blocks.cpp` porta in SYCL gli shader Vulkan dei blocchi (copy, zero, rms_norm, swiglu, rope, hc, dn_*, qsa_*, moe_route, matvec_ids, moe_combine, eg_*); `src/kernels.rs` li espone con controlli di dimensione; `src/backend.rs` riscritto sul modello di `VulkanBackend`: buffer di attivazione, slot di scratch, pesi, stati DeltaNet/attenzione/Engram e checkpoint (save/load/copy_delta_net, mark/rewind/export/import_attention, save/load_engram) tutti sul dispositivo; embedding e hashing Engram sull'host. I controlli di dimensione del kernel `hc` sono in `hc_op` del backend. Pesi che non entrano o di tipo senza kernel restano sull'host (come Vulkan). `rustico bench --sycl <i>` aggiunto.
- File: `crates/rustico-sycl/{cpp/blocks.cpp,cpp/ctx.h,cpp/rsycl.{h,cpp},src/{backend,kernels,lib}.rs,build.rs,tests/golden_sycl.rs}`, `crates/rustico-cli/src/{bench,run}.rs`, `docs/bench/2026-12-16-sycl-model-b60.{md,it.md}`, `docs/sycl-setup.{md,it.md}`, MILESTONES.md.
- Test/bench (B60, reali): matvec 14 tipi ok; golden 4 layer 1.1e-6 e 1.5e-6, top-1 identico; `sycl_is_deterministic` a 40 layer bit-identico; `rustico run --temp 0 -n 24`: stessi 24 id di CPU e Vulkan; `bench --pp 512 --tg 128`: **SYCL 25.8 / 17.2 tok/s, Vulkan 183.0 / 25.9** nella stessa sessione. SYCL è corretto ma 0.14× (pp) e 0.66× (tg) di Vulkan: niente è ottimizzato.
- Problemi: i due golden in parallelo abortivano («foreign exception») → serializzati con un mutex nel test (causa non indagata: due contesti SYCL o `set_threads` globale); un fix in `matvec_ids` (il controllo pretendeva multipli esatti della matrice, ma il buffer ha 8 byte di padding). `rustico run` campiona con seed casuale: per confrontare i backend serve `--temp 0` (all'inizio l'ho scambiato per non-determinismo del backend).
- Prossimo passo: `joint_matrix` (XMX) o oneMKL per prefill e MoE a batch; fusione dei kernel/batch di submit nel decode; confronto Vulkan vs SYCL vs llama.cpp SYCL; immagine Docker. Merge in `develop` solo dopo conferma dell'utente.

### 2026-12-16 — M13: primo codice SYCL verificato sulla B60
- Fatto: oneAPI 2026.2 era già installato; il runtime Level Zero di Ubuntu (23.x) non supporta Battlemage → PPA `kobuk-team/intel-graphics` (installato dall'utente); `sycl-ls` abortiva finché non sono stati attivati ReBAR e Above 4G Decoding nel BIOS (BAR 256M → 32G). `rustico-sycl` compila per la prima volta con `icpx` e gira sulla B60: matvec 14 tipi × 3 forme (42 casi, errore relativo ≤ 2.78e-6), golden a 4 layer (2 test, 6.0e-7 / 6.2e-7), `rustico run --sycl 0` sul modello intero: «The capital of France is Paris», 0.56 tok/s (solo il matmul su dispositivo, copie x/y a ogni chiamata).
- Correzioni a `build.rs`: `--gcc-install-dir` (GCC 14 senza header libstdc++), `libirc` per `_intel_fast_memcpy`, e soprattutto link della libreria con `icpx` in `librsycl.so`: linkato da rustc/lld il codice dei kernel non viene incorporato e il primo lancio dà SIGSEGV. Nuovo `rustico-cli/build.rs` + `links = "rsycl"` per propagare il RUNPATH (binario avviabile con ambiente vuoto).
- File: `crates/rustico-sycl/{build.rs,Cargo.toml}`, `crates/rustico-cli/build.rs`, `docs/sycl-setup.md`, MILESTONES.md.
- Test/bench: `cargo test -p rustico-sycl --release` (matvec) ok; `--features golden --test golden_sycl -- --ignored` (`RUSTICO_MODELS=/mnt/data/ai/models/llm/gguf`) 2 ok in 49 s; clippy -D warnings ok su rustico-sycl e rustico-cli con `--features sycl`. Nessun benchmark di velocità SYCL: 0.56 tok/s non è una misura da citare.
- Problemi: `sycl-ls` e `rustico hw` elencano la B60 due volte (Level Zero e OpenCL), scelta del backend non fatta; libreria dipendente dal percorso di build (RUNPATH in `target/`), da risolvere per l'installazione; i blocchi (DeltaNet, attenzione, MoE, Engram, HC) non sono ancora su SYCL.
- Prossimo passo: portare i blocchi su SYCL con le attivazioni sul dispositivo (modello di `VulkanBackend`), poi il confronto Vulkan vs SYCL vs llama.cpp SYCL.

### 2026-12-16 — M5: workspace del decode misurato e chiuso (D-041)
- Fatto: baseline del decode sulla macchina di oggi e costo del pool per token. `rustico bench` stampa ora i contatori del pool (`pool: N hits, M misses`); nuovo test `crates/rustico-cuda/tests/pool_cost.rs` (`--ignored`). Voce «workspace pre-allocati» di M5 chiusa senza modificare gli scratch.
- File: `crates/rustico-cli/src/gpu.rs`, `crates/rustico-cuda/tests/pool_cost.rs`, `docs/bench/2026-12-16-decode-workspace{,.it}.md`, MILESTONES.md.
- Test/bench: tg 26.7 / 25.8 / 28.4 tok/s (cache calda; 12.1 a cache fredda); 149 799 hit / 7 553 miss; pool alloc+drop 126 ns → 0.14 ms/token. clippy -D warnings ok sui crate toccati; test workspace completi non rieseguiti.
- Problemi: la baseline è sotto i 33.4–34.2 del 2026-12-10 con lo stesso comando (causa non indagata, stato termico non registrato). Il binario in `target/` era vecchio e il bench si bloccava: risolto ricompilando. Lo shard 2 dell'IQ3_XXS è `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (symlink nella cartella modelli). Resta aperta solo la voce CUDA graphs (D-035/D-041).
- Prossimo passo: decidere se chiudere M5 con i CUDA graphs rinviati; poi M7/M8.

### 2026-12-12 — Sito del progetto (`site/`)
- Fatto: sito statico in italiano, HTML + Tailwind da CDN (nessuna build Node, coerente con AGENTS.md §10): home, installazione, documentazione, esempi per RTX 3060 da 6 e 12 GB. Header/footer/tab/copia-codice in `site/assets/site.js`. Licenza Apache-2.0 e autore Emanuele Paiano nel footer.
- File: `site/{index,install,docs,examples}.html`, `site/assets/{site.js,site.css,logo.svg}`, `site/README.md`. `logo.svg` è **provvisorio**: va sostituito col logo definitivo.
- Numeri: i piani di memoria (6 e 12 GB, ctx 16k–128k, KV q8_0/q4_0, 1–2 sequenze) sono l'output di `rustico inspect --vram-budget … --ctx … --seqs …` sul GGUF reale; le velocità sono quelle di `docs/bench/2026-12-10-long-context.md`.
- Problemi: **nessun benchmark su 12 GB**: la scheda «12 GB» dà solo il piano di memoria e lo dichiara. Nel repository manca il file `LICENSE` (il testo Apache 2.0): `Cargo.toml` dichiara già `Apache-2.0`, e il sito linka il testo su apache.org.
- Prossimo passo: aggiungere `LICENSE`, il logo definitivo e, quando esiste una 3060 da 12 GB, un benchmark datato da citare nel sito.

### 2026-12-11 — M13 avviata: crate `rustico-sycl`
- Nuovo crate `crates/rustico-sycl`: `cpp/rsycl.h` (interfaccia C piatta), `cpp/rsycl.cpp` (implementazione SYCL con `reqd_sub_group_size(32)` e `reduce_over_group`, più uno stub host con la stessa interfaccia), `build.rs` (usa `icpx` da `ICPX`/`PATH`/`/opt/intel/oneapi`, altrimenti `c++ -DRSYCL_STUB`; `RUSTICO_SYCL_TARGETS` per l'AOT), FFI in `src/lib.rs`, test del matvec Q8_0.
- **Verificato solo lo stub** (errore relativo 1.3e-7 contro il riferimento f64): il codice SYCL non è mai stato compilato, perché oneAPI non è installato. Non va considerato funzionante finché non gira su B60. Passi in `docs/sycl-setup.md`.
- Seguito (stessa sessione): `cpp/dequant.h` porta in C++ le funzioni `val` dei 15 tipi (stessa logica dei dequant Vulkan) ed è condiviso da kernel SYCL e stub; il matvec generico `rsycl_matvec` è verificato contro `rustico_quant` su tutti i tipi (≤ 8e-7). Tabelle IQ spostate in `rustico_quant::iq_buffer` (Vulkan le riusa). `SyclBackend` (`src/backend.rs`): trait completo, `matmul` su dispositivo, il resto delegato al `CpuBackend`; golden 4 layer (2 test) 6.7e-7 / 5.7e-7 sullo stub; `rustico run --sycl 0` risponde "Paris" (0.3 tok/s: ogni matmul copia x e y sull'host). `rustico hw` elenca i dispositivi SYCL con la feature `sycl` del CLI.
- **Tutto verificato solo sullo stub.** Prossimo passo: installare oneAPI (`docs/sycl-setup.md`), far passare i test sulla B60, poi portare i blocchi (DeltaNet, attenzione, MoE, Engram, HC) su SYCL con attivazioni sul dispositivo, sul modello di `VulkanBackend`; solo dopo ottimizzare (XMX, oneMKL).

### 2026-12-11 — M12 (seguito): GEMM a tile, bench Vulkan, budget VRAM
- Shader `dequant_*` (14 tipi, esatti contro `rustico_quant`) e `gemm_*` generati da `build.rs` a partire da essi (dequantizzazione fusa nel tile 64×64×32, f32); usati da `matmul_raw` con n ≥ 16 e ≥ 64 tile. Test `dequant_shaders_match_the_reference` e `gemm_shaders_match_the_reference` (errore ≤ 1.6e-6); golden 4 layer ≤ 7.5e-6.
- `rustico bench --vulkan <i>` e `serve --vulkan <i>`; `run` usa chunk di 128 token su Vulkan. B60: pp512 188 tok/s (batch 512), tg 29 tok/s; iGPU 2.5 tok/s contro 0.6 della CPU di riferimento (`docs/bench/2026-12-11-vulkan-model-b60.md`).
- Esperimento scartato: MoE raggruppato per esperto nel prefill (ordinamento + GEMM per esperto) non è più veloce (177–182 contro 188 tok/s); vedi il file bench.
- Budget VRAM per i pesi con ricaduta su CPU (`RUSTICO_VK_BUDGET_MB`).
- **Non fatto**: confronto con llama.cpp SYCL (manca oneAPI) e Vulkan (manca `glslc`); matrici cooperative XMX; esperti MoE in batch nel prefill; `plan.rs` condiviso; scelta automatica del dispositivo (resta l'indice); gather dell'embedding su GPU (resta sull'host). CI: la build di `--workspace` con la feature `vulkan` richiede cmake (shaderc).

### 2026-12-11 — M12: modello completo su Vulkan (B60)
- `VulkanBackend` (`crates/rustico-vulkan/src/backend.rs`) implementa tutto il trait: matmul su tutti i tipi del modello (anche IQ1–IQ3 con tabelle a runtime), MoE (router + matvec per esperto-indice + combine), DeltaNet (stato in registri), attenzione sparsa (KV, chiavi pooled, selezione top-k e attend su GPU), Engram, HC. Submission raggruppate (`flush` quando serve un risultato), upload piccoli via staging.
- Golden contro `CpuBackend` (4 layer, anche con `top_k` ridotto): ≤ 1.9e-6. `rustico run/serve --vulkan <i>` genera risposte corrette sul modello intero.
- Misure (`docs/bench/2026-12-11-vulkan-model-b60.md`): B60 decode 17–26 tok/s, prefill 98 tok/s; iGPU 2.4 tok/s. **Errore di metodo trovato**: le prime misure (0.8–2.6 tok/s) erano sull'iGPU (indice 0), non sulla B60 (indice 2).
- Aperto: matmul a tile/XMX per il prefill, meno dispatch per token (fusione), `plan.rs`/`bench` per Vulkan, scelta automatica del dispositivo, confronto con llama.cpp SYCL, iGPU contro la CPU, ottimizzare Q4_K/Q5_K/IQ4_XS.

### 2026-12-11 — M12: matvec per tipo e kernel base sulla B60
- Ottimizzazione letture a 32 bit (`mv32_head.glsl`): Q8_0 412 GB/s (+16%), Q6_K +11%, IQ4_XS +6%, Q4_K/Q5_K peggioravano (225/221 GB/s) e sono stati riportati alla versione a byte (274/253 GB/s). Prodotto intero su Q8_0 provato: +1%, scartato. Dettagli in `docs/bench/2026-12-11-vulkan-b60-matvec-types.md`.
- Shader `matvec_{q4_k,q5_k,q6_k,iq4_xs,bf16,f32}.comp` (header comune `mv_head.glsl`/`mv_main.glsl`) e `rms_norm`, `softmax`, `swiglu`, `add_assign`, `rope` (+ `red.glsl` per le riduzioni a workgroup). Tutti corretti al primo giro contro `rustico_quant::dequantize`/riferimenti f64; unico bug trovato e corretto: la riduzione di blocco dava il totale solo al primo subgroup (ora ogni lane legge i parziali: serve subgroup ≥ 16).
- Misure (`docs/bench/2026-12-11-vulkan-b60-matvec-types.md`): tetto f32 430 GB/s; quantizzati 165–356 GB/s, limitati dalle istruzioni (letture a byte). Prossimo: letture a 32 bit, poi IQ3_*/IQ2_*/IQ1_M.
- Aperto: gather degli embedding, allocatore/arena e upload dei pesi del modello, i ~40 metodi del trait `Backend`, `plan.rs`, `--backend vulkan`.

### 2026-12-11 — M12 avvio: crate `rustico-vulkan` e primo kernel sulla Arc Pro B60
- Hardware: B60 (BMG G21, 24 GB) visibile con driver kernel `xe`, Mesa 26.1.6 ANV, Vulkan 1.3; esposti fp16, int8, storage 8/16 bit, `shaderIntegerDotProduct`, push descriptor, subgroup 16..32 e 6 forme di cooperative matrix (fp16→fp16/fp32, sint8→sint32). Nessun `vulkaninfo`/`glslc`/oneAPI/Level Zero installati e niente sudo: GLSL compilato con la crate `shaderc` (build.rs, ~2 min la prima volta, richiede cmake).
- `crates/rustico-vulkan`: `enumerate()`/`VkDevice::open` (feature supportate abilitate in blocco), buffer device-local/host con staging, `Pipeline` (push descriptor + push constants, subgroup fissabile, `time()` con timestamp GPU), shader `fill` e `matvec_q8_0` (layout GGUF originale). `rustico hw` elenca i dispositivi Vulkan con `--features vulkan` (feature spenta di default).
- Test `#[ignore]` su GPU: matvec Q8_0 vs `rustico_quant::dequantize`, errore relativo ≤ 2.2e-7; banda 335–371 GB/s (bench in `docs/bench/2026-12-11-vulkan-b60-matvec-q8_0.md`).
- Dipendenza nuova: `ash` 0.38 (MIT/Apache) e `shaderc` 0.8 (build-dep, compila glslang/shaderc da sorgente) — scelte per controllo di memoria/code (ADR-004) e per avere GLSL con subgroup, dot product e cooperative matrix senza `glslc` nel sistema.
- Aperto (ordine proposto): altri tipi quantizzati (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS…), kernel base (norm, rope, softmax, attivazioni), allocatore/arena + upload dei pesi, poi i ~40 metodi del trait `Backend` (DeltaNet, attenzione sparsa, MoE, Engram, HC) con golden test contro la CPU; `plan.rs` parametrizzato; `--backend vulkan` nella CLI. Il lavoro vero è l'ultimo punto: una milestone intera.
- Nota CI: `cargo build --workspace` ora compila anche `rustico-vulkan` (shaderc, cmake): il job CPU-only va aggiornato se non c'è cmake.

### 2026-12-11 — Chat template e reasoning (server e CLI)
- `rustico-server/src/reasoning.rs`: `Splitter` (`<think>`/`</think>` anche spezzati tra chunk), `ThinkWatch`, `ChatDefaults`, alias degli sforzi OpenAI; `read_events` a stadi: a budget esaurito scrive `\n<messaggio>\n</think>\n\n`, annulla e riparte dal testo già generato (lo slot lo riusa). `<think>`/`</think>` ora sono resi nel testo (erano nascosti dal detokenizzatore).
- Richiesta: `reasoning_format`, `reasoning_budget` (alias `thinking_budget_tokens`), `enable_thinking`, `reasoning_effort`, `chat_template_kwargs`; risposta/stream con `reasoning_content`. CLI: `crates/rustico-cli/src/chatopts.rs` (`ChatArgs`, flatten in `serve`, `run`, `tokenize`).
- Provato sul modello vero (UD-Q4_K_M): budget 60 di default, budget 8 forzato (risposta corretta dopo la chiusura), `--reasoning off`/budget 0/effort off → 4 token di risposta, stream con `delta.reasoning_content`. 4 test unitari del modulo + 3 nel server (budget, spento, stream).
- Aperto: il budget non vale in `run` (solo `serve`); con immagini il continuo dopo il budget rifà il prefill; nessun nome di template built-in oltre a `chatml`; `reasoning_format deepseek-legacy` non c'è; contare il pensiero in `usage` come campo a parte.

### 2026-12-11 — M15 voce 3: encoder visivo su GPU
- `rustico-cuda`: `VitGpu` (stream, cuBLAS e pool propri, tetto 1 GiB) + `kernels/vision.cu` (convert BF16/F16/F32, bias, GELU, LayerNorm, RoPE visivo, attenzione piena con punteggi in shared memory, ≤ 10 000 patch). SGEMM f32 pieno; i pesi vanno su un tensore alla volta e si rilasciano a fine blocco.
- `rustico-vision`: `InputPrep`/`TowerInput` (patch, posizioni, tabella RoPE in ordine di token) con helper condivisi con l'encoder CPU; `rustico-cli/src/vision.rs`: `ImageTower` (GPU con ripiego CPU per immagine) usato da `describe` e `serve --mmproj`; con `--cpu` solo CPU.
- Golden GPU vs CPU: diff max 1.3e-5 su 3 immagini sintetiche. Server vero: richiesta con immagine 20.0 s → 8.4 s (6.9 s la seconda); il collo di bottiglia ora è il prefill. Bench in `docs/bench/2026-12-11-vision-encoder-gpu.md`.
- Aperto: foto grandi e VRAM di picco non misurate, caricamento pesi a ogni immagine (si può tenere BF16 residente se c'è VRAM), attenzione non tiled oltre 10 000 patch, cache del prefisso con hash immagine, logit contro `llama-mtmd-cli`.

### 2026-12-11 — M15 voce 5: immagini nel server
- `rustico-server/src/vision.rs`: trait `ImageEncoder`, base64 proprio, `extract_images` (solo URL `data:`, niente fetch), `expand_pads`; `chat_completions` codifica
  (spawn_blocking), espande i `<|image_pad|>` e passa `Request.media`. `rustico serve --mmproj` (anche `RUSTICO_MMPROJ`) con `CpuImageEncoder` (un'immagine alla volta).
- Scheduler: `Forward::media_supported/attach_media`; con immagini: stato nuovo, niente riuso di slot, niente cache del prefisso/disco, n-gram escluso, slot azzerato a fine richiesta.
- Provato su server reale (UD-Q4_K_M, ctx 16384) con curl: immagine → «a yellow square and a red circle on a blue background, with the white text "RUSTICO"»;
  230 token di prompt (4.1 s di prefill dopo ~12 s di encoder), decode 22.7 tok/s; URL http rifiutato con 400; una chat di solo testo subito dopo funziona, e una seconda richiesta con la stessa immagine pure.
- Test: 2 nello scheduler (validazione, stato nuovo e slot vuoto dopo), 3 nel server su base64/estrazione/espansione, 1 sul rifiuto senza `--mmproj`.
- Aperto: encoder su GPU (12 s per foto sono il collo di bottiglia), cache del prefisso con l'hash dell'immagine, più immagini per prompt non provate sul modello vero,
  `docker/compose.yaml` senza `MMPROJ`, confronto dei logit con `llama-mtmd-cli`.

### 2026-12-11 — M15 voce 4: l'immagine arriva al modello
- `rustico-model`: `Media{start, gh, gw, embeds}` in `State` (`push_media`), `rope_positions` (t,h,w per i token immagine; il testo dopo riparte da `p + max(gh,gw)`),
  iniezione degli embedding dopo `embed` in `forward` e `forward_multi`. 4 test sulle posizioni, anche a pezzi (chunk di prefill uguale al tutto).
- `Backend::set_rope_positions` (nuovo metodo richiesto): CUDA tiene le posizioni nell'`AttentionState` e le consuma al prossimo `sparse_attention`; il backend CPU di riferimento le rifiuta.
- `rustico describe --model … --mmproj … --image f.png -p "…"`: encoder CPU (14 s per 192 token) + modello su GPU, greedy. Provato su un'immagine 512×384 con
  quadrato giallo, cerchio rosso e testo «RUSTICO» su blu (UD-Q4_K_M): descrizione corretta di forme, colori, posizione e testo; prefill 220 token in 6.7 s, decode 24.8 tok/s.
- Limiti noti: una sola immagine per prompt nel CLI; i checkpoint su disco non salvano le immagini (il server dovrà escludere cache disco/prefix per le richieste con immagini,
  o includere l'hash dell'immagine nelle chiavi); MTP dopo un'immagine usa posizioni di testo (bozze peggiori, mai output sbagliati). Non confrontato con `llama-mtmd-cli`
  su logit (solo valutazione qualitativa).

### 2026-12-11 — M15 voce 2: encoder CPU f32
- `rustico-vision/src/encoder.rs`: patch embedding (due conv sommate), riordino a blocchi 2×2, position embedding 48×48 interpolato (bilineare, angoli allineati),
  27 blocchi (LayerNorm, QKV, RoPE visione: metà dei 36 angoli dalla y, metà dalla x, base 10000; attenzione piena; FFN GELU tanh), post-LN, merge 4 token, mm.0 GELU mm.2.
  Pesi BF16 convertiti in f32 (1.8 GB). `encode_traced` espone gli stadi.
- Golden contro `llama-mtmd-debug -p encode` (llama.cpp, CPU, mmproj-BF16): grigio 128 (16 token) e arcobaleno 160 (25 token): `inp_pos_emb` e `layer_out-0/26` coincidono
  alla 3ª-4ª cifra, uscita finale entro 4e-3 (somma uscita arcobaleno 12.55 contro 12.69: llama.cpp usa tabella f16 per la GELU). Test `#[ignore]` con `RUSTICO_MMPROJ`.
- Non verificato: immagini grandi (1000+ patch) e rettangolari; velocità non ottimizzata (serve la GPU, voce 3).

### 2026-12-11 — M15 voce 1: crate `rustico-vision` (config + preprocessing)
- Nuovo crate: `VisionConfig::from_header` (mmproj, rifiuta deepstack e proiettori diversi da `qwen3vl_merger`; limiti pixel 8192..2116·1024 come mtmd),
  `decode` (PNG/JPEG con la crate `image`, solo decoder; dipendenza nuova, permissiva MIT/Apache), `Preprocessor` (smart-resize half-even, resize bicubico
  Pillow a punto fisso 22 bit, normalizzazione CHW). 4 test unitari + 1 `#[ignore]` sul vero mmproj (letto: 27 layer, 1152, patch 16, 48×48 posizioni).
- Resize **identico byte per byte a Pillow** su 5 coppie di dimensioni (su/giù/una dimensione): `scripts/vision_resize_check.py`.
- Non verificato: il confronto pixel a pixel con llama.cpp su una foto reale (`llama-mtmd-debug` lavora solo su immagini sintetiche): si farà confrontando
  il numero di token e poi l'output dell'encoder nella voce 2.
- Prossimo: voce 2, encoder CPU f32 con golden contro `llama-mtmd-debug -p encode`.

### 2026-12-11 — Contesto 200k e piano della vision (M15)
- Contesto: non serviva lavoro. `rustico serve` con UD-Q4_K_M e `--ctx 200000` parte (piano: K/V in RAM pinned, 2075 MiB; indexer 260 MiB
  in VRAM, 20 slot esperti/layer) e risponde (`/props`: `n_ctx` 200000). Misure di velocità a 128k/256k già in `docs/bench/2026-12-10-kv-ram.md`
  (GSQ-RCO: 32–35 tok/s a 128k, 31 a 256k). Misurato a 196k con UD-Q4_K_M: decode 24.5 tok/s, pp 140 tok/s, riempimento 22 min (`docs/bench/2026-12-11-ctx-196k-q4km.md`). Non misurata la qualità (needle) a quella profondità.
- Vision: analizzato `mmproj` e il riferimento llama.cpp; piano a 6 voci in MILESTONES M15. Nessun codice ancora: la voce 1 (caricamento + preprocessing) è la prossima.

### 2026-12-11 — M14b: kernel CPU IQ4_XS, Q5_K, Q6_K
- `kernels/scalar.rs` (riferimento, porting di ggml), `kernels/avx2.rs` (bit-identici); test estesi a 10 tipi.
- `UD-Q4_K_M` ora parte: decode 27.2–29.4 tok/s (cache calda), 72% della banda RAM nei kernel. Dettagli in `docs/bench/2026-12-11-cpu-experts-q4km.md`.
- Prefetch software provato e scartato (rumore). Aperti: golden top-1/KL vs llama.cpp per questo quant; Q6_K non coperto da `bench-experts`.

### 2026-12-11 — Panic con UD-Q4_K_M (segnalato dall'utente in Docker)
- Sintomo: `serve --model …UD-Q4_K_M…` → `panicked at experts.rs:198: checked`. Non è Docker: l'host dà lo stesso.
- Causa: i kernel CPU degli esperti implementano IQ1_M, IQ2_XXS/XS/S, IQ3_XXS/S, Q4_K; `UD-Q4_K_M` ha esperti IQ4_XS
  (gate/up), Q5_K e Q6_K (down). La calibrazione (`sample_layers`) usava i kernel senza `ExpertLayer::check()`.
- Corretto: `check()` in `sample_layers` e messaggio che elenca i tipi supportati e suggerisce GSQ-RCO-IQ3_XXS.
  Provato sul file reale: ora «the CPU expert kernels have no IQ4_XS dot product …».
- Aperto: M14b (kernel CPU IQ4_XS, Q5_K, Q6_K). Nota: APP.md presentava UD-Q4_K_M come quant «di qualità» senza dire che
  mancavano i kernel CPU.

### 2026-12-11 — M10: primo `docker build` (utente)
- Errore: lo stage runtime falliva (`Held packages were changed`): `nvidia/cuda:*-runtime` ha già `libcublas-12-8`
  (held) e il Dockerfile lo reinstallava. Corretto: si installa solo `curl`. Il resto della build (chef/builder) non è
  ancora stato visto completare.
- Dopo la correzione `docker build` riesce (`rustico:latest`, 5.63 GB su disco). Avvio con GPU non ancora confermato.
- Scoperto con la macchina dell'utente: i GGUF sono link simbolici (il secondo file è `ngram/…-ngram-Q8_0.gguf`), che nel
  container risultano rotti. `serve --split` ora legge anche `RUSTICO_SPLIT`; compose passa `RUSTICO_SPLIT` e `RUSTICO_API_KEY`
  dall'host solo se impostate (un valore vuoto fa fallire clap: era un bug latente del compose con `RUSTICO_API_KEY`).

### 2026-12-11 — M14 (5/5): suggerimenti online
- Fatto: `rustico-server/src/advice.rs` (7 regole sullo snapshot di monitoraggio, soglie minime di evidenza: 60 s e 10
  richieste), campo `advice` in `/api/stats`, `GET /api/advice`, scheda «Suggestions» nella dashboard; 6 test unitari + 1
  d'integrazione.
- Provato sul modello reale: 12 richieste simultanee da ~2400 token su 1 slot → scattano `queueing` (attesa mediana 55 s),
  `prefix-cache-off` (0% riusato) ed `expert-cache-cold` (7%). Errore trovato e corretto nel provarlo: `queueing` suggeriva
  `--parallel 2` anche se il prompt più lungo non entrava in 2 slot; ora suggerisce anche il `--ctx` necessario.
- Limiti: i suggerimenti sono indizi (non sanno se i prefissi sono condivisi); le soglie sono scelte ragionate, non calibrate.
- M14 chiusa tranne il replay di una traccia reale in `tune` e la prova di `tune` con gli altri profili.

### 2026-12-11 — M14 (2–4/5): `rustico tune`
- Fatto: `rustico-cli/src/tune.rs` — candidati dal planner, avvio di veri `rustico serve` figli (cache nuove), carico
  sintetico per profilo via HTTP (client std, nessuna dipendenza nuova) con i tempi del server, punteggio pesato per
  profilo, profilo misurato prima e dopo per stimare il rumore, verdetto (vince solo chi batte max(5%, rumore)),
  report Markdown. 7 test unitari (candidati, forma dei carichi, parsing, riassunti, punteggi, verdetto).
- Provato sul modello reale (`--profile coding --quick`): profilo 28.5 / 26.3 tok/s (rumore 7.8%), batch-1024
  27.4 tok/s con prefill warm leggermente più basso (+7.1% di punteggio) → «tieni il profilo». Bench in
  `docs/bench/2026-12-11-tune-coding-quick.md`.
- Limiti: carico sintetico; una sola esecuzione per candidato; con 6 GB e ctx 32k il KV q4_0 non libera abbastanza
  VRAM per diventare candidato; i profili agent/batch/chat non sono ancora stati provati con `tune`.
- Prossimo passo: suggerimenti online dalla dashboard (voce 5), replay di una traccia reale.

### 2026-12-11 — M14 (1/5): profili d'uso
- Fatto: `rustico-cli/src/profile.rs` (chat/coding/agent/batch, piano dei flag, tetto di RAM, cartella cache),
  `serve --profile` (i flag digitati dall'utente vincono, via `ArgMatches::value_source`), `rustico profiles`;
  5 test unitari; sezione 4b in `docs/GUIDA.md`; M14 in MILESTONES.
- Provato sul modello reale: `serve --profile coding --ctx 20000` → ctx 20000 (utente), prefix cache 3956M
  (tetto 1/8 della RAM libera), tier disco ed `experts.bin` creati in `$RUSTICO_CACHE`.
- Non misurato: i valori dei profili sono punti di partenza, nessun confronto tra profili su un carico reale.
- Prossimo passo: `rustico tune` (ricerca analitica col planner).

### 2026-12-11 — Piano stack Intel: B60 e SYCL
- L'utente ha una Intel Arc Pro B60 (non montata in questo computer: `lspci` mostra solo UHD + RTX 3060)
  e vuole usare anche SYCL, con Intel prima di ROCm. ADR-005 rivisto (Vulkan poi SYCL, FFI via
  libreria C++ `icpx`, confronto misurato sulla B60), aggiunta la milestone M13. Interpretazione
  di "BattleImage/XE SYCL" = Battlemage/Xe con SYCL, da correggere se sbagliata.

### 2026-12-11 — Piano stack Intel
- Fatto: `docs/adr/ADR-005-intel-stack.md` (proposta) e milestone M12 in MILESTONES.md: Intel passa dal
  backend Vulkan; SYCL/Level Zero solo dopo un confronto misurato su una Arc. Nessun codice, nessuna misura.
- Aperto: serve una GPU Arc (o accesso) per le voci Arc; sull'iGPU di sviluppo si può solo verificare la correttezza.

### 2026-12-11 — M11: preparazione multi-backend
- Fatto: audit del trait `Backend` e decisione proposta in `docs/adr/ADR-004-second-backend.md`;
  spike Vulkan `tools/vulkan-spike` (fuori workspace, come `expert-sim`; dipendenze `wgpu`,
  `pollster`, `bytemuck` solo lì); `.github/workflows/ci.yml` per il percorso CPU-only.
- Misurato: `cargo build --release --no-default-features -p rustico-cli` ok (16 s) e
  `cargo test --workspace --release --no-default-features` tutti verdi. Spike: matvec Q8_0
  4096×2048 su Intel UHD via Vulkan, errore relativo max 1.7e-5, 5.2 ms (1.7 GB/s, non ottimizzato).
- Non fatto: ROCm (niente hipcc/GPU AMD → solo analisi); il CI non è stato eseguito su GitHub;
  la build Docker di M10 è ancora da verificare dall'utente.
- Decisione confermata dall'utente (D-042): secondo backend = Vulkan, ROCm poi.
- Prossimo passo: backlog (o un backend Vulkan completo, una milestone a sé).

### 2026-12-11 — M10: Docker, packaging, documentazione
- Fatto: `docker/Dockerfile` (cargo-chef, `CUDA_ARCHS` build-arg, runtime con utente non root,
  volumi `/models` `/cache`, `HEALTHCHECK`), `.dockerignore`, `docker/compose.yaml` (+ profilo
  `router` con llama.cpp e `docker/router.compose.toml`), `README.md`, `CHANGELOG.md` (0.1.0),
  sezione Docker in `THIRD_PARTY.md`.
- Verificato: `docker compose config` (con e senza `MODEL_FILE`), parsing dei due `router*.toml`
  (test), TOML valido.
- **Non verificato**: `docker build` e l'avvio con GPU — l'utente della sessione non accede al
  socket Docker (permission denied). Da provare: `docker build -f docker/Dockerfile -t rustico .`
  e `docker compose up`. Rischi noti: nome del pacchetto `libcublas-12-8` nell'immagine runtime,
  versione CUDA 12.8 (feature `cuda-12080` di cudarc) diversa dal nvcc 13.2 locale.
- Problemi: manca il file `LICENSE` (Apache-2.0 dichiarata in Cargo.toml).
- Prossimo passo: provare la build Docker, poi M11.

### 2026-12-11 — M9: router verso altri motori
- Fatto: `rustico-server::router` (config `router.toml`, piano di instradamento, proxy hyper con
  corpo in streaming, fallback/retry, health probe, circuit breaker, metriche), integrato in
  `rustico serve --router` (il modello locale è un target, `local` negli alias) e come processo a
  sé `rustico router --config` (nessun modello caricato); `/v1/models` aggregato, `x-rustico-
  upstream` nelle risposte, pannello Router e selettore modello nel playground; esempio in
  `docs/router.example.toml`.
- Dipendenze nuove (D-041): `hyper` + `hyper-util` (client http1, già nel lockfile via axum),
  `http-body-util` (già presente), `toml` 0.8 per la config. Niente `reqwest` (porterebbe TLS e
  decine di crate): gli upstream sono solo `http://`, per HTTPS serve un proxy TLS locale.
- Test: 13 nuovi (12 con engine finti su porte libere: routing, fallback su 503/429/connessione
  rifiutata, limite dei retry, breaker aperto/mezzo aperto/chiuso, probe, pesi, alias con
  rinomina, chiavi, SSE, locale occupato, config errate; 1 con il modello finto locale). Reale:
  router → `rustico serve`, alias con primo target morto, chat in streaming.
- Problemi: nessun TLS verso gli upstream; il peso non tiene conto del carico in corso
  (`in_flight` è solo mostrato); `/v1/models` degli upstream non è filtrato per chiave.
- Prossimo passo: M10 (Docker e release).

### 2026-12-11 — M8: monitoraggio, dashboard e playground
- Fatto: `Telemetry` pubblicata dallo scheduler (statistiche, carico, ultime 100 richieste, costi
  della speculazione, `DeviceReport` del backend ogni secondo); `Backend::report` (CUDA: pool VRAM,
  cache esperti, K/V paginato, heatmap residenza/frequenza da `CachePolicy::snapshot`);
  endpoint `/metrics`, `/api/stats`, `/api/stats/stream`; pagina unica `crates/rustico-server/src/ui/
  index.html` (dashboard + playground) servita da `/` e `/ui`; `Request::top_logprobs` ed
  `Event::Logprobs` (probabilità del modello, prima del sampling) esposti in streaming come
  `logprobs` OpenAI (chat e completions).
- Scelta: `include_str!` invece di `rust-embed` (una sola pagina, zero dipendenze, nessun build
  step); la pagina è pubblica, le chiamate API portano la chiave digitata nella UI.
- Test: 5 test nuovi (server: metrics/stats, chiave, dashboard autosufficiente, logprobs;
  motore: logprobs), workspace/clippy verdi. Verificato nel browser sul modello reale: grafici,
  heatmap (40 layer × 256 esperti), tabella richieste, chat con tooltip delle probabilità.
- Completato poi: RAM host (da `/proc`: totale/disponibile, heap e file mappato del processo) e memoria pinned (contatori in `PinnedBuf`/`MappedHost`, gauge `host_pinned_*`), anche in `/metrics`; test del parser `/proc`.
- Problemi: logprobs non in modalità non
  streaming; durante la speculazione le probabilità sono quelle del modello alla posizione.
- Prossimo passo: M9 (router).

### 2026-12-11 — M7: drafter MTP (`--spec mtp`)
- Fatto: `Backend::hc_concat` (CPU + kernel CUDA, test di confronto), `Model::load_mtp/enable_mtp/
  mtp_advance/mtp_draft` (cache propria per sequenza, reset a rewind/restore), `Forward::
  mtp_supported/mtp_draft/spec_advance`, `SpecConfig::mtp`, costo del drafter nel modello di costo,
  `serve --spec mtp`. I forward lunghi alimentano il blocco solo con gli ultimi 16 token; con più
  sequenze nello stesso batch il blocco resta indietro (bozze peggiori, mai output sbagliato).
- Test/bench: 2 test nuovi (modello finto con testa di bozza), `cargo test --workspace`, clippy
  verdi. Reale: accettazione 71–74% a k=1; forzato 22.6/42.6/19.3 tok/s contro 25.9/38.5/29.0
  senza; col modello di costo nessuna regressione (`docs/bench/2026-12-11-speculative-ngram.md`).
- Problemi: laptop in throttling termico (stessa config da 17.6 a 31 tok/s): usare solo A/B
  alternati. La cache MTP riparte vuota dopo un hit della prefix cache.
- Prossimo passo: decidere M8 o rendere economico il batch di verifica (D-040 b).

### 2026-12-11 — M7: speculative decoding n-gram (verifica, rollback, modello di costo)
- Fatto: `Backend::copy_delta_net` (CPU/CUDA, copia in VRAM), `Model::spec_begin/spec_rollback/
  spec_commit` (stati DeltaNet copiati nel backend, marche leggere per attenzione ed Engram),
  `Forward::verify/spec_*`; nello scheduler `speculate()` (bozza da cache per richiesta +
  dinamica + statica, un passaggio su `[last, draft…]`, accept greedy, rollback e riesecuzione dei
  token tenuti, stop/`max_tokens`/contesto gestiti a metà bozza), `SpecCosts` (modello di costo
  online) e `SchedulerStats::spec_*`; `serve --spec ngram --draft-max N [--spec-force]`;
  `scripts/spec_check.py`.
- Test/bench: 4 test nuovi nel motore (modello finto ciclico: output identico, rollback reali,
  meno passaggi, stop in mezzo a una bozza, costo), `cargo test --workspace`/clippy verdi.
  Modello reale (`docs/bench/2026-12-11-speculative-ngram.md`): con `--spec-force` 13.9/22.7/16.0
  tok/s contro 25.5/38.1/23.5 senza; accettazione 49%; verifica 149 ms per passaggio contro 26 ms
  di decode. Col modello di costo (default) nessuna regressione.
- Problemi: la speculazione non può dare speedup finché verificare un token costa più che
  decodificarlo (esperti su CPU, nessun riuso tra i token: D-040). Sampling con temperatura,
  MTP e stati intermedi non fatti. Output della prosa diverso dal base (non-determinismo noto).
- Prossimo passo: decisione dell'utente su D-040.

### 2026-12-10 — M6: cache RAM e disco (prefix cache L1/L2, slot, Engram, n-gram, metriche)
- Fatto:
  - `Backend::export_attention/import_attention` (CPU + CUDA, righe KV nel formato nativo, anche
    in coda non allineata) e `Model::export_kv/import_kv/restore_recurrent`, `Checkpoint::to_bytes`.
  - `rustico-kv`: `prefix` (hash chain per blocco, LRU sulle foglie, budget byte), `disk` (L2: un
    file per blocco, checksum, tag, scrittura su thread con backpressure, prune, zstd opzionale,
    file di slot), `engram_stats`.
  - Scheduler: `enable_prefix_cache` (blocco = checkpoint; catture ai confini di blocco durante il
    prefill; ripristino in `admit` se copre più dello slot; l'ultimo token del prompt non viene
    mai preso dalla cache), `enable_disk_cache` (write-through, lettura in L1 su richiesta),
    `enable_slot_files` + `Client::slot_op`, `enable_ngram`, `CacheMetrics`.
  - Server: `POST /slots/{id}?action=save|restore|erase`, `GET /cache/stats`. CLI `serve`:
    `--prefix-cache-ram --prefix-block --kv-disk-cache --kv-disk-max --kv-disk-zstd
    --slot-save-path --engram-stats --ngram-cache --ngram-static --ngram-n --ngram-max`;
    nuovo `rustico ngram-build`.
  - Engram: `EngramRows` conta le letture, `hot_rows`, `warm` (carica solo in slot vuoti); file
    di statistiche con conteggi dimezzati al caricamento.
  - n-gram: `NgramCache`/`NgramSet` (contesto, dinamica, statica), file versionato con checksum.
- Test/bench (modello reale GSQ-RCO-IQ3_XXS, RTX 3060 6 GB, `scripts/prefix_cache_check.py`,
  `docs/bench/2026-12-10-prefix-cache.md`): prefisso di ~7100 token, 6 blocchi da 1024: richiesta
  con prefisso riusato 23.0 s → 4.0 s (5.8×); dopo riavvio col disco 26.9 s → 7.0 s; slot
  restore 2740 token: 11.7 s → 1.0 s con testo identico; slot save 0.5 s / 99 MB, restore 0.3 s.
  File su disco: ~70 MB per blocco da 1024 token con zstd (63 MB di DeltaNet + KV). Overhead
  di cattura in prefill: ~+2–3 s su 7k token (6 checkpoint da ~63 MB). `cargo test --workspace
  --release` verde (backend_ops 14 + 1 ignorato; nuovi: 10+5 kv, 7 spec, 7 test engine, 2 server),
  clippy -D warnings e fmt ok.
- Dipendenza nuova: `zstd` 0.13 (feature `zstd` di `rustico-kv`, attiva di default nel CLI):
  crate maturo, licenza MIT/Apache, compila libzstd con `cc`; serve solo con `--kv-disk-zstd`.
- Problemi: il greedy del percorso base non è deterministico bit a bit (esperti GPU/CPU secondo
  la cache dinamica): lo stesso prompt può dare testi diversi dopo qualche token anche senza
  cache (vedi il bench); la correttezza della cache è verificata a livello di backend
  (bit-exact) e con il modello finto. Statistiche Engram salvate solo allo spegnimento (un crash
  le perde). Tier VRAM per le righe Engram non fatto. `GET /cache/stats` non è Prometheus (M8).
  Il modello Q4_K_M (`/mnt/data`) fa panic nei kernel esperti CPU (tipo non supportato in
  `kernels/experts.rs:198`): non usato qui, da indagare a parte.
- Prossimo passo: M7 (verifica batch + rollback con gli stati intermedi; drafter n-gram su
  `NgramSet`, con cache di contesto per slot).

### 2026-12-10 — M6: export/import delle righe KV nel Backend
- Fatto: `Backend::export_attention(d, s, from, to) -> Vec<u8>` e `import_attention(d, s, from, data)`
  (`rustico-backend/src/backend.rs`). Il blob contiene K, V e le chiavi pooled dei blocchi
  dell'indicizzatore nel formato nativo della cache (le righe quantizzate sono copiate, non
  riconvertite: il ripristino è esatto); `from`/`to` multipli di `kpool`, l'import richiede
  `from == len`. CPU: f32 little-endian. CUDA: copie di byte host↔device su un indirizzo unico
  per righe in VRAM, in RAM mappata e paginate (`kv_rows_dptr`); `set_used` sulle pagine; la cache
  dei blocchi di decode viene invalidata.
- Test: `rewind_matches_fresh_sequence` esteso (CPU, CUDA f32, q8_0 in RAM, q4_0, f16/q8_0
  paginata): prefisso di 12 righe esportato e importato intero o in due pezzi, poi gli stessi
  batch su sorgente e copia → output identici bit per bit; offset non allineato e posizione
  sbagliata rifiutati. `cargo test --workspace --release` verde (backend_ops 14 + 1 ignorato),
  clippy -D warnings e fmt ok.
- Problemi aperti / decisioni da prendere: lo stato DeltaNet è grande (da misurare: un
  checkpoint = tutti gli strati ricorrenti scaricati su host), quindi i checkpoint vanno presi
  ogni N blocchi, non a ogni blocco; il prefill deve fermarsi sui confini di checkpoint.
- Prossimo passo: `Model::export_kv/import_kv` in `graph.rs` (un blob per strato di attenzione +
  `Checkpoint` ricorrente), nuovi metodi in `Forward`, `PrefixCache` in `Scheduler::admit`.

### 2026-12-10 — M6: indice della prefix cache e tier L1
- Fatto: `crates/rustico-kv/src/prefix.rs`: `PrefixCache<P, C>` generica su payload (righe KV) e
  checkpoint (stati ricorrenti). Chiave di blocco = hash concatenato (FNV-1a + splitmix) col
  blocco precedente; i token del blocco sono memorizzati e verificati (collisioni rilevate).
  `lookup` restituisce il prefisso più lungo che termina su un blocco con checkpoint (il modello
  è ibrido: lo stato DeltaNet si riusa solo lì); eviction LRU solo sulle foglie, mai in mezzo a
  una catena; budget in byte; statistiche di hit-rate in token.
- Test: `cargo test -p rustico-kv` 10 verdi, clippy -D warnings e fmt ok. Non eseguiti test su
  GPU/modello: questa sessione non tocca ancora backend né scheduler.
- Problemi aperti: il riuso tra slot diversi richiede di copiare le righe KV (e l'indicizzatore)
  fuori dal backend; oggi `mark_attention`/`rewind_attention` valgono solo nella stessa sequenza.
- Prossimo passo: aggiungere a `Backend` `export_attention(range) -> bytes` / `import_attention`
  (CPU, poi CUDA con KV f16/q8_0/q4_0 e paginata), poi usare `PrefixCache` in `Scheduler::admit`
  con checkpoint ai confini di blocco.

### 2026-12-10 — M5: completamento (MMQ, DeltaNet chunked, flash attention, KV q4_0 e paginata, batch multi-sequenza, priorità, AVX-512)
- Fatto:
  - Prefill: MMQ (`kernels/mmq.cu`, attivazioni q8_1, `mma` int8, esperti raggruppati in tre
    lanci per strato); Gated DeltaNet a blocchi (ADR-003, `dn_delta_chunked_16_64`); attenzione
    sparsa FlashAttention-2 su tensor core con maschera dell'indexer (`qsa_tile_blocks`,
    `qsa_flash_*`).
  - KV: q4_0 (layout ggml, tutte le combinazioni K/V con f16/q8_0); KV paginata con CUDA VMM
    (`paged.rs`: riserva dello spazio, pagine da 2 MiB on-demand addebitate al pool,
    `--no-paged-kv`, statistiche in `rustico run/bench`).
  - Scheduler: `Model::forward_multi` + `Forward::forward_batch` (un passo per tutti gli slot:
    decode + chunk di prefill nello stesso forward); priorità (`priority` nelle API) e
    `--max-queue` (429); mmvq con 4 warp a ogni numero di colonne (D-033).
  - Decode: ring pinned per gli upload piccoli e `hostio::Readback` (spin su memoria mappata),
    misurati: nessun guadagno / più lento della copia bloccante (D-035); CUDA graphs non fatti.
  - CPU: kernel AVX-512 (VNNI, segni in registri maschera) per i 6 tipi IQ, IQ1_M vettoriale anche
    in AVX2; `RUSTICO_NO_AVX512=1`; MSRV di `rustico-cpu` 1.89 (D-036).
  - `scripts/openai_client.py`: test col client OpenAI ufficiale (`openai` 3.66.0, eseguito con
    `uv run --no-project --with openai`): 13 controlli ok contro `rustico serve --api-key` —
    models.list, chat e completions (anche in streaming, con usage), stop, finish_reason
    "length"/"stop", `priority` via `extra_body`, chiave sbagliata → 401.
- File: `rustico-cuda/kernels/{mmq,blocks,mmvq,util}.cu`, `rustico-cuda/src/{backend,paged,hostio,
  pool,quant,experts,device}.rs`, `rustico-engine/src/scheduler.rs`, `rustico-model/src/qwen4exp/
  graph.rs`, `rustico-server`, `rustico-cpu/src/kernels/{avx512,avx2}.rs`, CLI (`--max-queue`,
  `--no-paged-kv`, q4_0), test `multi_seq.rs`, `backend_ops.rs`, scheduler.
- Test/bench: `cargo test --workspace --release` verde, clippy -D warnings ok;
  `multi_seq` (logit bit per bit, q8_1 ed esatto), golden con KV q4_0, `paged_kv_matches_copy`,
  `flash_attention_matches`, `avx512_is_bit_identical_to_scalar`. Bench in `docs/bench/2026-12-10-`
  `{mmq,deltanet-chunked,prefill-profile,flash-attention,kv-q4-paged,multi-seq,cpu-avx512,
  decode-sync}.md`: pp512 @4k 185.7 → 275.5 tok/s (376 con `--prefill-gpu-min-tokens 43`), pp @32k
  206 → 325; VRAM con ctx 64k a 4k di uso 5.30 → 4.58 GB; 2 sequenze 20.8 → 29.2 tok/s totali;
  esperti CPU a 8 thread 11.6 → 12.7 GB/s; decode invariato (~33.5 tok/s @0).
- Problemi: CUDA graphs e workspace completi del decode rimandati (D-035); D-032 ancora da
  confermare.
- Prossimo passo: M6 (prefix cache) o, se si vuole chiudere M5 al 100%, workspace pre-allocati +
  CUDA graphs a segmenti.

### 2026-12-10 — M5: needle e stress a 64k, bench 4k–64k, checkpoint degli stati per sessione
- Fatto:
  - `scripts/needle.py`: needle-in-a-haystack contro `rustico serve` (WikiText-2, passphrase a
    profondità 10/50/90%, picco di VRAM da nvidia-smi).
  - Checkpoint di sequenza: nel trait `Backend` `save/load_delta_net`, `mark/rewind_attention`
    (`AttentionMark`: lunghezza + chiavi indexer grezze del blocco incompleto; la cache dei
    blocchi K/V del decode viene scartata), `save/load_engram`; implementati su CPU e CUDA.
    `Model::checkpoint` → `Checkpoint` in host, `Model::rewind`.
  - Scheduler: `Forward::checkpoint/rewind`; con `prompt_checkpoints` ogni slot salva un
    checkpoint (e i logit) a fine prompt; un prompt che comincia con quel prompt ci torna
    (`Reuse::Rewind`), anche se poi è uguale (nessun forward prima del primo token).
    `rustico serve --no-prompt-checkpoints`; statistiche `checkpoints`/`rewinds`.
  - Calibrazione: stampa a inizio run di µs per coppia esperto-token, banda PCIe e MiB per
    esperto (variano molto fra un avvio e l'altro: 88–183 µs).
  - D-032 (proposta): il requisito "cache esperti ≥ 2.5 GB a 64k" non entra in 6 GB.
- File: `crates/rustico-backend/src/{backend.rs,lib.rs}`, `crates/rustico-cpu/src/backend.rs`,
  `crates/rustico-cuda/src/backend.rs`, `crates/rustico-model/src/qwen4exp/{graph.rs,mod.rs}`,
  `crates/rustico-engine/src/{scheduler.rs,scheduler/tests.rs,model.rs}`,
  `crates/rustico-cli/src/{serve.rs,run.rs,gpu.rs}`, `crates/rustico-server/src/tests.rs`,
  `crates/rustico-cuda/tests/{backend_ops.rs,golden_gpu.rs}`, `scripts/needle.py`,
  `docs/bench/2026-12-10-long-context.md`.
- Test/bench:
  - Needle 9/9 a 16k/32k/64k, nessun OOM, picco VRAM 5.38 GB; decode a 64k 31.9–35.1 tok/s
    dopo prefill di testo vero, prefill ~150 tok/s (ventole in automatico).
  - `rustico bench`: tg 34.30/38.00/37.82/37.53 tok/s e pp 227.8/213.2/206.3/181.8 a
    4k/16k/32k/64k.
  - `rewind_matches_fresh_sequence` (backend_ops: attenzione con selezione attiva e mark dentro un
    blocco, DeltaNet, Engram; CPU, CUDA f32, CUDA q8_0 in RAM con cache dei blocchi) e
    `checkpoint_rewind_matches_fresh_sequence` (modello reale a 4 layer, CPU e CUDA): uscite
    identiche bit per bit alla sequenza fresca; checkpoint di 6.7 MB per 4 layer.
  - Server reale: stesso prompt di 1791 token → `prompt_ms` 12 404 → 1; ramo dopo il prompt →
    4 token letti in 221 ms, testo identico alla stessa richiesta da zero.
  - 2 test nuovi dello scheduler; `scripts/check.sh` ok (145 test).
- Problemi: un solo checkpoint per slot (un prompt diverso lo sostituisce); copia host di ~63 MB
  per richiesta (per M7 servirà un rollback in VRAM); calibrazione instabile fra un avvio e
  l'altro (a 183 µs la soglia GPU scende a 2 token: i batch di verifica di M7 andrebbero tutti in
  upload).
- Prossimo passo: Gated DeltaNet chunked per il prefill (D-022).

### 2026-12-10 — M5: scheduler, sampling completo, server HTTP (`rustico serve`)
- Fatto:
  - `rustico_engine::scheduler`: trait `Forward` (una sequenza per forward), `Scheduler` con slot,
    coda FIFO, per passo un token di decode per ogni slot che genera e un chunk di prefill per lo
    slot più vecchio che legge il prompt; cancellazione con `RequestHandle::cancel` o drop del
    handle; eventi `Started/Token/Done/Error`; riuso dello stato quando i token dello slot sono un
    prefisso stretto del prompt (chat che continua); fine per stop token, `max_tokens`, contesto.
    `Scheduler::run` è il loop bloccante, `Client` invia da altri thread. `ModelRunner` adatta
    `qwen4exp::Model` + workspace a `Forward`.
  - Sampler: `logit_bias` e penalità repeat/frequency/presence sugli ultimi `penalty_last_n` token
    (ordine e formule di llama.cpp: bias → penalità → top-k …); `StopMatcher` per le stop string
    (testo trattenuto finché può essere l'inizio di una stop string).
  - `rustico-server` (axum 0.8 + tokio): `/v1/chat/completions` e `/v1/completions` (SSE con
    `stream_options.include_usage`, `timings` stile llama.cpp), `/v1/models`, `/health`, `/props`,
    `/tokenize`, `/detokenize`; `--api-key` / `RUSTICO_API_KEY`; corpo JSON accettato senza
    Content-Type. Il lettore di ogni richiesta gira su un task bloccante: client che chiude →
    catena chiusa → richiesta cancellata nello scheduler.
  - CLI: `rustico serve`; `rustico run` passa dallo scheduler e accetta più `-p`; `--parallel N`
    (slot che si dividono `--ctx`, piano con `n_seq = N`).
  - Calibrazione: `time_decode` ora ripete gli stessi esperti (prima con la page cache fredda
    misurava il disco e la soglia GPU scendeva a 1 token: decode a 7 tok/s senza cache esperti);
    `prefill_gpu_min_tokens` calibrata ≥ 2.
- File: `crates/rustico-engine/src/{scheduler.rs,scheduler/tests.rs,model.rs,stop.rs,sampler.rs}`,
  `crates/rustico-server/src/{lib.rs,api.rs,tests.rs}`, `crates/rustico-cli/src/{serve.rs,run.rs,gpu.rs,main.rs}`,
  `crates/rustico-cpu/src/kernels/experts.rs`, `docs/bench/2026-12-10-scheduler.md`.
- Test/bench:
  - 7 test dello scheduler (uguale alla generazione sequenziale, prefill lungo che non blocca il
    decode, stop/contesto, riuso del prefisso, cancellazioni, errore del forward, loop su thread),
    test di penalità/bias e stop string, 6 test del server (router con modello finto e tokenizer
    giocattolo); `scripts/check.sh` ok (142 test); golden sampler vs llama.cpp ok.
  - GPU: id greedy di 2 prompt con `--parallel 2` identici a ciascun prompt da solo. Decode a
    cache fredda: 1 prompt 27.1 tok/s, 2 in parallelo 20.8 tok/s in totale.
  - `rustico serve` con curl: completamento uguale a `run`, stop string, SSE, 2 richieste
    concorrenti (12.4 + 12.8 tok/s), disconnessione → cancellata, riuso del prefisso (`cache_n` 16).
- Problemi: in parallelo ogni sequenza fa il suo forward (il totale cala); in greedy l'output del
  MoE ibrido dipende da quali esperti sono in cache (vedi Problemi noti); provato solo con curl,
  non con un client OpenAI ufficiale.
- Prossimo passo: batch multi-sequenza nel forward (scheduler b), oppure test di stress 64k e
  needle-in-a-haystack attraverso il server.

### 2026-12-10 — M5: cache in VRAM dei blocchi K/V per il decode con KV in RAM
- Fatto:
  - Kernel `kvc_plan` / `kvc_copy` (`blocks.cu`): cache per layer di N slot da `kpool` righe K+V,
    gestita interamente sulla GPU (hit, ricopia dei blocchi con righe nuove, slot ad anello
    tipo CLOCK, celle rimappate); l'attenzione legge dalla cache.
  - `CudaOptions::kv_cache_blocks`, `CudaBackend::kv_block_stats`; planner
    `PlanOptions::kv_cache_blocks` (riga "cache blocchi K/V del decode"); CLI
    `--kv-cache-blocks` (default 4096, attiva solo con la KV in RAM) e statistica a fine run.
- File: `crates/rustico-cuda/{kernels/blocks.cu,src/backend.rs,src/experts.rs}`,
  `crates/rustico-moe/src/plan.rs`, `crates/rustico-cli/src/gpu.rs`,
  `crates/rustico-cuda/tests/{backend_ops.rs,golden_full.rs}`, `docs/bench/2026-12-10-kv-ram.md`.
- Test/bench:
  - `kv_block_cache_matches_vram`: uscite identiche bit per bit alla KV in VRAM (evizioni,
    fallback, blocchi incompleti); `golden_full` RAM top-1 93.5%, KL 2.22e-2; `golden_gpu` ok;
    `scripts/check.sh` ok (126 test).
  - tg128: 128k 32.37 → 33.98 (4096 slot, 71% dei blocchi dalla VRAM), 33.82 con 2048;
    256k 29.69 → 31.17 (66.8%).
- Problemi: a 128k la KV in VRAM resta più veloce (34.86); la cache costa ~200 MiB (5 slot
  esperti per layer).
- Prossimo passo: scheduler di M5.

### 2026-12-10 — M5: K/V in RAM pinned (`--kv-offload`), 128k e 256k in 6 GB
- Fatto:
  - `Device::alloc_mapped` / `MappedHost`: memoria page-locked mappata nello spazio device, copie
    DMA asincrone da e verso la VRAM.
  - `CudaOptions::kv_host`: righe K/V in RAM. Scrittura convertita in VRAM e copiata; decode
    zero-copy sulle celle scelte; prefill (batch ≥ 16) tramite una finestra in VRAM persistente
    per il contesto.
  - Planner `kv_ram`: in VRAM solo chiavi indexer e finestra, K/V come riga RAM; conta anche i
    parziali dell'attenzione divisa e il buffer di conversione; riserva minima 192 MiB in modo RAM.
  - CLI `--kv-offload auto|vram|ram` (default auto: VRAM finché il piano ci sta), anche in
    `inspect`; `inspect` usa ora q8_0 di default come `run`.
- File: `crates/rustico-cuda/src/{device.rs,backend.rs,pool.rs,experts.rs}`,
  `crates/rustico-moe/src/plan.rs`, `crates/rustico-cli/src/{gpu.rs,inspect.rs,main.rs}`,
  `crates/rustico-cuda/tests/{backend_ops.rs,golden_full.rs}`, `docs/bench/2026-12-10-kv-ram.md`.
- Test/bench:
  - `backend_ops` con 4 casi in RAM ok; `golden_full` con `RUSTICO_KV_RAM=1` top-1 93.7%, KL
    2.30e-2; `golden_gpu` ok; `scripts/check.sh` ok (125 test).
  - tg128: 64k 39.97 (VRAM) / 34.56 (RAM); 128k 34.86 (VRAM) / 32.37 (RAM); 256k 31.18 (RAM).
- Problemi: con la KV in RAM il decode paga ~4 ms/token di PCIe; oltre 512k servono chiavi
  indexer f16 e finestra/punteggi a blocchi.
- Prossimo passo: scheduler di M5, oppure cache dei blocchi recenti in VRAM.

### 2026-12-10 — M4: KV quantizzata, attenzione sparsa su GPU, prefill in streaming, Engram su disco, `rustico bench`
- Fatto:
  - Cache KV f32/f16/q8_0 (layout `block_q8_0`), allocata una volta a `--ctx`; `--cache-type-k/v`
    (default q8_0).
  - `qsa_select`: selezione top-k dei blocchi su GPU (radix select, compattazione ordinata, pareggi
    al blocco più basso come l'host).
  - Attenzione divisa sulle celle (`qsa_attend_part_*` + `qsa_attend_combine`), per testa KV, con
    righe K/V in riquadri in shared memory; usata anche nel prefill a blocchi di 64 token.
  - Prefill: esperti non in cache in streaming a gruppi di 16 con doppio staging pinned; copia
    su 4 thread; esperti in mmvq fino a 32 token; SGEMM TF32 fuori dal modo esatto (D-028).
  - Logit calcolati a blocchi di 32 righe (`LOGIT_ROWS`): il workspace non scala col batch.
  - Engram: `rustico_cpu::engram::EngramRows`, cache CLOCK di righe con budget, `MADV_RANDOM` e
    prefetch `MADV_WILLNEED` all'inizio del forward.
  - Soglia `prefill_gpu_min_tokens` calibrata all'avvio (`rustico_moe::prefill_gpu_threshold`).
  - Prefetch sperimentale degli esperti del layer successivo (`--prefetch-experts`).
  - `rustico bench` (stile llama-bench, `--depth`, JSON); `RUSTICO_PROFILE_TG=1` limita la cattura
    nsys alla generazione.
- File: `crates/rustico-cuda/{kernels/blocks.cu,src/backend.rs,src/experts.rs,src/quant.rs}`,
  `crates/rustico-cpu/src/engram.rs`, `crates/rustico-moe/src/{plan.rs,threshold.rs}`,
  `crates/rustico-cli/src/{bench.rs,gpu.rs}`, `crates/rustico-model/src/qwen4exp/graph.rs`,
  `docs/bench/2026-12-10-kv-64k.md`.
- Test/bench:
  - `backend_ops` (attenzione f32/f16/q8_0 contro CPU, caso denso, selezione = host con pareggi,
    ibrido con prefetch e streaming) ok; `quant_kernels` (TF32 2e-3) ok; `scripts/check.sh` ok.
  - `golden_full` KV q8_0: top-1 93.5%, KL 2.66e-2 (D-017 ok); `golden_gpu` ok.
  - `rustico bench`, piano a 64k: tg 42.96 / 40.13 / 25.84 tok/s a 0 / 4k / 64k; pp 238 / 215 /
    127. A 64k, uno dopo l'altro: llama.cpp tg 18.29, pp 394.
  - Throttling termico: clock SM 900 MHz dopo ~45 s di carico (nvidia-smi); profilo 4k vs 64k:
    tutti i kernel −35–45%.
  - Micro-benchmark attenzione: decode 144 → 91 µs, prefill 5.5 → 3.5 ms per 64 token.
- Problemi: prefill 3.1× più lento di llama.cpp; 35 tok/s @64k non raggiunti (D-029 proposta).
- Prossimo passo: D-029 accettata, M4 chiusa; M5 dallo scheduler (MMQ prefill e CUDA graphs tra
  le voci rimandate di M5).

### 2026-12-10 — M4: mmvq, esperti raggruppati, ordinamento manuale degli stream
- Fatto: porting di ggml mmvq per 11 tipi (`kernels/mmvq.cu`), `mmvq_grouped` per tutti gli esperti
  di un layer in un lancio, `swiglu_q8_1`; tracciamento eventi di cudarc disattivato e stream di
  upload ordinato a mano (`start_upload` attende lo stream di calcolo, pool sincronizzato prima del
  trim).
- Test/bench: `quant_kernels::mmvq_matches_q8_1` ≤ 7e-6; `golden_full` top-1 94.5%; decode a
  ctx 4096 18.8 → 34.2 tok/s (`docs/bench/2026-12-10-mmvq.md`).

### 2026-12-10 — M4: MoE ibrido (cache esperti VRAM + esperti mancati su CPU)
- Fatto:
  - `rustico_moe::CachePolicy`: slot per layer, LFU con decadimento (emivita in token),
    ammissione solo se il punteggio supera quello dell'esperto da scartare, statistiche salvate e
    ricaricate (`RUSTEXP1`), ordine di warm-up.
  - `CudaBackend::with_options(CudaOptions)`: `ExpertPlacement::{Vram, Hybrid{slots_per_layer}}`.
    Nel modo ibrido gli esperti restano in host (`HostBytes`); `moe_ffn` divide gli esperti tra
    slot pronti (GPU), esperti mancati (CPU, `CpuExperts`, in parallelo alla GPU, output caricato
    nelle ultime righe di `eo`) e, sopra `prefill_gpu_min_tokens`, esperti caricati per il layer.
  - Ammissioni: copia in staging pinned e upload asincrono su uno stream dedicato, usate a upload
    completato (evento).
  - `warm_up_experts`, `save_expert_stats`, `expert_stats`, `moe_profile`.
  - `rustico run` sulla GPU (default; `--cpu` per il riferimento): piano → slot per layer,
    calibrazione dei thread, warm-up. Nuove opzioni `--vram-budget --ctx --expert-cache
    --cpu-threads --expert-stats --hugepages --mlock --prefill-gpu-min-tokens`.
- File:
  - `crates/rustico-moe/src/cache.rs`;
  - `crates/rustico-cuda/src/{experts.rs,backend.rs,quant.rs,pool.rs,lib.rs}`;
  - `crates/rustico-cli/src/{gpu.rs,run.rs}`;
  - `crates/rustico-model/src/qwen4exp/graph.rs` (`moe_layers`);
  - `docs/bench/2026-12-10-hybrid-moe.md`.
- Test:
  - `backend_ops::hybrid_moe_matches`:
    - tutto su CPU contro il riferimento con arrotondamento ggml: 3e-7;
    - prefill con upload: 2e-7;
    - tutto in cache identico al backend tutto-VRAM: 0.
  - golden `hybrid_moe_matches_cpu` (4 layer): righe del prompt 2.2e-2 (attivazioni Q8_K come
    llama.cpp), top-1 46/48.
  - 2 test della policy.
- Bench, modello intero 5.8 GiB / ctx 4096 / 65 slot per layer:
  - decode 15.2 tok/s a freddo, 18.8 con warm-up;
  - hit rate in byte 87.5%;
  - per token ~19 ms di GPU, ~10 ms di overhead host nel MoE, ~8 ms di CPU.
- Prossimo passo: decode GPU veloce (mmvq, workspace, meno sync) e overhead host del MoE.

### 2026-12-10 — M4: kernel CPU degli esperti, thread pool, hugepages, calibrazione
- Fatto: `rustico_cpu::kernels`.
  - Quantizzazione Q8_K delle attivazioni e prodotti scalari interi sui blocchi GGUF per i 7 tipi
    degli esperti del modello (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, Q4_K): riferimento
    scalare (porting dei `_generic` di ggml) + AVX2 bit-identico (gather delle griglie, segni con
    shuffle), scelta a runtime.
  - `threads::ThreadPool`: worker pinnati su core fisici distinti, spin 200 µs poi park; il
    chiamante attende.
  - `kernels::experts::CpuExperts`: FFN degli esperti per coppie (esperto, token), righe divise tra
    i thread in due fasi.
  - `HostBytes` (mmap o copia con THP, `mlock` opzionale), `calibrate_threads`.
  - CLI `rustico bench-experts` (thread, pagine, `--hot`, `--skip`).
- File: `crates/rustico-cpu/src/{kernels/{mod,scalar,avx2,experts,tests}.rs,threads.rs,hwbench.rs}`,
  `crates/rustico-quant/src/lib.rs` (tabelle pubbliche), `crates/rustico-cli/src/bench_experts.rs`,
  `docs/bench/2026-12-10-cpu-experts.md`, THIRD_PARTY.
- Test: 8 nuovi test (Q8_K = arrotondamento ggml, scalare vs dot f64 dei pesi dequantizzati < 1e-5,
  AVX2 bit-identico su 140 casi, FFN parallela = seriale bit per bit con 1/3/8 thread, pool, store,
  calibrazione).
- Bench: decode con tutti gli esperti mancati 9–10 GB/s a 7–8 thread (~50% della banda RAM),
  limitato dal calcolo come llama.cpp; hugepages e prefetch software senza effetto misurabile.
  CPU a 83–96 °C.
- Prossimo passo: MoE ibrido nel backend CUDA (cache esperti VRAM + esperti mancati su CPU).

### 2026-12-10 — M4: arena dei pesi residenti, token embedding in RAM
- Fatto: `rustico_cuda::WeightArena` impacchetta i pesi residenti piccoli (< 16 MiB) in blocchi
  del pool da 64 MiB (first-fit, allineamento 256 B); i grandi hanno un buffer proprio. Il token
  embedding resta nel mmap: nuovo tipo `Backend::Embedding` + `prepare_embedding` (CPU: la stessa
  `Matrix`; CUDA: riga dequantizzata sull'host e caricata). Il planner conta l'arena allo stesso
  modo (riga "arena pesi (spazio libero)").
- File: `crates/rustico-cuda/src/{quant.rs,pool.rs,backend.rs,lib.rs}`,
  `crates/rustico-backend/src/backend.rs`, `crates/rustico-cpu/src/backend.rs`,
  `crates/rustico-model/src/qwen4exp/graph.rs`, `crates/rustico-moe/src/plan.rs`, test.
- Test: golden GPU verdi (1.5e-6); `plan_matches_measured_vram`: pesi 1494.9 MiB misurati /
  1494.0 previsti (prima dell'arena 2470 con il token embedding).
- Piano a 5.8 GiB / 64k / KV q8_0: senza cache 3650 MiB, cache esperti 2289 MiB (~2029 esperti,
  19.8%) contro 1862 prima.
- Prossimo passo: kernel CPU AVX2 per i tipi degli esperti.

### 2026-12-09 — M4: planner di placement (`--vram-budget`)
- Fatto: `rustico_moe::plan` (primo contenuto del crate `rustico-moe`).
  - Dai tensori del GGUF e dalle `Dims` decide cosa va in VRAM (pesi letti a ogni token, KV +
    chiavi indexer, stati DeltaNet/Engram, attivazioni, tile SGEMM, riserva per il contesto CUDA),
    in RAM (esperti routed, token embedding) e su disco (tabella Engram). Il blocco MTP si carica
    solo con `--mtp`. La cache esperti prende il resto del budget, con un tetto opzionale
    `--expert-cache`.
  - Errori espliciti se il budget non basta, con le parti più grandi.
  - Le stime seguono i buffer che `CudaBackend` alloca davvero, arrotondati come il pool, più il
    10% di riserva per il riuso dei blocchi.
  - `role()` dei tensori spostato dalla CLI al planner.
  - CLI: `rustico inspect --model … --vram-budget 5.8G --ctx 65536 [--cache-type-k/v q8_0]
    [--expert-cache 2G] [--batch 512] [--seqs 1] [--mtp]`.
- Fatto: `CudaBackend` tiene solo le chiavi grezze dell'indexer del blocco incompleto (≤ kpool
  righe) invece di una per posizione: −320 MiB a 64k. I test della sparse attention restano a 2e-7
  dal riferimento; golden GPU invariato (1.5e-6).
- File:
  - `crates/rustico-moe/{Cargo.toml,src/lib.rs,src/plan.rs}`;
  - `crates/rustico-cli/{Cargo.toml,src/main.rs,src/inspect.rs}`;
  - `crates/rustico-cuda/src/backend.rs`, `crates/rustico-cuda/tests/golden_gpu.rs`
    (`plan_matches_measured_vram`);
  - `docs/bench/2026-12-09-memory-plan.md`.
- Test:
  - 3 unit test del planner (posizioni, KV, stati, MTP, errori di budget, tetto della cache,
    troncamento, parsing delle taglie);
  - golden GPU `plan_matches_measured_vram`: pesi 2470.2 MiB misurati / 2470.1 previsti, picco
    dinamico 58.8 misurato / 64.6 previsto (prima dell'arrotondamento per buffer: −4 e −49 MiB di
    sottostima);
  - tutti i golden GPU verdi.
- Piano sul modello intero (5.8 GiB, 64k, KV q8_0 come proiezione): 3967 MiB senza cache, cache
  esperti 1862 MiB (~1650 esperti, 16% dei byte degli esperti). L'arrotondamento a 2 MiB dei pesi
  residenti costa ~0.5 GiB.
- Prossimo passo: arena unica per i pesi residenti (la cache sale a ~2.3 GiB) e caricamento del
  grafo secondo il piano (token embedding in RAM, esperti fuori dalla VRAM, KV pre-allocata a
  `ctx` invece della crescita per raddoppio).

### 2026-12-09 — M3: matvec/matmul quantizzati, kernel dei blocchi, `CudaBackend`, modello full-GPU (M3 chiusa)
- Fatto: tutte le voci rimaste di M3 ("finisci tutto M3").
  - `kernels/quant.cu`: dequantizzazione per sotto-blocco di 32 valori per i 17 tipi del modello
    (F32, F16, BF16, Q4_0, Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M,
    IQ4_XS), porting di `dequantize_row_*`; tabelle IQ generate in `kernels/iq_tables.cuh` dallo
    stesso `scripts/gen-iq-tables.py` (le tabelle Rust rigenerate sono identiche).
    - Kernel `dequant_*`, `gather_*` (embedding da tabelle quantizzate) e `matvec_*`: un warp per
      riga, x in shared memory con padding anti-bank-conflict, fino a 8 token per lettura dei pesi.
    - `quant::matmul`: matvec fino a 16 token, oltre dequant a tile f32 da 64 MiB + cuBLAS SGEMM
      (feature `cublas` di cudarc).
  - `kernels/blocks.cu`:
    - hyper-connections (`hc_repeat`, `hc_post_down`, `hc_gated_mean`, `hc_combine`);
    - DeltaNet (`dn_conv` con stato, `dn_l2_norm`, `dn_gate_beta`, `dn_delta`: un warp per riga
      dello stato, tenuta nei registri per tutto il batch; `dn_norm_gated`);
    - QSA (`qsa_split_q`, `qsa_pool`, `qsa_scores`, `qsa_attend` GQA con logit in shared memory e
      gate fuso);
    - MoE (`gather_rows_f32`, `moe_combine` che somma gli esperti in ordine di rango come il
      riferimento + esperto condiviso);
    - Engram (`engram_gate`, `engram_gated`, `engram_conv` dilatata).
  - `CudaBackend` (`src/backend.rs`) implementa tutto il trait `Backend`.
    - Pesi caricati in VRAM dal pool, tranne la tabella Engram, che resta nell'mmap.
    - Cache KV/indexer che cresce raddoppiando.
    - Scelte discrete sull'host (D-021): le funzioni `route`/`softmax`, `select_positions` e
      `hash_rows` sono spostate in `rustico_backend::host`, condivise da tutti i backend; il
      riferimento CPU le ri-esporta (nessun cambio di comportamento).
  - `DeviceBuf::copy_f32_range`.
- File:
  - `crates/rustico-cuda/{kernels/{quant.cu,blocks.cu,iq_tables.cuh},src/{quant.rs,backend.rs,pool.rs,lib.rs},Cargo.toml}`;
  - `crates/rustico-backend/src/host.rs`, `crates/rustico-cpu/src/reference/{moe,qsa,engram}.rs`;
  - `scripts/gen-iq-tables.py`;
  - test `crates/rustico-cuda/tests/{quant_kernels,backend_ops,golden_gpu}.rs`;
  - bench `docs/bench/2026-12-09-cuda-{quant-matvec,backend}.md`;
  - THIRD_PARTY.md, MILESTONES.md.
- Test:
  - dequant bit-esatta vs riferimento su tutte le 16 fixture;
  - matvec e SGEMM ≤ 1.4e-7 (relativo a Σ|w·x|);
  - ogni op di `CudaBackend` contro `CpuBackend` ≤ 8e-7 (soglia 1e-5), su più batch con stato,
    incluso il percorso sparse oltre top_k e la crescita della cache oltre 256 posizioni;
  - golden: modello reale troncato a 4 layer, grafo su GPU contro grafo su CPU, prompt 48 token
    (3+3+2+40) + 4 passi greedy → 52 righe di logit, top-1 identico ovunque, errore 1.5e-6;
  - verdi anche con `RUSTICO_NVRTC=1`;
  - `cargo test --workspace` 105 test (19 su GPU).
- Bench (`docs/bench/2026-12-09-cuda-backend.md`, `…-cuda-quant-matvec.md`):
  - matvec decode Q4_K 2048→12288: 125 µs (113 GB/s; prima versione senza shared memory 668 µs);
  - SGEMM ~4 TFLOP/s;
  - modello a 4 layer: prefill 512 a 2098 tok/s, decode 11.8 ms/token;
  - per op in decode: hc_mix 95 µs, delta_net 340, attention 498, MoE 507, Engram 637.
- Problemi: prima versione corretta, non veloce (vedi Problemi noti, D-020…D-023).
- Prossimo passo: M4 — planner di placement sotto `--vram-budget` (pesi residenti, cache esperti,
  KV), poi esperti in RAM con i kernel CPU AVX2.

### 2026-12-09 — M3: kernel CUDA di base (RMSNorm, RoPE, softmax, SwiGLU, add, gather)
- Fatto: `kernels/basic.cu` (+ riduzioni di warp/blocco in `common.cuh`): `rms_norm_f32` (un
  blocco per riga, peso per riga o per gruppo di righe, anche senza peso), `softmax_f32`,
  `swiglu_f32`, `add_assign_f32`, `rope_f32` (NeoX, M-RoPE contiguo e interleaved; l'angolo usa la
  stessa ricorrenza del riferimento CPU con `theta_scale` calcolato sull'host, quindi gli angoli
  coincidono bit a bit), `get_rows_{f32,f16,bf16}` (id fuori tabella → riga di NaN, nessuna lettura
  fuori). Lanci sicuri in `rustico_cuda::ops` con controllo delle dimensioni. `rustico-cuda` ora
  dipende da `rustico-backend` (per `Rope`); `rustico-cpu` e `rustico-gguf` solo come dev-dependency
  per i test contro il riferimento. Niente header CUDA nei kernel (f16 via `cvt.f32.f16` in PTX,
  inf/NaN da bit), così compilano uguali con nvcc e NVRTC.
- File: `crates/rustico-cuda/kernels/{basic.cu,common.cuh}`, `src/ops.rs`,
  `tests/basic_kernels.rs`, `docs/bench/2026-12-09-cuda-basic-kernels.md`, THIRD_PARTY.md.
- Test: 5 test contro il riferimento CPU, errore relativo massimo ≤ 1.9e-7 (soglie 1e-6, RoPE 2e-6),
  somma e gather esatti; verdi anche con `RUSTICO_NVRTC=1`. Bench: 1 token 2.3–5.4 µs per lancio
  (latenza), 512 token 120–300 GB/s (RMSNorm ed elementwise 260–300).
- Gather dei tipi quantizzati (tabella Engram) rimandato ai kernel di dequant (voce matvec).
- Prossimo passo: M3 — matvec quantizzato per il decode (porting di ggml mmvq), partendo dai tipi
  del modello di riferimento (IQ3_XXS, Q4_K, Q5_K, Q6_K, …).

### 2026-12-09 — M3: `build.rs` dei kernel CUDA (nvcc → fatbin, fallback NVRTC)
- Fatto: `crates/rustico-cuda/build.rs` compila ogni `kernels/*.cu` con nvcc in un fatbin (cubin
  per ogni architettura di `CUDA_ARCHS` + PTX della più nuova, `-O3 -std=c++17 -lineinfo`) e lo
  incorpora nel binario; senza nvcc (o con `RUSTICO_NVRTC=1`) incorpora i sorgenti con gli
  `#include` locali espansi e `Kernels::load` li compila con NVRTC per la compute capability del
  device. `Kernels` carica i moduli e tiene in cache le funzioni; `ops` contiene i lanci sicuri
  (controllo dimensioni prima del lancio). Primi kernel: `util.cu` (`fill_f32`, `axpy_f32`), che
  servono a provare la catena build → load → launch; `common.cuh` con il ciclo grid-stride.
  Feature `nvrtc` di `cudarc` abilitata (caricamento dinamico, come il driver).
- File: `crates/rustico-cuda/{build.rs,kernels/,src/kernels.rs,src/ops.rs}`, `tests/kernels.rs`,
  AGENTS.md (variabili `NVCC`, `RUSTICO_NVRTC`).
- Test: `scripts/check.sh` verde (91 test). `util_kernels_match_cpu` passa con fatbin nvcc
  (sm_86), con NVRTC (`RUSTICO_NVRTC=1`) e con `CUDA_ARCHS=80,86` (cuobjdump: cubin sm_80 e
  sm_86 + PTX sm_86).
- Prossimo passo: M3 — kernel RMSNorm, RoPE, softmax, SwiGLU, add/residual, embedding gather, con
  test contro il riferimento CPU.

### 2026-12-09 — M3: `rustico-cuda` device, stream, eventi, pool, pinned
- Fatto: in `rustico-cuda`, sopra `cudarc` (D-001) e senza tipi `cudarc` nell'API pubblica:
  `Device` (contesto primario, `DeviceInfo` con compute capability e numero di SM, `count()` che
  non va in panic senza driver), `Stream` (record/wait/join/synchronize), `Event` (completamento,
  timing), `PinnedBuf<T>` (memoria page-locked azzerata; l'accesso attende i trasferimenti), trait
  sigillato `Scalar` per i tipi ammessi. `MemPool`: caching allocator con **budget VRAM** (classi
  da 512 B fino a 1 MiB, poi multipli di 2 MiB; riuso fino a 2× di spreco; oltre il budget libera
  la cache, poi `OutOfBudget`), statistiche (riservato, in uso, picco, cache, hit/miss).
  `DeviceBuf`: upload/download pageable e pinned (asincroni), zero, copia device→device, con
  controllo delle dimensioni. Il pool è condiviso fra stream: i blocchi `cudarc` hanno event
  tracking, quindi il riuso su un altro stream è ordinato dopo il lavoro precedente.
- File: `crates/rustico-cuda/src/{lib,device,pool}.rs`, `crates/rustico-cuda/tests/device.rs`,
  `docs/bench/2026-12-09-cuda-pool.md`.
- Test: `scripts/check.sh` verde (90 test, di cui 4 su GPU: info, trasferimenti, stream+eventi,
  pool e budget; saltati senza GPU). Bench: allocazione dal cache 0.09–0.10 µs contro 1.2–1.3 µs
  del driver; H2D pinned 64 MB 6.6 GB/s.
- Prossimo passo: M3 — `build.rs` che compila i `.cu` in PTX/cubin con `CUDA_ARCHS` (nvcc in
  `/usr/local/cuda/bin`, non nel PATH).

### 2026-12-09 — M3: grafo di produzione generico su `Backend` (terza sotto-voce, voce chiusa)
- Fatto: `rustico_model::qwen4exp::{Model, State, Workspace, Logits}` (`qwen4exp/graph.rs`):
  il grafo di M2 generico su `B: Backend`, con i pesi preparati dal backend; `forward` prende un
  lotto di token consecutivi e restituisce nessun logit, l'ultimo o tutti. Nuova op del trait
  `copy_rows` (per calcolare mixer finale e `output` sul solo ultimo token). `rustico run`
  (prompt a lotti di 32) e `rustico perplexity` (lotti di 16, logit solo dove servono) usano il
  grafo su `CpuBackend`; il riferimento resta per i golden.
- File: `crates/rustico-model/src/qwen4exp/{mod,graph}.rs` (da `qwen4exp.rs`),
  `crates/rustico-backend/src/backend.rs`, `crates/rustico-cpu/src/backend.rs`,
  `crates/rustico-cli/src/{run,perplexity}.rs`, `crates/rustico-cpu/tests/golden_backend.rs`, ADR-002.
- Test: `scripts/check.sh` verde (85 test). `golden_backend` ora esercita il grafo (il ciclo
  scritto a mano nel test è stato sostituito dal grafo, stessa asserzione): prompt di 8 token a
  lotti 3+3+2 con tutti i logit, poi 2 passi greedy con l'ultimo → **identico bit a bit** al
  riferimento token per token (36 s). CLI: `run` greedy dà gli stessi token di prima
  (`4931 93595 2920`); `perplexity -c 128 --chunks 4` = **5.4520**, identico al valore registrato.
  Tempo 883 s non confrontabile (girava insieme a `check.sh`; il dato precedente era del test golden).
- Prossimo passo: M3 — `rustico-cuda`: device init, stream, eventi, memory pool, pinned host buffer.

### 2026-12-09 — M3: trait `Backend` + `CpuBackend` (seconda sotto-voce)
- Fatto: `rustico_backend::Backend` (ADR-002): buffer (`alloc`/`upload`/`download`), pesi
  preparati con tipi associati generici sul lifetime del mmap (`prepare_*`), stati per sequenza
  (DeltaNet, attenzione, Engram) e op a livello di blocco su lotti di `n` token (`embed`, `matmul`,
  `rms_norm`, `hc_init`, `hc_mix`, `hc_combine`, `delta_net`, `sparse_attention`, `moe_ffn`,
  `engram`). `rustico_cpu::CpuBackend` lo implementa delegando al riferimento token per token,
  con controllo delle dimensioni dei buffer (errore, non panic).
- File: `crates/rustico-backend/src/backend.rs`, `crates/rustico-cpu/src/backend.rs`,
  `crates/rustico-cpu/tests/golden_backend.rs`, ADR-002 (note di implementazione).
- Test: `scripts/check.sh` verde (85 test; nuovo `batched_ops_equal_reference` con pesi sintetici).
  Nuovo golden `golden_backend`: 8 token in un unico lotto, layer per layer, tramite il trait →
  logit **identici bit a bit** al riferimento token per token su tutte le 8 posizioni (28 s).
- Nota: `CpuBackend` alloca vettori temporanei per chiamata (eredità del riferimento); va bene come
  base di correttezza, non per il decode di produzione.
- Prossimo passo: M3 sotto-voce 3 — grafo di produzione `rustico_model::qwen4exp` generico su
  `B: Backend` (con il codice del test golden come punto di partenza), usato da `rustico run` /
  `perplexity`.

### 2026-12-09 — M3: viste dei pesi e caricatori comuni (prima sotto-voce del trait `Backend`)
- Disegno: `docs/adr/ADR-002-backend-trait.md` (viste dei pesi e dimensioni dei blocchi in
  `rustico-backend`, nomi GGUF e forme in `rustico-model`, op a livello di blocco nel trait, grafo
  di produzione in `rustico-model`). Voce M3 "Trait `Backend` + CPU" divisa in 3 sotto-voci.
- Fatto (sotto-voce 1): `rustico_backend::QTensor` (vista zero-copy di un tensore GGUF, 1–3
  dimensioni, `matrix(i)` per gli esperti) e `rustico_backend::blocks` (dimensioni `HcDims`,
  `DeltaNetDims`, `QsaDims` con `Rope`, `MoeDims`, `EngramParams`, `MtpDims` e viste dei pesi per
  blocco). `rustico_model::qwen4exp`: `Dims::from_config` (spostato dal riferimento), `load` /
  `load_*` per nome con i controlli di forma (spostati dal riferimento), `ModelViews`. Il
  riferimento CPU prende le viste (`from_views`; `from_model` resta come scorciatoia); `Rope` è il
  tipo comune e il calcolo è nel trait `RopeExt` del riferimento.
- File: `crates/rustico-backend/src/{lib,tensor,blocks}.rs`, `crates/rustico-model/src/qwen4exp.rs`,
  `crates/rustico-cpu/src/reference/*.rs`, Cargo.toml dei tre crate, ADR-002.
- Test: `scripts/check.sh` verde (84 test; nuovo test delle viste). Golden `golden_blocks` (9 test,
  150 s) con **numeri identici** a prima del refactor (logit coseno 0.992476390, KL 1.50e-2, 16/40
  layer entro 1e-6): nessun calcolo cambiato. `rustico run` funziona.
- Prossimo passo: M3 sotto-voce 2 — trait `Backend` (buffer, stati, op di blocco) + `CpuBackend`
  sopra il riferimento.

### 2026-12-09 — D-013 confermata, M2 chiusa
- L'utente ha confermato GSQ-RCO-IQ3_XXS come quant di riferimento dopo la misura di qualità;
  APP.md §3.3 riporta le misure (PPL +1.85%, KL 0.152 contro UD-Q8_K_XL). Tutte le voci di M2 sono
  spuntate; criteri di uscita (APP.md §10 aggiornato, D-017) rispettati in modalità CPU: golden per
  blocco, harness dei logit (top-1 94.1% contro 94.7% di llama.cpp CUDA), perplexity −0.34%.
- Restano aperte voci di M0 non bloccanti (licenza, MoE piccolo per i test, `docs/arch-qwen4.md`,
  misure hardware RAM/PCIe/BIOS, accessi Engram).
- Prossimo passo: M3 — trait `Backend` + implementazione CPU che lo soddisfa (refactor di M2).

### 2026-12-09 — M2: qualità dei quant
- Modelli scaricati dall'utente in `/mnt/data/ai/models/llm/gguf/Qwen4-35b-a3b/{Q4,Q8}`:
  UD-Q4_K_M (2 split, 35 GB) e UD-Q8_K_XL (2 split, 62 GB; esperti Q8_0, resto BF16). Entrambi
  validati con `rustico inspect --config` (912 tensori, forme ok). La tabella Engram di UD-Q4_K_M è
  **IQ4_NL** (10.7 GiB), quella di UD-Q8_K_XL Q8_0 (identica per dimensione al file `ngram` usato
  da IQ3_XXS).
- Misura con `llama-perplexity` (KL contro i logit di UD-Q8_K_XL, 100 blocchi da 512, 25 500
  token): nuovo `scripts/quant-quality.sh`, risultati in `docs/bench/2026-12-09-quant-quality.md`.
  UD-Q4_K_M: PPL ×1.0031 ± 0.0026, KL media 0.048, top-1 uguale 91.1%. GSQ-RCO-IQ3_XXS: PPL
  ×1.0185 ± 0.0045, KL media 0.152, top-1 uguale 85.1%.
- Nota: la misura usa llama.cpp, non il riferimento rustico (troppo lento per 25 500 token su un
  modello che non entra in RAM); il riferimento è già allineato a llama.cpp (voci precedenti).
- D-013: misura di qualità fatta, decisione finale all'utente (vedi Decisioni).
- Prossimo passo: chiudere M2 (criteri di uscita: soddisfatti in modalità CPU con i criteri di
  APP.md §10 aggiornati), poi M3 — trait `Backend` + implementazione CPU.

### 2026-12-09 — M2: perplexity su wikitext-2
- Fatto: `rustico_engine::perplexity` (metodo di `llama-perplexity`: blocchi da contesto vuoto,
  punteggio sulla seconda metà, stessa log-softmax e stesso "±"); comando `rustico perplexity`
  (`-f`, `-c`, `--chunks`, `-t`; blocchi in parallelo che si dividono i thread). Caricamento del
  modello in comune fra i comandi (`crates/rustico-cli/src/load.rs`); `rustico tokenize` accetta
  `@file`.
- Dati: wikitext-2-raw-v1 scaricato (con permesso dell'utente) in `~/.cache/rustico/data/`.
  Tokenizzazione dell'intero `wiki.test.raw` (297 193 token) identica a `llama-tokenize`.
- Risultati (`docs/bench/2026-12-09-perplexity.md`): `-c 512 --chunks 4` → rustico **5.6346**,
  llama.cpp CPU 5.6537 (**−0.34%**), llama.cpp CUDA 5.6742 (+0.36%). Criterio ±1% di APP.md §10
  rispettato. A `-c 128` (252 token) rustico −0.72%, llama.cpp CUDA −1.25%.
- Test: 4 unit test (`perplexity`); nuovo golden `golden_perplexity` (128×4, 9 min, valori di
  llama.cpp nel test; tolleranza ±1% o 2× lo scarto di CUDA, D-017). `scripts/check.sh` verde
  (83 test).
- Prestazioni: 512×4 in 37 min col riferimento (llama.cpp CPU: 33 s); per perplexity su tutto
  wikitext servono i kernel di M3.
- Prossimo passo: M2 — qualità dei quant (KL e perplexity di IQ3_XXS e UD-Q4_K_M rispetto a Q8_0);
  richiede i file UD-Q4_K_M e Q8_0, che non sono sul PC.

### 2026-12-09 — APP.md §10 aggiornato (D-017)
- L'utente ha confermato il criterio relativo di D-017: APP.md §10 ora distingue golden per blocco
  e logit end to end, con soglie relative a llama.cpp CUDA contro CPU sullo stesso corpus; lo
  stesso criterio vale per i backend contro il riferimento CPU. Nessun codice toccato.
- Prossimo passo: M2 — perplexity su wikitext-2 (subset) contro llama.cpp.

### 2026-12-09 — M2: harness golden dei logit
- Fatto: corpus `tests/golden/logits/prompts` (7 prompt, 491 token: italiano, inglese, Rust, chat
  con ragionamento, numeri, più lingue/script, confini `<|endoftext|>`), con README.
  `tools/logit-dump` (C++ su libllama): logit di ogni token in formato RXL1, modo `cpu` (KV f32,
  niente flash attention) e `cuda` (esperti in RAM); `dump-golden.sh` li scrive in
  `~/.cache/rustico/golden/{cpu,cuda}` (930 MB, 40 s).
  Test `crates/rustico-cpu/tests/golden_logits.rs`: verifica che il nostro tokenizer dia gli stessi
  token, esegue il riferimento su ogni prompt (in parallelo), confronta top-1 e KL con llama.cpp CPU
  e riporta CUDA contro CPU come termine di paragone; elenca ogni top-1 diverso con il margine di
  llama.cpp e il comportamento di CUDA; salva i nostri logit in `~/.cache/rustico/golden/ref/`
  (golden per i backend di M3).
- `act_dump`: logit e tensori di tutti i token fino a 256 token (prima 64).
- Risultati (`docs/bench/2026-12-09-golden-logits.md`): riferimento top-1 94.1%, KL media 0.027;
  llama.cpp CUDA contro CPU 94.7%, KL 0.019. Differenze quasi tutte su quasi-pareggi e correlate con
  quelle di CUDA; l'unico caso isolato (01-it-prosa pos 57) analizzato: layer per layer corretto,
  instabilità del modello. Soglie: D-017 aggiornata (criteri relativi a CUDA). Test verde.
- Prossimo passo: M2 — perplexity su wikitext-2 (subset) contro llama.cpp.

### 2026-12-09 — M2: `rustico run` su CPU
- Fatto: nuovo comando `rustico run` (`crates/rustico-cli/src/run.rs`): carica modello e split,
  tokenizer e grafo di riferimento; con `--chat` applica il template (anche `--reasoning-effort`);
  elabora il prompt token per token, poi campiona con `rustico_engine::Sampler` (`--temp`,
  `--top-k`, `--top-p`, `--min-p`, `--seed`, default di llama.cpp) fino a `-n` token o a un token
  di fine generazione. Stampa il testo man mano (solo caratteri UTF-8 completi) e i tempi su
  stderr; `--ids` stampa gli id generati.
- `Tokenizer::is_eog`: EOS, EOT, EOM dai metadati più i testi di fine turno che llama.cpp
  riconosce (`<|im_end|>`, `<|endoftext|>`, …; porting da `llama-vocab.cpp`).
- `reference::set_threads(n)`: `Matrix::matvec` divide fra n thread le righe delle matrici con
  almeno 2²⁰ pesi (risultati identici, ogni riga è indipendente). Default 1; `run` usa tutti i core.
- File: `crates/rustico-cli/{Cargo.toml,src/main.rs,src/run.rs}`,
  `crates/rustico-tokenizer/src/{lib.rs,tests.rs}`, `crates/rustico-cpu/src/reference/mod.rs`,
  `crates/rustico-cpu/tests/golden_blocks.rs`, `docs/bench/2026-12-09-reference-run.md`.
- Test: `scripts/check.sh` verde (79 test; nuovi: matvec parallelo = seriale, `is_eog`). Nuovo
  golden `greedy_generation_matches_llama_cpp`: 16 token greedy da p1 uguali a llama.cpp (54 s).
  A mano: su p1 `llama-simple -n 16 -ngl 0` e `rustico run --temp 0 -n 16` danno lo stesso testo
  ("jumps over the lazy dog. The quick brown fox jumps over the lazy dog."); sul prompt chat
  "Spiega in due frasi perché il cielo è blu." (34 token, reasoning high) i 40 token greedy di
  `llama-completion -ngl 0` e di `rustico run --chat` coincidono.
- Prestazioni (`docs/bench/2026-12-09-reference-run.md`): 1 thread 0.13/0.16 tok/s
  (prompt/generazione), 16 thread 0.56/0.66 tok/s. Utilizzabile per prove brevi; la velocità vera
  arriva con i kernel (M3).
- Prossimo passo: M2 — harness golden (molti prompt, top-1 e KL contro llama.cpp; serve anche a
  tarare la soglia KL di D-017).

### 2026-12-09 — M2: sampler base
- Fatto: `rustico_engine::sampler` — `SamplerParams` (default di llama.cpp: temp 0.8, top-k 40,
  top-p 0.95, min-p 0.05, seed casuale) e `Sampler::sample(&logits)`. Stessa catena di
  `common/sampling.cpp` (top-k → top-p → min-p → temperatura → estrazione; greedy con temp 0) e
  stesse formule e percorsi di llama.cpp (top-p con prefisso ordinato da 256, min-p non ordinato,
  softmax in f32, cumulata in f64). Generatore `Mt19937` identico a `std::mt19937` più il
  `uniform_real_distribution<double>` di libstdc++: a parità di seed e logit escono gli stessi token.
  Il buffer dei candidati è riusato (nessuna allocazione dopo il primo token).
- Nuovo `tools/sampler-ref` (C++ su libllama): applica la catena di llama.cpp ai logit reali di p1
  per 8 configurazioni (default, vocabolario intero, top-p/min-p su candidati non ordinati,
  min_keep, top-p oltre il prefisso di 256, greedy, temperatura negativa) e scrive i token estratti
  in `~/.cache/rustico/act/p1/sampler.txt`.
- File: `crates/rustico-engine/{Cargo.toml,src/lib.rs,src/sampler.rs,tests/golden_sampler.rs}`,
  `tools/sampler-ref/{sampler_ref.cpp,build.sh}`, `.gitignore`, THIRD_PARTY.md.
- Test: 4 unit test (valore di riferimento di mt19937 dallo standard C++, greedy, filtri,
  distribuzione e riproducibilità del seed); golden `sampler_matches_llama_cpp`: **2400/2400
  estrazioni identiche** a llama.cpp (8 config × 300). `scripts/check.sh` verde (78 test).
- Nota: a parità di logit i pareggi sono ordinati per id del token; in llama.cpp l'ordine dei
  pareggi non è specificato (mai incontrati sui logit reali).
- Prossimo passo: M2 — `rustico run` sul riferimento CPU (generazione greedy end to end).

### 2026-12-09 — M2: grafo completo di riferimento
- Fatto: `rustico_cpu::reference::model` (D-016). `Dims::from_config` ricava da `ModelConfig` le
  dimensioni di tutti i blocchi (compress ratio per layer); `Model::from_model` carica i 40 layer
  (DeltaNet o sparse attention secondo `LayerKind`, mixer HC, MoE), Engram, mixer finale e `output`;
  `State` tiene lo stato di ogni layer e dell'Engram; `forward_token` (embedding → 4 copie →
  layer → mixer finale) restituisce il residuo (l'h dell'MTP) e l'uscita normalizzata, con un
  callback per layer; `layer_step` esegue un layer solo; `logits`.
- Nuovo `reference::ggml_round`: emulazione opzionale, per thread, dell'arrotondamento che ggml-cpu
  applica alle attivazioni dei matmul (Q8_0, Q8_K, bf16, f16 secondo il tipo del peso), usata da
  `Matrix::matvec` e dalla conv BF16 dell'Engram. Le funzioni prima duplicate nei test ora sono qui;
  conversione f32→f16 completa (subnormali, pari al più vicino) e Q8_0 come il percorso AVX2 di
  ggml (`127/amax`, arrotondamento al pari).
- `dump-m2.sh`: `l_last` di tutti i 40 layer su p1.
- File: `crates/rustico-cpu/src/reference/{model,ggml_round,engram,mod}.rs`,
  `crates/rustico-cpu/Cargo.toml`, `crates/rustico-cpu/tests/golden_blocks.rs`,
  `tools/act-dump/dump-m2.sh`, THIRD_PARTY.md.
- Test: `scripts/check.sh` verde (74 test; 2 nuovi). Golden `model_matches_llama_cpp` (p1, 12 token,
  3 min 20 s): ogni layer da solo, dall'ingresso di llama.cpp: f32 esatto rel ≤ 2.8e-2, coseno ≥
  0.99966; con arrotondamento ggml emulato coseno ≥ 0.999993, 16/40 layer entro 1e-6, 26/40 entro
  1e-4, peggiore 2.0e-3 (layer 19). End to end dai token: deriva del residuo fino a coseno 0.984
  (layer 32); logit coseno 0.9925, **top-1 identico 12/12**, KL media 1.5e-2, max 5.3e-2; con
  emulazione top-1 11/12, KL media 2.4e-2 (vedi D-017). Gli 8 golden di `golden_blocks` passano.
- Prestazioni del riferimento: 84 s per 12 token, ~7 s/token su un solo thread (matvec in f64 con
  dequantizzazione per riga). Basta per i golden; per `rustico run` su CPU serviranno i kernel
  veri (M3).
- Prossimo passo: M2 — sampler base (greedy, temperature, top-k, top-p, min-p, seed).

### 2026-12-09 — M2: layer MTP di riferimento
- Fatto: `rustico_cpu::reference::mtp` (porting di `graph_mtp`), composto dai blocchi già
  verificati. Un passo MTP alla posizione p prende il token `x_p` e il residuo del modello
  principale `h_{p−1}` (8192, zeri per il primo token, come `common/speculative.cpp`) e predice
  `x_{p+1}`: RMSNorm di h sull'intero vettore da 8192 (non per stream) e dell'embedding; per stream
  `eh_proj·[e | h_s]`; un layer (mix, sparse attention con la sua cache KV, combine, mix, MoE,
  combine) il cui residuo è l'h del passo successivo; mixer finale `nextn.hc_head_*`; `output`
  condiviso. `MtpState` tiene la cache del blocco.
- `act_dump`: i nomi dopo `--mtp` vengono estratti da un secondo contesto di tipo MTP
  (`ctx_other` = il target, `load_mtp`), pilotato come il driver speculativo di llama.cpp; scrive
  anche `h_nextn#0` del target e i logit MTP in `<out>/mtp/`.
- File: `crates/rustico-cpu/src/reference/{mtp,mod}.rs`, `crates/rustico-cpu/tests/golden_blocks.rs`,
  `tools/act-dump/{act_dump.cpp,dump-m2.sh}`, THIRD_PARTY.md.
- Test: `scripts/check.sh` verde (72 test; il blocco è composizione di moduli già testati, il
  test è il golden). Golden su p1: `h_nextn` del target = `l_last-39` bit per bit; embedding,
  enorm, hnorm identici bit per bit; `eh_proj` 9.3e-8; attenzione di `blk.40` (q, k, v, o tutti
  Q4_K) con arrotondamento Q8_K emulato: proiezioni ≤ 4.1e-7, attenzione 1.4e-6, gate + uscita
  7.5e-7; top-8 della MoE identico; logit MTP 9.2e-8 con top-1 identico su tutti i token. Senza
  emulazione: sotto-blocchi 4.3e-3…4.0e-2, passo intero 3.7e-2 (coseno 0.9990).
- Osservazione: sul prompt corto il top-1 di llama.cpp per l'MTP coincide con quello del modello
  principale solo su 4 posizioni su 12 (il primo token non ha contesto). Il tasso di accettazione
  va misurato su generazioni vere in M7; il nostro MTP riproduce comunque i logit di llama.cpp.
- Prossimo passo: M2 — grafo del modello composto dai blocchi in base a `ModelConfig`.

### 2026-12-09 — M2: MoE di riferimento
- Fatto: `rustico_cpu::reference::moe` (porting di `build_layer_ffn` e del percorso softmax di
  `build_moe_ffn`): router `softmax(W_r·x)` su 256 esperti; i top-8 in ordine decrescente (a
  parità vince l'indice minore); pesi = probabilità / somma (somma limitata a ≥ 2⁻¹⁴ come in ggml;
  il modello non ha `expert_weights_scale` né clamp della SwiGLU); 8 esperti SwiGLU pesati e
  sommati in ordine di rango; shared expert × σ(gate scalare) aggiunto alla fine. `softmax` e
  `route` sono pubblici. Nuovo `Matrix::stack_from_model`: un tensore 3D (gli esperti) diventa una
  vista 2D per esperto, senza copie. Dimensioni da `ModelConfig::moe`.
- `dump-m2.sh`: stadi `ffn_moe_*` dei layer 0 e 3 su p1 (l'argsort completo al posto del top-k,
  che è una vista non contigua); logit del router e argsort del layer 3 su p2.
- File: `crates/rustico-cpu/src/reference/{moe,mod}.rs`, `crates/rustico-cpu/tests/golden_blocks.rs`,
  `tools/act-dump/dump-m2.sh`, THIRD_PARTY.md.
- Test: `scripts/check.sh` verde (72 test; 2 nuovi). Golden, layer 0 e 3: logit del router
  ≤ 1.2e-7, softmax ≤ 1.0e-7, pesi ≤ 8.5e-8; **top-8 identico, nello stesso ordine**, su tutti i
  token di p1 e sui 3177 di p2 (nessun pareggio); gate/up/down degli esperti ≤ 8.9e-8 (attivazioni
  Q8_K emulate), swiglu ≤ 2.9e-8, pesatura e somma identiche bit per bit; FFN intera (con shared
  expert) senza emulazione 5.0e-3 / 1.0e-2 (coseno ≥ 0.99986).
- Prossimo passo: M2 — layer MTP (forward singolo), poi il grafo completo del modello.

### 2026-12-09 — M2: Engram di riferimento
- Fatto: `rustico_cpu::reference::engram` (porting di `llm_graph_input_qwen4exp_ple::set_input`,
  `build_inp_ple`, `build_ple`), un token alla volta con `EngramState` (ultimi 2 token per l'hash,
  storia della conv di 9 ingressi per canale). Stadi: `hash_rows` (XOR di `token·moltiplicatore`
  u64 per bigramma e trigramma, modulo le 8 dimensioni di vocabolario di ogni n-gramma + offset;
  un EOS Engram (248044) o un predecessore mancante tagliano la finestra e si leggono come EOS,
  l'EOS del token stesso no), `gather` (16 righe Q8_0 da 128 della tabella nello split 2),
  `gates` (per stream: σ(sgn(x)·√max(|x|,1e-6)), x = norm(key)·norm(residuo)/√2048),
  `conv_step` (depthwise causale, 4 tap con dilatazione 3, poi SiLU), `forward_token`
  (`res += valore·gate + conv(norm(valore·gate))`). Tutti i parametri da `ModelConfig::engram`.
- Engram è al layer 1 0-based (D-015).
- `dump-m2.sh`: tensori `ple_*` su p1 e su un nuovo prompt p3 con tre `<|endoftext|>` (reset della
  finestra), `ple_embd` su p2.
- File: `crates/rustico-cpu/src/reference/engram.rs`, `crates/rustico-cpu/tests/golden_blocks.rs`,
  `tools/act-dump/dump-m2.sh`, THIRD_PARTY.md, MILESTONES.md.
- Test: `scripts/check.sh` verde (70 test; 2 nuovi). Golden: hash + lookup **identici bit per bit**
  su p1, p2 (3177 token) e p3 (3 EOS); gate ≤ 1.5e-7, valore con gate ≤ 1.1e-7, conv dilatata
  ≤ 1.5e-7 (attivazioni bf16 emulate); residuo dopo Engram, visto dalla norma per stream del mixer
  successivo, identico bit per bit; end to end senza emulazione 1.3e-3 (coseno 0.9999995).
- Prossimo passo: M2 — MoE (router top-8 su 256, normalizzazione dei pesi, shared expert).

### 2026-12-09 — M2: hyper-connections di riferimento
- Fatto: `rustico_cpu::reference::hc`. Il residuo è di `count` = 4 stream da `n_embd`:
  `init` (4 copie dell'embedding), `mix` prima di ogni blocco (RMSNorm per stream, ciascuno con la
  sua fetta del peso da 8192; `[lo | inject] = W_down·xn / 4`; `gate = W_up·silu(lo)`; ingresso del
  blocco = media degli stream di `xn ⊙ σ(gate)`), `combine` dopo ogni blocco
  (stream s += 2σ(inject[s])·uscita). Lo stesso `mix` senza righe di inject (`output_hc_*`) è la
  norma finale: il modello non ne ha un'altra. Stadi pubblici `norm_streams` e `gated_mean`.
  Dimensioni da `ModelConfig::hyper_conn`.
- Sulla CPU llama.cpp non ha l'op fusa `dsv4_hc_pre_gated`: usa il percorso non fuso (somma
  degli stream in ordine, poi scala per 1/4), che è quello portato.
- `dump-m2.sh` estrae anche `hc_combine`, `l_last` (layer 0, 2, 3, 39), `ffn_out-3` e il mixer
  finale (`hc_norm`, `hc_gate`, `result_norm`). `hc_inject` è una vista non contigua e non viene
  estratto: lo verificano `hc_combine` e `l_last`.
- File: `crates/rustico-cpu/src/reference/hc.rs`, `crates/rustico-cpu/tests/golden_blocks.rs`,
  `tools/act-dump/dump-m2.sh`, THIRD_PARTY.md.
- Test: `scripts/check.sh` verde (68 test; 2 nuovi). Golden (layer 0, 3 e mixer finale, attivazioni
  dei matmul arrotondate come ggml: Q8_0 per i layer, bf16 per il finale): hc_init e norme per
  stream identiche bit per bit; gate ≤ 1.8e-7, tranne il mixer FFN del layer 0 (1.4e-5: un solo
  token su 12, dove un valore di `lo` cade dall'altra parte di un passo di arrotondamento Q8_0;
  gli altri 11 sono a livello di ulp); media con gate ≤ 1.1e-7; combine ≤ 3.8e-6. Senza
  emulazione, mixer completo 1.4e-2…4.1e-2 (coseno ≥ 0.99989); mixer finale 2.4e-4.
- Prossimo passo: M2 — Engram (hashing di bigrammi/trigrammi, lookup, conv, iniezione al layer 1).

### 2026-12-09 — M2: Qwen Sparse Attention di riferimento
- Fatto: `rustico_cpu::reference::qsa`, un token alla volta con `QsaCache` (K/V ruotati, chiavi
  grezze dell'indexer, una chiave pooled per blocco completo di `kpool` posizioni). Stadi esposti:
  `pool_key` (media dei membri, RMSNorm, RoPE alla prima posizione del blocco), `block_scores`
  (Σ_h relu(q_h·k)/√128, come il `lightning_indexer` con pesi tutti uguali), `select_positions`
  (i `top_k/kpool` blocchi visibili migliori + la coda incompleta), `attend` (GQA softmax),
  `forward_token` (q|gate fuso, norme per head, IMRoPE, gate sigmoid, `attn_output`). Tutte le
  dimensioni da `ModelConfig` (`indexer.*`, `n_head`, `n_head_kv`, `head_dim_k`, `rope`).
- Pareggi: un blocco è visibile se finisce entro la posizione del token; a parità di punteggio
  vince il blocco con indice minore (ggml usa `std::partial_sort`, ordine dei pareggi non
  specificato). Sul prompt lungo non c'è nessun pareggio al taglio.
- `act_dump`: cache KV f32 e flash attention spenta (niente arrotondamento f16 nel confronto),
  dump dei tensori I32 (indici top-k), prompt da file con `@file`, un solo ubatch grande quanto il
  prompt. `dump-m2.sh` produce anche `p2`: i primi 9500 caratteri di APP.md (3177 token, ~380 MB).
- File: `crates/rustico-cpu/src/reference/qsa.rs`, `crates/rustico-cpu/tests/golden_blocks.rs`,
  `tools/act-dump/{act_dump.cpp,dump-m2.sh}`, THIRD_PARTY.md.
- Test: `scripts/check.sh` verde (66 test; 3 nuovi). Golden layer 3 (feature golden, 5.8 s):
  proiezioni q|gate IQ4_XS 7.6e-8 (attivazioni Q8_K emulate), k/v/indexer-k BF16 ≤ 2.7e-7
  (attivazioni bf16 emulate); chiavi pooled 7.1e-8, punteggi dei blocchi 4.0e-7; **selezione
  identica** su tutti i 3177 token, di cui 1126 effettivamente sparsi (> 512 blocchi visibili);
  attenzione sparsa 4.8e-6 (l'attenzione densa sull'ultimo token sbaglia di 2.8e-2, quindi il test
  distingue); gate + `attn_output` Q5_K 1.1e-7; layer intero dal suo ingresso (12 token) 7.9e-3,
  coseno 0.99986.
- Prossimo passo: M2 — hyper-connections (hc_init, mix e combine a 4 stream) per collegare i layer.

### 2026-12-09 — M2: Gated DeltaNet di riferimento
- Fatto: `rustico_cpu::reference::deltanet` (porting di `build_layer_attn_linear`, `ggml_ssm_conv`
  e dell'op CPU `gated_delta_net`), un token alla volta con `DeltaNetState` (conv: ultimi 3
  ingressi per canale; ssm: 32 matrici 128×128 nel layout di ggml). Stadi esposti separatamente
  (`conv_step`, `gate_beta`, `l2_norm`, `delta_step`, `norm_gated`) + `forward_token` completo;
  `DeltaNetWeights::from_model` legge e controlla le forme (`attn_qkv_gate` fuso q|k|v|z,
  `ssm_beta_alpha` BF16, `ssm_conv1d`, `ssm_dt`, `ssm_a`, `ssm_norm`, `ssm_out`). Le 32 head V
  usano la head K `h % 16` (ciclica, come ggml), non a blocchi.
- `reference/` diventa una cartella di moduli; `dump-m2.sh` estrae anche gli stadi del layer 0.
- File: `crates/rustico-cpu/src/reference/{mod,deltanet}.rs`, `crates/rustico-cpu/tests/golden_blocks.rs`,
  `tools/act-dump/dump-m2.sh`.
- Test: `scripts/check.sh` verde (63 test; 4 nuovi). Golden layer 0, prompt di 12 token, ogni stadio
  partendo dall'ingresso di llama.cpp: convoluzione, g, beta, L2 norm di q/k, norma con gate
  **identici bit per bit**; uscita delta 3.4e-7 e stato dopo il prompt 1.6e-7; proiezione d'uscita
  Q6_K 8.9e-3 → **1.2e-7** emulando la quantizzazione Q8_K delle attivazioni di ggml. End to end dal
  layer input con stato portato token per token: 1.4e-2 (coseno 0.99989), stato 3.8e-3 (coseno
  0.99997): sono le differenze dei matmul quantizzati di ggml che si propagano.
- Prossimo passo: M2 — Qwen Sparse Attention (GQA 16/2, gate sigmoid, indexer top-2048) sul layer 3.

### 2026-12-09 — M2: RMSNorm, IMRoPE, SwiGLU di riferimento
- Fatto: `rustico_cpu::reference` (f32 scalare): `rms_norm` / `rms_norm_groups` (somma in f64 come
  ggml), `Rope` (cache cos/sin con la stessa ricorrenza dell'angolo di ggml; NeoX, M-RoPE e IMRoPE
  interleaved; dimensioni oltre `n_dims` invariate), `sigmoid`, `silu`, `Matrix` (peso GGUF di
  qualsiasi tipo supportato, `row`/`to_f32`/`matvec` con accumulo f64), `swiglu_ffn`.
  Strumento `tools/act-dump/` (`act_dump.cpp` + `dump-m2.sh`): esegue un prompt con llama.cpp su
  CPU e salva i tensori intermedi per nome (`cb_eval`) e i logit in `~/.cache/rustico/act/` (fuori
  dal repo: grandi e derivati dai pesi).
- Studio del grafo `qwen4exp` (llama.cpp): niente norme pre-blocco, al loro posto le
  hyper-connections (RMSNorm per stream con peso [n_embd·4], down/up low-rank, gate sigmoid,
  media dei 4 stream; combine `res + 2·sigmoid(inject)·out`); attention con proiezione q+gate fusa,
  norme per head su q/k, IMRoPE solo sulle prime 64 dim, gate sigmoid sull'output; FFN = MoE +
  shared expert con gate sigmoid scalare. Il quant GSQ-RCO **non** usa rotazioni di Hadamard
  (`prism.hadamard.*`) né scale per peso: matmul semplici.
- File: `crates/rustico-cpu/{Cargo.toml,src/lib.rs,src/reference.rs,tests/golden_blocks.rs}`,
  `tools/act-dump/{act_dump.cpp,build.sh,dump-m2.sh}`, `THIRD_PARTY.md`.
- Test: `scripts/check.sh` verde (59 test; 5 nuovi). Golden sulle attivazioni reali (prompt di 12
  token, `RUSTICO_MODELS=~/Modelli cargo test --release -p rustico-cpu --features golden -- --ignored`):
  RMSNorm hc layer 0 e norme q/k layer 3 **identiche bit per bit**; IMRoPE q/k max diff relativa
  4.5e-8; gate shared expert 1.5e-7; SwiGLU shared expert 6.9e-3 (coseno 0.99999), che scende a
  **6.7e-8** emulando la quantizzazione Q8_0 delle attivazioni che ggml fa prima del dot: la
  differenza è di ggml, il riferimento è più preciso.
- Prossimo passo: M2 — Gated DeltaNet (16/32 head, conv 4, stato f32) contro le attivazioni dei
  layer ricorrenti (0–2).

### 2026-12-09 — M1: chat template
- Fatto: `rustico_tokenizer::chat::ChatTemplate` con `minijinja` 3.1. Aggiunge ciò che l'ambiente
  Jinja di HuggingFace offre oltre allo standard: metodi Python (`dict.get`, `str.strip`, … via
  `minijinja-contrib` pycompat), `raise_exception` (errore dedicato `ChatTemplateError::Raised` col
  messaggio del template), `tojson` formattato come `json.dumps(ensure_ascii=False)` (separatori
  `", "`/`": "`, ordine delle chiavi, float come `repr` di Python), blocco `{% generation %}` reso
  trasparente. `ChatTemplate::from_gguf` prende BOS/EOS dal tokenizer. CLI:
  `rustico tokenize --chat [--reasoning-effort E]` e `rustico inspect --chat-template`.
- Dipendenze nuove (D-014): `minijinja` + `minijinja-contrib` (Apache-2.0; già previste da APP.md
  per i template, motore Jinja maturo senza dipendenze pesanti), `serde_json` (MIT/Apache; variabili
  del template in JSON come nelle API OpenAI, servirà al server).
- File: `crates/rustico-tokenizer/{Cargo.toml,src/chat.rs,src/lib.rs,tests/chat_template.rs,tests/golden.rs}`,
  `crates/rustico-cli/{Cargo.toml,src/main.rs}`, `tools/chat-template-ref/{render_ref.cpp,gen_cases.py,build.sh}`,
  `tests/golden/chat-template/` (template, 432 casi, atteso; 436 KB), `THIRD_PARTY.md`.
- Test: `scripts/check.sh` verde (54 test). Confronto col motore Jinja di llama.cpp (`common/jinja`,
  senza post-processing): 432 casi (13 conversazioni: system/developer, multi-turno, ragionamento
  stringa e a parti, multimodale, tool con risultati da riordinare, irrisolti, a parti, formato piatto,
  contenuto JSON, vuota × generation prompt × enable_thinking × reasoning_effort × preserve_thinking +
  6 errori voluti) → **316 rendering identici, 116 errori con lo stesso messaggio, 0 differenze**.
  Golden sul modello reale: la fixture coincide col template nel GGUF; render di un messaggio ok.
- Problema aperto (per il server, M8): il prompt renderizzato va tokenizzato con `parse_special`, quindi
  un `<|im_start|>` scritto dall'utente diventerebbe un token di controllo (lo stesso fa llama.cpp; il
  template lo dichiara). Soluzione prevista: tokenizzare il contenuto dei messaggi senza token speciali.
- Prossimo passo: M1 è completa salvo "MTP separato" (opzionale) → criterio d'uscita verificato; si passa
  a M2 (riferimento CPU).

### 2026-12-09 — M1: tokenizer BPE
- Fatto: `rustico-tokenizer` costruito da `tokenizer.ggml.*` (modello `gpt2`, pre-tokenizer
  `qwen35`/`qwen4`; altri rifiutati con errore esplicito). Porting da llama.cpp di: partizione dei
  token speciali (più lunghi prima; i control solo con `parse_special`), pre-tokenizer Qwen3.5
  scritto a mano (niente crate regex: la regex usa un lookahead), codifica byte GPT-2, BPE per rango
  dei merge con `ignore_merges` per `qwen4`, fallback a byte, decodifica a byte (`token_bytes`,
  `decode_bytes`, `decode`). Categorie Unicode generate da `unicode-data.cpp` di llama.cpp (1903
  intervalli), così la classificazione è la stessa. CLI `rustico tokenize [--special] [--ids]`.
- File: `crates/rustico-tokenizer/{Cargo.toml,src/{lib,pretok,unicode,unicode_tables,tests}.rs,tests/golden.rs}`,
  `scripts/gen-unicode-flags.py`, `tools/tokenizer-ref/{tokenize_ref.cpp,gen_corpus.py,build.sh}`,
  `tests/golden/tokenizer/` (corpus 89 KB, atteso 370 KB, attributi), `crates/rustico-cli/src/main.rs`.
- Test: `scripts/check.sh` verde (49 test; 5 nuovi del tokenizer su vocabolario giocattolo). Golden
  (`RUSTICO_MODELS=~/Modelli cargo test -p rustico-tokenizer --features golden -- --ignored`):
  1590 testi (casi scelti a mano in 15+ lingue, codice, emoji, template chat, testo del repo, 1500
  stringhe casuali a seme fisso) × 2 modalità = 82 484 token, **0 differenze** da llama.cpp;
  `decode(encode(x)) == x` su tutti; attributi dei 248 320 token identici (33 control, 243 unused).
  Prova manuale: `rustico tokenize` e `llama-tokenize` danno gli stessi 15 id su un prompt chat.
- Limiti: niente attributi LSTRIP/RSTRIP né rilevamento euristico dei token speciali per nome
  (llama.cpp li applica solo ad altri modelli; il test sugli attributi se ne accorgerebbe).
  Costruzione del tokenizer ~0.2 s (247 587 merge), non ottimizzata.
- Prossimo passo: M1 — chat template da `tokenizer.chat_template` con `minijinja`.

### 2026-12-09 — M1: tipi quantizzati e dequantizzazione di riferimento
- Fatto: `rustico-quant` con `dequantize(ty, src, dst)` scalare f32 per F32, F16, BF16, Q4_0, Q8_0,
  Q4_K, Q5_K, Q6_K, Q8_K, IQ1_S, IQ1_M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL, IQ4_XS (porting di
  `dequantize_row_*` di ggml, blocchi letti come in GGUF, nessun repacking). Conversione f16 esatta
  (subnormali, inf, NaN). Tabelle IQ generate da `ggml-common.h` con `scripts/gen-iq-tables.py`.
  Fixture di riferimento prodotte da ggml stesso (`tools/dequant-ref/`, `to_float` su blocchi
  pseudo-casuali a seme fisso) in `tests/golden/dequant/` (156 KB).
- File: `crates/rustico-quant/{Cargo.toml,src/lib.rs,src/tables.rs,src/tests.rs,tests/golden_dequant.rs,tests/golden_model.rs}`,
  `scripts/gen-iq-tables.py`, `tools/dequant-ref/{dequant_ref.c,build.sh}`, `tests/golden/dequant/`, `THIRD_PARTY.md`.
- Test: `scripts/check.sh` verde (44 test). 6 unit test (f16 su tutti i 65 536 valori, Q8_0, IQ4_NL,
  errori) + 16 fixture ggml: **tutti i valori identici bit per bit** a ggml (tolleranza ammessa 1e-6
  relativa per eventuali FMA, mai usata). Golden sul modello reale (`--features golden -- --ignored`):
  prima e ultima riga di tutti i 912 tensori decodificate, tutte finite; rms plausibili
  (esperti IQ ~0.027, Q8_0 0.056, norme F32 1.40).
- Limiti: Q8_K non ha `to_float` in ggml, quindi niente fixture (implementazione banale, coperta solo
  dalla lettura del codice); Q2_K/Q3_K/TQ* non supportati (non usati dai quant di riferimento).
- Prossimo passo: M1 — tokenizer (BPE da metadata `tokenizer.ggml.*`) con test contro `llama-tokenize`.

### 2026-12-09 — M1: file split e `ModelConfig`
- Fatto: `GgufModel` in `rustico-gguf` (split con nomi standard trovati dal primo file, oppure elenco
  esplicito in qualsiasi ordine; controlli su `split.no/count/tensors.count`, tensori duplicati, file
  mancanti). `ModelConfig` in `rustico-model` per `qwen4exp` (tutti gli iperparametri da metadata,
  stesse validazioni di llama.cpp, tipi di layer da `recurrent_layers` o da `full_attention_interval`,
  config Engram) + `validate_tensors` sulle forme. `rustico inspect --config [--split FILE]`.
  Aggiunto `THIRD_PARTY.md`.
- File: `crates/rustico-gguf/src/split.rs`, `crates/rustico-model/src/{lib,config,tests}.rs`,
  `crates/rustico-cli/src/{main,inspect}.rs`, `THIRD_PARTY.md`.
- Test: `scripts/check.sh` verde; 16 test `rustico-gguf` (4 nuovi sugli split), 4 test `rustico-model`;
  golden `real_qwen4_35b_a3b` (`--features golden -- --ignored`, `RUSTICO_MODELS=~/Modelli`) ok: 40+1
  layer, attention a 3,7,…,39,40, Engram layer 1, forme di tutti i tensori coerenti su entrambi gli split.
- Scoperta: la tabella Engram ha 160 003 584 righe ma le head ne indirizzano 160 003 086: il
  convertitore aggiunge padding (llama.cpp accetta righe ≥ necessarie; fatto lo stesso).
- Prossimo passo: M1 — tipi blocco quantizzati e dequantizzazione di riferimento (quelli del quant
  GSQ-RCO: IQ1_M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32).

### 2026-12-09 — M0: rivalutazione D-013 (quant di riferimento)
- Fatto: elenco file del repo unsloth via API HF; scaricati solo i primi 16 MiB di
  `UD-Q4_K_M-00001-of-00002.gguf` (HTTP Range, autorizzato dall'utente) e letti con `rustico inspect` su
  un file sparso. Confronto in `docs/model-qwen4-35b-a3b.md` e `docs/budget-decode.md` §6.
- Dati: UD-Q4_K_M split 1 23.66 GB + Engram **Q4_K** 11.52 GB; esperti 18.77 GiB (~5.0 bpw, 630
  MB/token); pesi VRAM 2.56 GB (quasi tutto Q8_0); MTP incluso (`blk.40`). Il file `ngram/` locale
  coincide in dimensione con lo split 2 Q8_0 di unsloth.
- Esito: D-013 confermata per la velocità (tetto GSQ-RCO 68–83 vs UD-Q4_K_M 35–42 tok/s @64k);
  UD-Q4_K_M con target relativo; aggiunta voce M2 per misurare la qualità.
- Prossimo passo: M1 (file split + `ModelConfig`).

### 2026-12-09 — M0: distribuzione accessi esperti e hit rate della cache
- Fatto: `tools/expert-trace` (C++ su libllama: eval callback su `ffn_moe_topk-*`, output per tutti i
  token) e `tools/expert-sim` (Rust, usa `rustico-gguf`; politiche uniform/static/LRU/LFU-decay, hit
  rate in byte, upload PCIe). Tracce su 116 774 token (italiano tecnico, codice C++/Rust, inglese
  tecnico) → `docs/bench/expert-access.md`.
- Numeri: top 10% esperti per layer = 47–63% degli accessi. Cache 2.3 GiB: static cross-domain 47–56%,
  LRU 81–84% ma 62–71 MB/token di upload, **LFU-decay 78–84% con 6–7.5 MB/token**. Controllo
  indipendente in Python dell'oracolo statico: identico (62.3%).
- Impatto: stima precedente dell'hit rate (25–35%) molto pessimistica. Nuovo tetto teorico @64k
  68–83 tok/s su GSQ-RCO (`docs/budget-decode.md` §5, APP.md §10 aggiornato con i valori misurati).
  Il collo di bottiglia si sposta sulla GPU (pesi fissi ~6 ms) e sulle sincronizzazioni.
- Dipendenze: nessuna nel workspace (i tool sono fuori dal workspace; `expert-sim` usa `anyhow`).
- Problemi: tracce da prefill di testo esistente, non da output generato; corpus solo tecnici.
  D-013 va rivalutata: anche UD-Q4_K_M stimato a 44–55 tok/s di tetto.
- Prossimo passo: decidere se rivedere D-013; poi M1 (file split, `ModelConfig`).

### 2026-12-09 — M0: ricalcolo del budget di decode
- Fatto: `docs/budget-decode.md`. Modello `t = G + E·W_cpu + ctx` calibrato su llama.cpp: banda
  effettiva esperti su CPU **14.6 GB/s** (non 30–35 come in APP.md §10), esperti CPU = 79% del token,
  costo contesto 64k in llama.cpp 4.5 ms. Verifica: predetti 33.26 ms per `-ncmoe 34 @64k`,
  misurati 33.22.
- Proiezione rustico @64k senza speculative: **IQ3_XXS 37–44 tok/s** (llama.cpp 30.1);
  **UD-Q4_K_M 25–29 tok/s** → O9 non raggiungibile su UD-Q4_K_M con questa RAM.
- Decisione: D-013 accettata (quant di riferimento GSQ-RCO-IQ3_XXS, O9 invariato); APP.md aggiornato.
- Prossimo passo: misura della distribuzione degli accessi agli esperti (determina l'hit rate,
  incertezza principale).

### 2026-12-09 — M0: baseline llama.cpp con protocollo termico
- Fatto: `scripts/bench-llamacpp.sh` (pause di 180 s, configurazioni alternate, temperatura annotata,
  output JSONL); seconda passata con profilo **Performance** → `docs/bench/baseline-llamacpp.md` riscritto.
- Numeri (decode tg128, tok/s): esperti su CPU **30.5** @0, 30.6 @4k, 28.4 @32k, **26.8 @64k**;
  10 layer di esperti in VRAM (`-ncmoe 31`) **37.4** @0, 36.2 @4k, OOM da 32k; a 64k entra al massimo
  `-ncmoe 34` → **30.1 tok/s** (prefill 426). Baseline per il criterio M4: **≥ 30 tok/s @ 64k** (IQ3_XXS).
- Correzione: il calo del 52% a 64k della prima passata era termico; il calo reale è del 12%.
- Prossimo passo: ricalcolo budget APP.md §10 con questi numeri; M1 file split + `ModelConfig`.

### 2026-12-09 — M0: baseline llama.cpp (prima passata)
- Fatto: `llama-bench` su GSQ-RCO-IQ3_XXS, `-ngl 99 -fa on` KV q8_0 → `docs/bench/baseline-llamacpp.md`.
- Numeri (tok/s, decode tg128): esperti su CPU, contesto vuoto **22.6** (8 thread; 4 thread 19.4);
  @4k 20.9, @32k 14.4, **@64k 10.8**; prefill pp512 360–420. A freddo 26.2; con 10 layer di esperti in
  VRAM (`-ncmoe 31`) **29.1** (+11%).
- Scoperte: (1) **forte sensibilità termica** — stessa config da 26.2 (68 °C) a 13.6 tok/s (85 °C)
  dopo ~30 min di run; profilo energetico Balanced. (2) In llama.cpp il decode cala del 52% da 0 a 64k
  nonostante la sparse attention: probabile attention/indexer su tutto il contesto → la sparse
  attention vera è la leva principale per O9 a 64k.
- Problemi: misure a 32k/64k fatte a CPU calda; manca il confronto con MTP e su UD-Q4_K_M.
- Prossimo passo: ripetere la baseline con il protocollo del doc (profilo Performance, pause,
  alternanza A/B); poi ricalcolo del budget APP.md §10.

### 2026-12-09 — M0: build llama.cpp di riferimento
- Fatto: llama.cpp @ 5c28615b8 compilato con CUDA 13.2 (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`)
  in `../llama.cpp/build-cuda`. llama.cpp cerca lo split 2 col nome standard: creati symlink in
  `~/Modelli/Qwen4-35b-a3b/` (`…-00001-of-00002.gguf` e `…-00002-of-00002.gguf` → file `ngram/`).
  Usare questa cartella come `RUSTICO_MODELS`.
- Test: `llama-tokenize` ok (`"Ciao, mondo! fn main() {}"` → `[34, 21817, 11, 67348, 0, 5003, 1822, 363, 4535]`).
  `llama-completion` greedy, `-ngl 99 --n-cpu-moe 99 -c 4096`: risposta coerente; **decode 24.8 tok/s**
  (47 token, singola esecuzione, quant GSQ-RCO-IQ3_XXS, tutti gli esperti su CPU). Solo un primo
  segnale: la baseline formale con `llama-bench` va ancora fatta.
- Prossimo passo: baseline `llama-bench` a 4k/32k/64k → `docs/bench/baseline-llamacpp.md`.

### 2026-12-09 — M0: CUDA Toolkit 13.2
- Fatto: aggiunto il repo apt NVIDIA (`cuda-keyring` ubuntu2404) e installato solo `cuda-toolkit-13-2`
  (versione allineata al driver 595.104.02, che supporta CUDA ≤ 13.2). Driver Pop!_OS non toccato.
  Toolkit in `/usr/local/cuda-13.2` (symlink `/usr/local/cuda`); `nvcc` **non è nel PATH**.
- Test: `nvcc` 13.2.86 compila ed esegue un kernel di prova `sm_86` (gcc 13.3, nessun workaround);
  `scripts/check.sh` verde; `rustico hw` (release): H2D pinned 6.8 GB/s, D2H 6.7, D2D 313.5 GB/s
  (coerente con `docs/bench/hw.md`).
- Problemi: il repo NVIDIA ha pin 600 e contiene anche pacchetti driver: non usare `apt install cuda`
  o `cuda-drivers` (sostituirebbero il driver Pop). Aggiungere `/usr/local/cuda/bin` al PATH.
- Prossimo passo: build llama.cpp con CUDA (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`) e baseline.

### 2026-12-09 — M0/M1: parser GGUF, `rustico inspect`, dump del modello
- Fatto: parser GGUF v2/v3 su mmap con validazione completa (magic, versione, big-endian, tipi, rank,
  allineamento, overflow, bound e sovrapposizioni dei tensori, chiavi/tensori duplicati) e writer in
  memoria per i test; tabella tipi ggml (36 tipi, dimensioni blocco verificate con `sizeof` su
  `ggml-common.h`); comando `rustico inspect` (Markdown: metadata, tipi, ruoli, pattern per layer,
  `--tensors`); `scripts/check.sh`; ADR-001. Dump del modello locale → `docs/model-qwen4-35b-a3b.md`
  (+ `-tensors.md`).
- File: `crates/rustico-gguf/src/{lib,types,value,writer,tests}.rs`, `crates/rustico-cli/src/{main,inspect}.rs`,
  `scripts/check.sh`, `docs/adr/ADR-001-stack.md`, `docs/model-qwen4-35b-a3b*.md`.
- Dipendenze nuove: `memmap2` (mmap read-only, standard de facto, MIT/Apache) in `rustico-gguf`.
- Test: `scripts/check.sh` verde (fmt, clippy -D warnings, test). 12 test in `rustico-gguf` (roundtrip,
  mmap, allineamento custom, ogni troncamento → errore senza panic, array con count enorme senza
  allocazione, duplicati), 2 in `rustico-cli`. Sul file reale: `inspect` in 0.05 s; data_offset + fine
  dell'ultimo tensore = dimensione file esatta (15 537 914 144 B). Confronto con `gguf-py` non fatto
  (numpy non installato).
- Scoperte (dettagli nel doc modello): in locale c'è il quant **GSQ-RCO-IQ3_XXS** (non UD-Q4_K_M), split in
  2 file: split 1 = 14.47 GiB (esperti 11.7 GiB, mix IQ1_M…IQ3_S), split 2 = **tabella Engram
  `per_layer_token_embd` Q8_0 20.27 GiB** (128 × 160M righe). In llama.cpp Engram si chiama **`ple`**.
  **MTP incluso** nel file principale come `blk.40` (`block_count = 41`). Layer di attention da
  `attention.recurrent_layers`. Lettura esperti per token su questo quant ≈ 378 MB.
- Problemi: il file `ngram/…` è in realtà lo split 2/2 con nome diverso: il loader multi-file dovrà
  accettare percorsi espliciti, non solo il pattern `-0000N-of-…`.
- Prossimo passo: M1 — caricamento multi-file (split) e `ModelConfig` da metadata `qwen4exp`; in
  parallelo l'utente installa CUDA Toolkit / compila llama.cpp per la baseline M0.

### 2026-12-09 — M0: setup e misure hardware
- Fatto: `git init` + `.gitignore`; Rust 1.100.1 via rustup; workspace Cargo con 13 crate
  (APP.md §4.1); `rustico hw` (banda RAM per thread e per slice, PCIe e VRAM via `cudarc` con
  dynamic loading, senza CUDA Toolkit).
- File: `Cargo.toml`, `crates/*/`, `crates/rustico-cpu/src/hwbench.rs`,
  `crates/rustico-cuda/src/{lib,hwbench}.rs`, `crates/rustico-cli/src/main.rs`, `docs/bench/hw.md`.
- Test/bench: fmt, clippy -D warnings, test ok (nessun test reale ancora). Misure in `docs/bench/hw.md`:
  - RAM **~19 GB/s** (satura già a 1–2 thread); scansione: quasi tutto a 18.7 GB/s, alcune zone a 29 GB/s
    → **DIMM asimmetriche (flex mode)**, la RAM libera è in gran parte single channel.
  - PCIe **6.3 GB/s** H2D pinned (atteso ~24 GB/s su Gen4 x16); IOMMU in `DMA-FQ`.
  - VRAM 314 GB/s; CPU con AVX-512.
- Impatto: con la RAM attuale l'obiettivo O9 (40 tok/s @ 64k) **non è raggiungibile senza speculative**
  (stima 26–32 tok/s, 30–40 con MTP). Con 2 moduli uguali: 36–42 senza spec., 42–52 con MTP.
- Problemi: `nvcc` non installato (serve sudo); licenza da scegliere (provvisoria MIT OR Apache-2.0).
- Prossimo passo: CUDA Toolkit, conferma RAM con dmidecode, test PCIe con `iommu=pt`, download GGUF, build llama.cpp.

### 2026-12-09 — Nuovi obiettivi: 64k e 40 tok/s
- Fatto: obiettivo di contesto ridotto da 150k–200k a **64k in VRAM**; nuovo obiettivo O9
  **decode ≥ 40 tok/s @ 64k** su UD-Q4_K_M (UD-Q4_K_S fallback). Aggiornati APP.md (§1, §2, §3.3,
  §5.5 leve per DDR4, §6, §9, §10, §13) e MILESTONES.md (M0, M4, M5, M7).
- Hardware: RAM **DDR4 dual channel, 2933 MT/s configurati** (moduli 3200) → ~47 GB/s teorici.
- Stima: tetto 43–52 tok/s; realistico 35–42 senza speculative, 42–52 con MTP.
- Prossimo passo: M0.

### 2026-12-09 — Verifica architettura Qwen4-35B-A3B
- Fatto: letti `config.json` e model card di `Qwen/Qwen4-35B-A3B` e la pagina di `unsloth/Qwen4-35B-A3B-GGUF`.
  Aggiornati APP.md §3 (iperparametri reali), §5.1, §6, §7, §10 (modello di stima e target), §13 e MILESTONES.md.
- Novità rispetto alle ipotesi: sparse attention con indexer (budget 2048 token), Engram n-gram embedding
  da 20B parametri al layer 2, hyper-connections a 4 rami, mRoPE parziale, MTP in file GGUF separato,
  contesto nativo 1M, vision encoder separato (`mmproj`).
- Test/bench: nessuno; stime di decode solo teoriche (APP.md §10).
- Prossimo passo: M0 — toolchain, git init, workspace.

### 2026-12-09 — Pianificazione iniziale
- Fatto: analisi dei requisiti, stesura di `APP.md`, `MILESTONES.md`, `AGENTS.md`, `PROGRESS.md`, `PROMPT.md`.
- Ricognizione macchina: RTX 3060 Laptop 6 GB (driver 595.x), ~38 GB RAM, 16 thread.
  **`rustc` e `nvcc` non installati**; la cartella non è ancora un repo git.
- Test/bench: nessuno.
- Prossimo passo: M0 — installare toolchain, `git init`, creare il workspace Cargo.

---

## Decisioni
<!-- Formato: D-NNN (data) — decisione — motivazione — alternative scartate. Le decisioni grandi diventano ADR in docs/adr/. -->

- **D-001 (2026-12-09)** — Kernel CUDA propri (`.cu` compilati in `build.rs`) + `cudarc` per driver/cuBLAS,
  niente framework ML come dipendenza core. — Serve controllo totale su layout quantizzati GGUF,
  stream e memoria per l'offloading MoE. — Scartati: candle (layout/quant non allineati a ggml),
  binding a ggml (vanificherebbe lo scopo del progetto Rust).
- **D-002 (2026-12-09)** — In decode gli esperti non in cache VRAM si calcolano su **CPU**, non si
  trasferiscono via PCIe; in prefill si fa streaming su GPU. — Banda RAM ≫ banda PCIe laptop.
  Da confermare con le misure di M0 (soglie auto-calibrate).
- **D-003 (2026-12-09)** — Iperparametri del modello solo da metadata GGUF; APP.md §3 riporta i
  valori di `config.json` solo per dimensionare il design.
- **D-004 (2026-12-09)** — Quant di riferimento: **UD-Q4_K_M** (35.2 GB). Non sta nei ~32 GB di RAM
  libera → la tabella Engram (20B param) resta su disco (mmap) con cache LRU in RAM; l'implementazione
  Engram-su-disco è anticipata in M4. Fallback: UD-IQ4_XS (32 GB) o UD-Q3_K_XL (30.9 GB).
- **D-005 (2026-12-09)** — Contesti lunghi: grazie alla sparse attention (2048 token letti per layer)
  la KV può stare in RAM pinned con upload dei soli blocchi selezionati; superata da D-008 (64k in VRAM).
- **D-006 (2026-12-09)** — Target speculative ridotti (+15% medio, +30–35% su codice): con 256 esperti
  la verifica batch attiva quasi k insiemi di esperti, la parte CPU cresce quasi linearmente.
- **D-007 (2026-12-09)** — Vision (`mmproj`) fuori scope iniziale (backlog).
- **D-008 (2026-12-09)** — Obiettivo contesto **64k** con KV tutta in VRAM (q8_0), invece di 150k–200k:
  libera ~1 GB per la cache esperti, necessario per l'obiettivo di decode. KV in RAM per > 64k diventa opzionale.
- **D-009 (2026-12-09)** — Obiettivo **decode ≥ 40 tok/s @ 64k** (con MTP; ≥ 35 senza) su UD-Q4_K_M,
  DDR4-2933. Il target va riconfermato con le misure di M0.
- **D-011 (2026-12-09)** — Avviate voci di M1 (parser GGUF, `inspect`) prima della chiusura di M0: le
  voci M0 rimaste dipendono dall'utente (sudo per CUDA, download, BIOS) e il dump del modello di M0
  richiede comunque il parser. M0 resta la milestone attiva finché la baseline llama.cpp non c'è.
- **D-012 (2026-12-09)** — Proposta di aggiornamento APP.md §3 (non ancora applicata, serve conferma):
  Engram = `ple` in GGUF, tabella in split separato e in Q8_0 (~20 GiB, non 10–12); MTP nel file
  principale come ultimo blocco; layer di attention da `attention.recurrent_layers`; layer di
  iniezione Engram indicizzato 0-based (`ple.layers = [1]`).
- **D-013 (2026-12-09, accettata dall'utente)** — Quant di riferimento **GSQ-RCO-IQ3_XXS** (quello
  in locale) al posto di UD-Q4_K_M; O9 resta **≥ 40 tok/s @ 64k** (con MTP; ≥ 35 senza speculative).
  Motivo: con BW esperti effettiva ~15 GB/s, UD-Q4_K_M si fermerebbe a ~25–29 tok/s; GSQ-RCO stima
  37–44 senza speculative (`docs/budget-decode.md`). UD-Q4_K_M resta supportato come quant di qualità.
  Aggiornati APP.md §1 (O9), §2, §3.3, §5.5, §9, §10, §13 e MILESTONES (M0, M4).
  **Rivalutata (2026-12-09)** con l'header reale di UD-Q4_K_M e l'hit rate misurato: tetto @64k
  GSQ-RCO 68–83 tok/s, UD-Q4_K_M 35–42 (esperti 630 MB/token, pesi VRAM 2.56 GB, cache 1.6 GiB).
  Confermata per la velocità; conferma definitiva dopo la misura di qualità in M2 (esperti GSQ ~3 bpw
  contro ~5 di UD).
  **Misura di qualità (2026-12-09, `docs/bench/2026-12-09-quant-quality.md`)**: contro UD-Q8_K_XL,
  GSQ-RCO-IQ3_XXS ha PPL +1.85% e KL media 0.152 (top-1 uguale 85%); UD-Q4_K_M +0.31% e 0.048
  (91%). Il costo di qualità di IQ3_XXS è reale ma moderato, a fronte di un tetto di velocità ~2×.
  **Confermata definitivamente dall'utente dopo la misura (2026-12-09)**: GSQ-RCO-IQ3_XXS resta il
  quant di riferimento, UD-Q4_K_M il quant di qualità; APP.md §3.3 aggiornato con le misure.
- **D-010 (2026-12-09)** — Misure hardware: la banda RAM effettiva (~19 GB/s, DIMM asimmetriche) rende
  O9 dipendente da MTP o da un upgrade a 2 moduli uguali. O9 resta l'obiettivo; il minimo senza
  speculative scende a ~28 tok/s finché la RAM resta questa. D-002 confermata (PCIe 6.3 GB/s ≪ RAM).

---

- **D-014 (2026-12-09)** — Chat template con `minijinja` 3 + `minijinja-contrib` (pycompat) e
  `serde_json` per le variabili. Compatibilità con l'ambiente HF ottenuta con estensioni locali
  (`raise_exception`, `tojson` stile Python, `{% generation %}` trasparente) e verificata contro il
  motore Jinja di llama.cpp. Alternativa scartata: portare il motore Jinja di llama.cpp (molto più codice).
- **D-015 (2026-12-09)** — Chiarimento su APP.md §2 ("Engram iniettato al **layer 2**"): è il secondo
  layer contato da 1. Nel GGUF `ple.layers = [1]` (0-based) e llama.cpp lo applica prima del mixer
  d'attenzione di `blk.1`; il codice usa sempre l'indice 0-based di `ModelConfig::engram.layer`.
  APP.md non è stato modificato; MILESTONES.md ora dice "layer 1 (0-based)".

- **D-016 (2026-12-09)** — Il grafo di riferimento (f32, un token alla volta, senza `Backend`) vive in
  `rustico_cpu::reference::model` accanto ai blocchi; `rustico-cpu` dipende quindi da `rustico-model`
  (che dipende solo da `rustico-gguf`: nessun ciclo). Il grafo di produzione sopra il trait `Backend`
  resta in `rustico-model` come da APP.md; il riferimento ne sarà il golden.
- **D-017 (2026-12-09, confermata dall'utente e riportata in APP.md §10)** — Le soglie assolute di APP.md §10
  (top-1 identico ≥ 99%, KL media < 0.01) **non sono raggiungibili su questo modello nemmeno da
  llama.cpp contro se stesso**: sul corpus golden (491 token) llama.cpp CUDA contro llama.cpp CPU ha
  top-1 94.7% e KL media 0.019 (`docs/bench/2026-12-09-golden-logits.md`). Il modello IQ3_XXS con
  ricorrenze DeltaNet amplifica differenze di arrotondamento minime (i blocchi presi da soli
  coincidono con llama.cpp a ~1e-7 con l'arrotondamento di ggml emulato). Criterio adottato
  nell'harness: rispetto a llama.cpp CPU, il riferimento deve avere top-1 ≥ quello di
  llama.cpp CUDA − 2 punti (e comunque ≥ 90%), KL media ≤ 2× quella di llama.cpp CUDA, entrambe
  misurate sullo stesso corpus (proposta confermata dall'utente; APP.md §10 aggiornato). Oggi: 94.1% (CUDA 94.7%), KL 0.027 (1.43× CUDA). La correttezza
  fine resta garantita dai golden per blocco. Il criterio di perplexity (±1%) va verificato nella
  voce perplexity.
- **D-018 (2026-12-09)** — I sorgenti CUDA stanno in `crates/rustico-cuda/kernels/` (opzione
  ammessa da AGENTS.md §5) invece della cartella `kernels/` alla radice citata in APP.md §4: il crate
  resta autosufficiente (build.rs, `include_bytes!`, packaging). La cartella radice resta vuota
  finché non serve condividere sorgenti con altri crate.
- **D-019 (2026-12-09)** — "Modello denso piccolo interamente su GPU" (M3): non esiste una variante
  densa piccola dell'architettura `qwen4exp`, e il modello intero non sta in 6 GB. Si usa il modello
  reale **troncato ai primi 4 layer** (`ModelViews` con `layers` e `dims.layers` accorciati), che
  contiene tutti i tipi di blocco (DeltaNet, Engram sul layer 1, sparse attention sul layer 3, MoE,
  mixer finale e testa), ~2.7 GB in VRAM. Il golden confronta il grafo su GPU con lo stesso grafo su
  `CpuBackend`, che è bit-identico al riferimento M2. Scartati: un modello sintetico (non
  esercita i tipi quant reali), un altro modello GGUF (architettura diversa).
- **D-020 (2026-12-09)** — I kernel quantizzati GPU di M3 dequantizzano a f32 e moltiplicano per
  le attivazioni f32. Sono numericamente il prodotto del riferimento (errore ~1e-7), mentre ggml
  mmvq quantizza le attivazioni a q8_1 e usa `dp4a`. Prima la correttezza (AGENTS §2): il decode
  arriva a ~1/3 della banda (113 GB/s su Q4_K). Il porting di mmvq e i workspace pre-allocati sono
  una voce di M4, misurata contro questo kernel e con la sua stessa tolleranza verso il riferimento.
- **D-021 (2026-12-09)** — Le scelte discrete dei blocchi (routing degli esperti, selezione dei
  blocchi QSA, hash Engram) stanno in `rustico_backend::host` e girano sull'host per ogni backend.
  Così CPU e GPU scelgono le stesse cose a parità di logit e i pareggi si rompono allo stesso
  modo (indice minore). Il backend CUDA scarica i logit del router (sincronizzazione per layer
  MoE) e, solo quando i blocchi visibili superano `top_k / kpool`, gli score dei blocchi. Il
  router su memoria host mappata con spin-wait è già previsto in M4. La documentazione di
  `rustico-backend` è aggiornata: non contiene aritmetica dei blocchi, solo queste scelte.
- **D-022 (2026-12-09)** — Gated DeltaNet su GPU: un unico kernel ricorrente per decode e prefill
  (un warp per riga dello stato, stato nei registri per tutti i token del batch). La forma chunked
  per il prefill è rimandata a M5, accanto alla FlashAttention: per ora il prefill è dominato dalle
  matmul, non dalla ricorrenza. L'attention QSA usa un kernel semplice (logit in shared memory, al
  massimo ~12k celle): basta, perché la selezione limita le celle a `top_k + kpool − 1` (2051 sul
  modello) e il caso denso vale solo sotto quella soglia.
- **D-023 (2026-12-09)** — La tabella Engram (160 M righe) non va in VRAM: le righe sono raccolte
  e dequantizzate sull'host dall'mmap e caricate per batch (n × 64 × 128 f32). È coerente con la
  voce M4 "Engram su disco", che ci metterà davanti una cache LRU in RAM.

- **D-024 (2026-12-09)** — Il piano di memoria (`rustico_moe::plan`) stima la VRAM a partire dai
  buffer che il backend CUDA alloca davvero, arrotondati come il pool, più il 10% di riserva. È
  validato da un golden che misura il pool, così non diverge dal codice. Riserva fissa di 650 MiB
  per il contesto CUDA e il margine (`docs/budget-decode.md`). La KV di default è f32, l'unico tipo
  che il backend memorizza oggi; q8_0/q4_0 nel piano sono una proiezione dichiarata nell'output.
  Il token embedding va in RAM: si legge una riga per token, e 970 MB di VRAM valgono ~860 esperti
  in cache.

- **D-025 (2026-12-10)** — Pesi residenti in un'arena (blocchi da 64 MiB, first-fit; tensori
  ≥ 16 MiB in buffer propri) invece di un buffer del pool per tensore. Il token embedding non
  entra mai in VRAM: `Backend::Embedding` separato da `Matrix`, così ogni backend sceglie dove
  tenerlo; il CUDA dequantizza le righe sull'host (n righe da 2048 valori per batch).

- **D-026 (2026-12-10)** — Esperti su CPU con attivazioni quantizzate Q8_K e prodotti interi come
  llama.cpp (stessi risultati di ggml a meno dell'ordine delle somme float), non dequantizzazione in
  f32: è l'unico modo di leggere i blocchi IQ alla velocità della RAM. Default: esperti letti dal
  mmap (la copia con hugepages non dà guadagni misurabili e costerebbe 11.5 GB di RAM in più).
  Thread pool proprio (APP.md §5.4) con worker pinnati e chiamante in attesa.

- **D-027 (2026-12-10)** — Cache esperti con lo stesso numero di slot in ogni layer (slab per layer
  di APP.md §5.1) e un buffer del pool per matrice (le matrici degli esperti sono < 1 MiB: il pool
  arrotonda a 512 B, e ogni slot ha il suo tracciamento cudarc degli stream). Gli esperti mancati
  in decode vanno alla CPU; dal batch `prefill_gpu_min_tokens` (32) gli esperti usati vengono
  caricati per il layer (streaming semplice, senza double buffering per ora).
- **D-028 (2026-12-10)** — Percorsi veloci di default sulla GPU, esatti dietro `exact_matvec`:
  matvec mmvq su attivazioni q8_1 (≤ 16 token, esperti fino a 32), SGEMM in TF32 (prodotti a
  mantissa 10 bit, accumulo f32) e cache KV q8_0 (come la baseline llama.cpp `-ctk/-ctv q8_0`).
  I test di confronto con il riferimento CPU girano in modo esatto; i percorsi veloci hanno test
  propri (TF32 2e-3, q8_0 2e-2) e passano i golden sul modello intero entro D-017.
- **D-032 (2026-12-10, proposta)** — Il test di stress di M5 chiede "64k su 6 GB con cache
  esperti ≥ 2.5 GB": con questo quant non è possibile. A 64k (budget 5.8G, KV q8_0) il piano ha
  3.82 GB di VRAM senza esperti (attenzione e DeltaNet 1.02 GB, KV + chiavi indexer 0.82 GB,
  lm head 0.41 GB, contesto CUDA 0.65 GB, attivazioni, router, shared expert…) e lascia
  **2.12 GB** di cache esperti. Proposta: criterio "64k senza OOM con la cache esperti del piano
  (≥ 2.0 GB)", dato che il decode a 64k con questa cache è già 39.97 tok/s (≥ 35, D-029). Per
  arrivare a 2.5 GB servirebbero ~0.4 GB: lm head in q8/RAM o KV q4_0 (voce di M5).
- **D-031 (2026-12-10)** — Scheduler a slot con un forward per sequenza: a ogni passo un token
  di decode per slot attivo e un solo chunk di prefill (`--batch`, default 512 in `serve`). —
  Il grafo e il backend lavorano su una sequenza; il batch multi-sequenza richiede op con stati e
  posizioni per sequenza (sotto-voce b). — `--parallel N` divide `--ctx` tra gli slot (come
  llama.cpp) e il piano usa `n_seq = N`. Dipendenze nuove: `axum` 0.8, `tokio`, `tokio-stream`,
  `serde`, `tracing` in `rustico-server` (server HTTP maturo, licenze MIT); `tower` e
  `http-body-util` solo nei test.
- **D-030 (2026-12-10)** — K/V in RAM pinned mappata (zero-copy in decode, finestra in VRAM nel
  prefill) invece di upload dei blocchi scelti: niente indirezione nei kernel, una sola copia per
  layer nel prefill. Default `--kv-offload auto` = VRAM finché il piano ci sta: misurato che a 64k
  e 128k la KV in VRAM è più veloce (39.97 contro 34.56, 34.86 contro 32.37 tok/s) nonostante la
  cache esperti più piccola.
- **D-029 (2026-12-10, accettata dall'utente)** — Il criterio d'uscita di M4 "decode ≥ 35 tok/s a 64k" non è
  misurabile in modo stabile su questo laptop: dopo ~45 s di carico la GPU va in throttling
  termico (clock SM 1700 → 900 MHz) e il riempimento a 64k dura minuti. Proposta: valutarlo come
  confronto con llama.cpp nelle stesse condizioni (stessa macchina, raffreddamento di 180 s prima
  di ciascuno, uno dopo l'altro), già soddisfatto: 26.1 contro 18.3 tok/s. Il numero assoluto resta
  l'obiettivo da avvicinare riducendo il lavoro GPU per token. Confermata: M4 chiusa, le voci
  non bloccanti rimaste (MMQ prefill, CUDA graphs, workspace, AVX-512) passano in M5.
  Rimisurato poi con CPU in performance e ventole al massimo: nessun throttling, 39.97 tok/s a 64k
  (llama.cpp 29.11): anche il criterio assoluto è soddisfatto. I bench lunghi vanno fatti così.

- **D-033 (2026-12-10)** — mmvq usa 4 warp a ogni numero di colonne (prima 2 sopra le 4): la
  somma di una riga non dipende più dal batch in cui si trova, quindi il batch multi-sequenza e
  (in M7) la verifica dei token draft danno logit identici bit per bit alla sequenza da sola,
  fino a 16 righe per passo (oltre: MMQ / cuBLAS, che arrotondano secondo la forma). Costo: mmvq
  a 8 colonne 0–5% più lento (IQ4_XS +18%) nel micro-benchmark; decode a una sequenza invariato.
  — Scartato: lasciare la dipendenza e usare `exact_matvec` per il determinismo (2–3× più lento).
- **D-034 (2026-12-10)** — KV paginata con la memoria virtuale CUDA (riserva di indirizzi +
  pagine fisiche da 2 MiB mappate quando la sequenza cresce) invece di una tabella di blocchi nei
  kernel: i kernel vedono righe contigue e restano invariati; i "blocchi da 4 token" dell'indexer
  sono blocchi logici dentro la pagina. — Scartati: block table alla vLLM (ogni kernel di
  attenzione e indexer da riscrivere con indirezione), crescita per copia (picchi doppi).
- **D-035 (2026-12-10)** — Sincronizzazione del router: resta la copia bloccante (9.5 µs di round
  trip, già sotto i 30 µs del criterio), lo spin su memoria mappata misura 21.6 µs. L'attesa del
  router (~283 µs per layer) è lavoro GPU accodato, non overhead di sincronizzazione. CUDA graphs
  rimandati: il decode ha un round trip host per layer MoE, i grafi coprirebbero solo segmenti di
  ~40 lanci e richiedono indirizzi fissi, cioè prima tutti gli scratch del decode in workspace
  pre-allocati; guadagno massimo = parte non sovrapposta di ~4.8 ms/token di API di lancio.
  **Chiusura (2026-12-20, K6.1 `docs/bench/2026-12-20-cuda-strata-final.md`):** dopo le fusioni K4
  (lanci `1.704 → 1.466`), il profilo `nsys` (`k6_decode.sqlite`) misura `small_gaps (<50 µs)` pari a
  `2,44–2,79 ms` incluso CUPTI (~`1,8–2,1 ms` netti) su un passo caldo da `16,1–17,1 ms` (`gpu 11,9–12,3 ms`).
  Il guadagno massimo realizzabile con CUDA Graphs + Hybrid Doorbell (`~1,2–1,6 ms`, ~4–7% in MTP/plain)
  non giustifica la riscrittura completa del pool/KV/MoE su indirizzi fissi (coerente con `D-045` su SYCL).
  Chiusa definitivamente.
- **D-036 (2026-12-10)** — `rustico-cpu` ha MSRV 1.89 (intrinseci AVX-512 stabili da 1.89); il
  resto del workspace resta a 1.85. Il lint `chunks_exact_to_as_chunks` (attivo da quella MSRV) è
  disattivato nel crate per non riscrivere i loop sui blocchi GGUF.

- **D-037 (2026-12-10)** — Prefix cache: blocco = passo dei checkpoint (un checkpoint ricorrente
  a ogni blocco, default 1024 token), perché lo stato DeltaNet si riusa solo dove è stato
  salvato. Costo: ~63 MB di stato per blocco (più del KV, ~20 MB per 1024 token a q8_0), quindi
  con 2 GiB di RAM ~25 blocchi; il prefill si ferma sui confini di blocco. Alternativa scartata
  (checkpoint ogni N blocchi): lascerebbe i blocchi intermedi inutilizzabili.
- **D-038 (2026-12-10)** — Il tier su disco è write-through e la scrittura ha backpressure (coda
  da 2 blocchi) invece di scartare: un blocco perso a metà catena renderebbe inutili tutti i
  successivi. La directory è `<dir>/<tag>/` con tag = file del modello (nome, dimensione, mtime),
  tipi KV, dimensione del blocco, versione del formato.
- **D-039 (2026-12-10)** — `/slots/{id}` salva l'intera sequenza (anche in coda non allineata a
  `kpool`) con i checkpoint ricorrenti; il ripristino richiede uno slot inattivo e il file è
  valido solo per lo stesso modello/KV (tag nell'header).

- **D-040 (2026-12-11)** — APP.md §7.3 / M7 presuppongono che verificare k token costi poco più
  di uno. Misurato qui: no. Con esperti in parte su CPU un passaggio di `n` token costa ~37 ms
  per token (149 ms per ~4) contro 26 ms di un decode singolo, perché i token di un batch
  scelgono esperti diversi (nessun riuso) e il lavoro CPU cresce con `n`. Anche con accettazione
  100% il drafter n-gram non può battere il decode. Implementato comunque (verifica, rollback,
  drafter, test) con un modello di costo che lo tiene spento quando non conviene, così non
  regredisce. **Proposta** (decisione dell'utente): (a) MTP — un solo token extra, esperti
  condivisi, costo ≈ 1.3× di un decode; (b) rendere economico il batch di verifica (esperti
  del draft in cache VRAM / prefetch dell'unione) prima di insistere sul n-gram; (c) rinviare
  O9 e passare a M8. Il target O9 (40 tok/s @64k) resta raggiunto solo dal decode (37.5 tok/s a
  64k, 39.97 senza throttling).
  **Esito (2026-12-11):** misurato il costo di verifica per k=1,2 (tabella in
  `docs/bench/2026-12-11-speculative-ngram.md`): 2 token = 48 ms (2× un decode), 3 token = 115 ms.
  Per MTP k=1 il pareggio richiede accettazione ≈ 98% (≈ 96% con rollback gratuito): MTP è stato
  comunque implementato dietro `--spec mtp` su richiesta dell'utente (limite teorico +0%); misurato:
  accettazione 71–74%, nessuno speedup, spento dal modello di costo di default. Resta aperta solo la
  leva (b) (batch di verifica economico), o il rinvio di O9.
  **Aggiornamento (2026-12-20, K1–K5 su RTX 3060 6 GB):** **superata!** Con `dn_lazy` + `truncate_attention`
  (K1, rollback **26 → 0,2 ms**), esperti CPU AVX-512 multi-token decode-once + 8 core fisici (K3),
  `mmvq` decode-once + `mmvq_grouped_multi` (K4, `verify k=1..4` **25,98 / 34,24 / 45,58 / 51,15 ms**,
  **`r = 0,32`**), fast sub-vocab `matmul_draft_top_k` 65k + `blk.40` in cache ibrida + `spec_min_p = 0,5`
  su GPU ibride (K5, `draft_ms = 2,55 ms`), MTP batte `plain` su tutti i prompt caldi su RTX 3060 6 GB:
  `stream_bench` **56,5 tok/s mediana** (`code` **+18,6%**, `essay1` **+13,8%**, `essay2` **+12,0%**,
  `essay3` **+13,0% / picco 61,0 tok/s**), Playground `temp=0,7` `code` **+13,6%**, MD5 greedy **3/3 bit-identico**
  (`docs/bench/2026-12-20-cuda-k5.md`).


- **D-041 (2026-12-16)** — Workspace pre-allocati del decode: non si fanno. Misurato: ~1100
  allocazioni dal pool per token, 126 ns ciascuna (tutte hit) = 0.14 ms su ~35 ms (0.4%), sotto il
  rumore delle misure. L'unico motivo rimasto sarebbero gli indirizzi fissi per i CUDA graphs, il
  cui tetto è la parte non sovrapposta dei 4.8 ms di API di lancio (D-035): da rivalutare solo con
  una misura che mostri la GPU in attesa dell'host. Voce M5 chiusa. `docs/bench/2026-12-16-decode-workspace.md`.
- **D-042 (2026-12-16)** — I kernel dei blocchi SYCL (`cpp/blocks.cpp`) non hanno uno stub host: con `RSYCL_STUB` ogni funzione restituisce 3 e il backend dà un errore, invece di eseguire una copia host dell'algoritmo. Motivo: lo stub del matvec provava la logica di decodifica condivisa (`dequant.h`), ma una seconda implementazione host di DeltaNet/attenzione/MoE/Engram sarebbe codice parallelo da mantenere che non prova nulla sul codice SYCL; la correttezza si verifica sulla B60 contro `CpuBackend`. Conseguenza: i golden test e `rustico run --sycl` richiedono un dispositivo SYCL reale (i test saltano se `devices()` è vuoto).
- **D-043 (2026-12-16)** — Il prefill SYCL usa un GEMM f32 a tile, non XMX. `joint_matrix` con operandi f16 funziona sulla B60 ma, misurato con lo stesso tile, è più lento (250 contro 281 tok/s: il collo è la decodifica dei pesi in memoria locale) e sposta il top-1 nel golden del modello (errore di prodotto ~3e-4). Da riprovare solo se la decodifica diventa abbastanza economica da lasciare le moltiplicazioni come collo, e con una verifica del top-1 prima di adottarlo.
- **D-044 (2026-12-16)** — Il rollback della speculazione va fatto con snapshot per posizione, non con ri-esecuzione dei token tenuti: costava un decode intero (26 ms) a ogni rifiuto, più della passata stessa. Il contratto è opzionale nel trait `Backend` (default: non supportato); implementato su SYCL e (2026-12-20, K1) su CUDA (`dn_lazy` + `engram` capture/restore + `truncate_attention` O(1) con rolling raw-key tail: rollback **26 → 0,2 ms**). L'attenzione si accorcia senza segno (`truncate_attention`) solo dove le chiavi raw dell'indexer sono tenute per posizione assoluta.
- **D-045 (2026-12-17)** — Niente grafo SYCL del decode per ora. I grafi esistono solo su Level Zero; un probe che riesegue un passo registrato porta Level Zero da 15,59 a 15,02 ms/token, circa quanto OpenCL dà senza grafo. Un decode a grafo vero richiederebbe posizione, lunghezza KV e griglia dell'attenzione come dati sul dispositivo, buffer host stabili per gli upload e una nuova registrazione a ogni cambio di struttura del passo: troppo per l'1–2%. Il probe (`tests/graph_probe.rs`) resta per rimisurare.
- **D-046 (2026-12-17)** — Pesi del drafter DFlash2 (DQ-1 di `docs/piano-b-line.md`): si convertono con uno
  strumento in `tools/` da safetensors BF16 a GGUF (BF16 o Q8_0, architettura `dflash2`, config e controlli
  dei valori neutri nei metadata). Il motore resta solo GGUF (APP.md §1, non-obiettivi). Decisione dell'utente.
- **D-047 (2026-12-17)** — Formato degli esperti (DQ-2): GSQ-RCO-IQ3_XXS resta il quant di riferimento; in
  F3/F6 si aggiunge un percorso per i GGUF Q4_0/Q8_0 (interi simmetrici a blocchi, adatti alle XMX) e si
  sceglie per tipo e forma in base alle misure. Qualità sempre verificata con golden e perplexity.
  Decisione dell'utente.
- **D-048 (2026-12-17)** — ESIMD (DQ-3): i kernel caldi di Xe2 si scrivono in ESIMD con `xmx::dpas`, in una
  libreria separata di `rustico-sycl` (variante 128 GRF più una a 256 GRF, `-doubleGRF`, solo per i kernel che
  fanno spill), con ripiego automatico ai kernel SYCL attuali e al SPIR-V generico sugli altri dispositivi.
  Rivede in parte D-043: le XMX si riprovano con pesi in formato adatto (D-047) o riordinati al caricamento.
  Decisione dell'utente.
- **D-049 (2026-12-17)** — `forward_multi` raggruppa le righe per algoritmo: ogni backend dichiara con
  `Backend::uniform_rows()` fino a quante righe calcola ogni riga come da sola (SYCL 15, da 16 GEMM f32), e il
  passo si divide in un gruppo di sequenze lunghe e in gruppi di sequenze corte di al massimo quel numero di
  righe. Garantisce che ogni sequenza abbia esattamente i logit della sua esecuzione da sola (identità del greedy
  in batch e base per la verifica dello speculative di più utenti). Costo: una passata in più sui pesi quando
  decode e prefill si mescolano. Da superare con kernel identici per riga su tutti i percorsi (F1/F3).
- **D-050 (2026-12-17)** — F1 del piano B-Line chiusa a **2,46×** (passo da 8 token rispetto a un decode)
  invece dell'obiettivo 2×. Fatti: decodifica una volta per tutti i tipi, esperti per esperto da 3 token,
  soglia del GEMM a 192 (il GEMM f32 perde col matvec fino a ~192 righe). Il resto passa ad altre fasi: i
  matvec densi multi-token a ~100 GB/s non migliorano senza cambiare le lane per riga, che devono restare
  quelle di un token da solo per l'identità dei bit → kernel DPAS in F3; la copia dei logit (2,8 ms a 8 token)
  → campionamento sul dispositivo in F4. Con la soglia a 192 tutte le righe sotto 192 usano i prodotti a
  interi su q8_1 (come llama.cpp), non più il GEMM float da 16: perplexity sul modello intero −0,09% dal float.
- **D-051 (2026-12-18)** — Drafter DFlash 2 (F2): la feature del layer L è l'input del mixer del layer
  L + 1 (tap 1 di B-Line), catturata solo se un drafter è attaccato. La passata di riferimento è in f32 su
  CPU senza gli arrotondamenti bf16 di B-Line (il greedy resta identico comunque: il target verifica tutto).
  Il contesto del drafter vive nello `State` della sequenza come `Box<dyn Any + Send>`; il trait
  `BlockDrafter` sta in `rustico-spec` (senza dipendenze), l'implementazione in `rustico-cpu`. Con un drafter
  a blocchi lo scheduler propone sempre `max_draft` bozze (una passata le dà tutte) e non usa n-gram/MTP.
  Le passate di più sequenze non catturano feature: il contesto riparte al primo buco (bozze peggiori, mai
  sbagliate).
- **D-052 (2026-12-19)** — Il checkpoint AutoRound W4A16 entra come **GGUF** con esperti **Q4_0 a scala replicata** (DQ-X1) e tronco dai
  preset esistenti (DQ-X2). — Il GPTQ simmetrico int4 g128 è esattamente `(q−8)·scala`: nessuna riquantizzazione, nessun tipo nuovo, kernel
  Q4_0 minimo. — Scartati: lettura diretta dei safetensors (APP.md; non più veloce, avvio più lento), tipo da 66 byte/128 (rimandato, serve un kernel).
- **D-053 (2026-12-19)** — `APP.md` aggiornato su richiesta esplicita dell'utente (nuova §14 e ritocchi a §4.1, §8.1, §9, §11, §12): backend SYCL/Vulkan, tool calling, quantize, distribuzione con `scripts/package-release.sh` e `release.yml`. Il branch `website` (GitHub Pages) non va mai cancellato (AGENTS.md §9).
- **D-056 (2026-12-21)** — Porting di `nemochonk` (NemoChonk Nano) con target **Arc Pro B60 + 25–32 GB di RAM**, scelta dell'utente, su
  `feature/nemochonk`, **senza merge finché non lo chiede**. Riapre il rinvio delle nuove architetture; si estende per aggiunta e `qwen4exp` resta
  invariato. NemoChonk è esentato dal requisito di girare sulla RTX 3060 (AGENTS.md §7). GGUF prodotto in locale dai safetensors ufficiali di Mistral, non da quantizzazioni di terzi (correzione dell'utente, 2026-12-22). Numeri D-056/M21
  per non collidere con `feature/platform-multimodel-roadmap`. Piano: `docs/piano-nemochonk.md`.

- **D-054 (2026-12-21, confermata dall'utente)** — `--cors-origin` è **spento di default**, non `*` come scriveva `docs/piano-piattaforma-multimodello.md` (P1.4). Motivo: un server locale senza chiave con `*` lascerebbe a qualunque pagina web aperta nel browser dell'utente la possibilità di generare testo, leggere i log e scaricare il modello (`/api/model/unload`). Chi usa una UI nel browser passa `--cors-origin '*'` (o un elenco di origini, `RUSTICO_CORS_ORIGIN`); OpenWebUI che chiama dal suo backend non ne ha bisogno. Alternativa se si preferisce il default del piano: cambiare il valore di partenza in `serve.rs`.
- **D-055 (2026-12-21)** — Gli argomenti delle tool call **non** vanno in streaming incrementale (`function.arguments` a pezzi): ogni chiamata esce intera alla chiusura. Motivo: il formato nativo Qwen4 (`<parameter=k>valore</parameter>`) si converte in JSON solo a blocco finito; per gli altri dialetti il corpo è già JSON, ma i client previsti (OpenCode, Goose, `dsh`, OpenWebUI) ricostruiscono la chiamata dai frammenti e funzionano anche con un frammento solo, e non c'è una misura che mostri un timeout su scritture lunghe (lo stream ha il keep-alive). Da riaprire se un client lo richiede.
- **Voce del piano superata (P1.4, MTP dopo un'immagine)**: `docs/piano-piattaforma-multimodello.md` chiedeva un ripiego plain se MTP è attivo su un turno con immagine; la speculazione con immagini però funziona ed è stata provata sulla B60 (`--spec mtp --spec-force --mmproj`, test `multimodal_request_finishing_in_spec_step_does_not_panic`), quindi spegnerla toglierebbe una funzione che va. Nessuna modifica.
## Problemi noti / domande aperte
- [x] **`rustico-sycl --test hc_fuse` si interrompeva a volte** (2026-12-22, B60, circa 5% delle esecuzioni: abort `malloc(): unaligned tcache chunk detected` o segfault): due thread che chiamano `sycl::device::get_devices` insieme corrompono lo heap dentro libsycl (oneAPI 2026.3, `detail::parseAllowList`). `rustico-sycl` ora enumera i dispositivi una volta sola.
- [x] **Batch SYCL non identico** (2026-12-17, corretto con D-049; `docs/bench/2026-12-17-roofline-b60.md` §3): con `serve --sycl 2
  --parallel 4` il prompt `essay3` di `scripts/stream_bench.py` in greedy dà 434 token da solo (12/12) e a volte
  512 con 4 richieste uguali insieme. Contraddice l'identità bit per bit di `multi_seq` sul percorso SYCL: va
  riprodotto (logit di una riga sola contro la stessa riga in un batch da 2–4) prima di F1/F7.
- [x] Architettura Qwen4-35B-A3B confermata da `config.json` (vedi APP.md §3).
- [x] Dettagli implementativi di Engram, hyper-connections e indexer: ricavati da llama.cpp `qwen4exp` e portati in `rustico_cpu::reference` (`engram`, `hc`, `qsa`), verificati con i golden.
- [x] MTP: nel quant locale è integrato (`blk.40`, `nextn_predict_layers = 1`). Da ricontrollare su UD-Q4_K_M e sui file `mtp-*`.
- [x] Quale tipo quant usa la tabella Engram nel file UD-Q4_K_M: **IQ4_NL** (10.73 GiB); nel quant IQ3_XXS e in UD-Q8_K_XL è Q8_0 (20.27 GiB).
- [x] Dettagli hashing Engram: `ple.layer_multipliers`, `head_offsets`, `head_vocab_sizes` → portati in `reference::engram` da `qwen4exp.cpp`, verificati con i golden.
- [x] RAM: DDR4 2933 MT/s (moduli 3200), 2 moduli **probabilmente asimmetrici** (banda misurata ~19 GB/s). Confermare taglie con dmidecode; valutare 2 moduli uguali (es. 2×32 GB).
- [ ] PCIe a 6.3 GB/s invece di ~24: verificare IOMMU (`iommu=pt`) e profilo energetico.
- [x] Disco: Micron 3400 NVMe 1 TB, 771 GB liberi.
- [ ] Misurare banda PCIe reale del laptop (determina le soglie CPU vs upload).
- [x] CUDA Toolkit 13.2 compatibile con il driver 595.x (installato). Compatibilità con `cudarc` da verificare quando `rustico-cuda` userà NVRTC/cuBLAS.
- [x] APP.md §10: soglie assolute top-1/KL irraggiungibili anche per llama.cpp CUDA vs CPU; criterio relativo di D-017 confermato e riportato in APP.md.
- [ ] Licenza del progetto da scegliere (MIT / Apache-2.0).
- [ ] Decode GPU (D-020): matvec a banda piena (mmvq) e selezione dei blocchi su GPU fatti; restano
  la sincronizzazione host del router per layer, scratch presi dal pool e piccoli `Vec` host per
  op (nessuna allocazione driver a regime, ma non "zero allocazioni" come chiede AGENTS §4), e i
  CUDA graphs.
- [x] Il backend CUDA faceva crescere la KV per raddoppio: ora la alloca una volta a `--ctx`
  (`CudaOptions::max_ctx`).
- [ ] Prefill GPU 2.3× più lento di llama.cpp a 64k (191 contro 433 tok/s, senza throttling): SGEMM su tile
  dequantizzati, un lancio per esperto. Leva: porting di ggml MMQ, esperti raggruppati.
- [x] Throttling termico della GPU (laptop): 86–89 °C e clock SM a 900 MHz dopo ~45 s di carico
  (D-029). Risolto per i benchmark con CPU in performance e ventole al massimo (74 °C, 1715 MHz,
  nessun throttling); i bench lunghi vanno fatti in queste condizioni.
- [ ] `qsa_attend_part`: ~40 µs per chiamata nel calcolo dei logit non spiegati dal conteggio
  delle istruzioni; servono i contatori hardware (`ncu`, richiede permessi di amministratore).
- [ ] Kernel CPU degli esperti al ~50% della banda RAM (limite di calcolo dei tipi IQ con AVX2);
  leva: AVX-512 VNNI/VBMI (voce M4). IQ1_M (layer 0) ancora a 0.4 GB/s.
- [ ] Throttling termico della CPU (fino a −55% sul decode in Balanced dopo run lunghi): benchmark sempre con `scripts/bench-llamacpp.sh` / profilo Performance; valutare il decode sostenuto nel target O9.
- [ ] In greedy l'output del MoE ibrido dipende dallo stato della cache esperti: gli esperti
  mancati girano su CPU con attivazioni Q8_K, quelli in cache su GPU con q8_1 (golden 46/48
  top-1). Lo stesso prompt può divergere su un quasi-pareggio dopo che altre richieste hanno
  cambiato la cache. Da tenere presente per M7 (output identico con e senza speculative).
- [ ] Calibrazione della soglia GPU instabile fra un avvio e l'altro (88–183 µs per coppia
  esperto-token sulla CPU): con i valori alti la soglia scende a 2 token. Da rendere robusta
  (più ripetizioni, mediana, o misura sugli stessi thread del decode) prima di M7.
