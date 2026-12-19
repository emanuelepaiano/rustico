# AGENTS.md — Istruzioni per agenti di codice su `rustico`

Questo file vale per qualunque agente (Claude Code, Codex, ecc.) e per i contributori umani.
Va letto **all'inizio di ogni sessione**, insieme a `APP.md`, `MILESTONES.md` e `PROGRESS.md`.

## 1. Documenti del progetto

| File | Ruolo | Chi lo modifica |
|------|-------|-----------------|
| `APP.md` | Specifiche e architettura (fonte di verità sul *cosa*) | Solo con decisione esplicita, registrata in PROGRESS.md |
| `MILESTONES.md` | Piano a fasi con checklist | Spuntare le voci completate; aggiungere voci scoperte |
| `PROGRESS.md` | Stato corrente, log sessioni, decisioni, problemi aperti | **Ogni sessione**, alla fine |
| `PROMPT.md` | Prompt da incollare ad ogni nuova sessione | Raramente |
| `docs/adr/` | Decisioni architetturali (ADR-NNN-titolo.md) | Quando si fa una scelta non banale |
| `docs/bench/` | Risultati benchmark datati | Ogni volta che si misura |

## 2. Regole di lavoro

1. **Una voce di checklist alla volta.** Scegli la prima voce non completata della milestone in corso
   (o quella indicata dall'utente). Se è troppo grande, spezzala in sotto-voci in MILESTONES.md.
2. **Corretto prima di veloce.** Nessuna ottimizzazione senza un test di correttezza che la copra.
3. **Misura, non indovinare.** Ogni affermazione sulle prestazioni va supportata da `rustico bench`
   o da un micro-benchmark, salvato in `docs/bench/`.
4. **Niente iperparametri hardcodati** del modello: tutto da metadata GGUF (`ModelConfig`).
5. **Niente tipi CUDA fuori da `rustico-cuda`.** Il resto del codice usa il trait `Backend`.
6. **Non cancellare test** per farli passare. Se un test è sbagliato, spiegalo in PROGRESS.md.
7. Se una specifica di APP.md risulta impossibile o sbagliata, **fermati e annota** in PROGRESS.md
   (sezione Decisioni) proponendo l'alternativa, invece di deviare in silenzio.
8. Alla fine della sessione aggiorna PROGRESS.md (vedi §8) e spunta MILESTONES.md.

## 3. Comandi

```bash
cargo build --release                       # build completa (nvcc per i kernel; senza, NVRTC a runtime)
cargo build --release --no-default-features --features cpu   # build CPU-only
cargo test --workspace                      # test unitari
cargo test --workspace --features golden -- --ignored        # golden test (richiedono modelli in $RUSTICO_MODELS)
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
./target/release/rustico inspect --model $RUSTICO_MODELS/<file>.gguf
./target/release/rustico bench   --model … --pp 512 --tg 128 --json
```

Variabili d'ambiente:
- `RUSTICO_MODELS` — cartella con i GGUF (mai dentro il repo).
- `RUSTICO_LLAMACPP` — path a una build di llama.cpp usata come riferimento.
- `CUDA_ARCHS` — architetture target per i kernel (default `86`; lista separata da virgole).
- `NVCC` / `CUDA_PATH` — dove trovare nvcc (altrimenti `/usr/local/cuda/bin`, poi `PATH`).
- `RUSTICO_NVRTC=1` — forza la compilazione dei kernel a runtime con NVRTC (fallback senza nvcc).

## 4. Stile del codice

- Rust stable, edition 2024. `rustfmt` default, `clippy -D warnings`.
- Errori: `thiserror` nei crate libreria, `anyhow` solo in `rustico-cli` / `rustico-server`.
- Logging: `tracing` (niente `println!` fuori dalla CLI).
- `unsafe`: ammesso per FFI, SIMD e buffer device; ogni blocco con commento `// SAFETY:` che spiega
  l'invariante. Mantenere gli `unsafe` piccoli e incapsulati dietro API sicure.
- Nessuna allocazione nel percorso caldo di decode (pre-allocare workspace).
- Nomi in inglese nel codice; documentazione di progetto (questi file) in italiano.
- Dipendenze nuove: motivarle in PROGRESS.md; preferire crate maturi e con licenza permissiva.

## 5. Kernel (CUDA e CPU)

- Ogni kernel ha: implementazione di riferimento CPU f32, test di confronto con tolleranza
  documentata, micro-benchmark.
- Sorgenti CUDA in `kernels/*.cu` (o `crates/rustico-cuda/kernels/`), compilati da `build.rs`.
- Porting da ggml/llama.cpp consentito (MIT): mantenere commento di provenienza e aggiornare
  `THIRD_PARTY.md`.
- Layout dei blocchi quantizzati **identico a GGUF** (niente repacking non documentato; se si fa
  repacking per prestazioni, deve essere un passo esplicito al caricamento e testato).
- CPU: dispatch runtime (`is_x86_feature_detected!`), fallback scalare sempre presente.

## 6. Test e validazione

- Unit test vicino al codice; test d'integrazione in `tests/`.
- Golden test vs llama.cpp (logit top-1, KL, perplexity) dietro feature `golden` e `#[ignore]`.
- Speculative decoding: in greedy l'output deve essere **identico** a quello senza speculative.
- Prima di dichiarare completata una voce: build, `clippy`, test pertinenti verdi.
- Se un test richiede hardware o modelli non disponibili, dichiaralo esplicitamente in PROGRESS.md.

## 7. Hardware di riferimento

RTX 3060 Laptop 6 GB (sm_86), ~38 GB RAM, 16 thread. Ogni feature deve funzionare qui.
Non allocare mai VRAM "a occhio": passa dal planner di memoria e rispetta `--vram-budget`.

## 8. Aggiornamento di PROGRESS.md (obbligatorio a fine sessione)

Aggiungi in cima al **Log sessioni** una voce con:
- data, milestone e voci lavorate;
- cosa è stato fatto (file principali toccati);
- test/benchmark eseguiti e risultati (numeri reali, non stime);
- problemi aperti e prossimo passo concreto.

Aggiorna anche **Stato corrente** e, se serve, **Decisioni** e **Problemi noti**.

## 9. Git

- Commit piccoli e atomici, messaggi in inglese stile Conventional Commits
  (`feat(gguf): parse tensor info`, `perf(cuda): …`, `test(moe): …`).
- Non committare modelli, cache, file `.env` o output di benchmark grezzi pesanti.
- Non fare push / tag senza richiesta esplicita dell'utente.
- **Il branch `website` serve a GitHub Pages: NON va mai cancellato**, né in locale né sul remoto
  (niente `git branch -D website`, niente `git push Github :website`, niente pulizia dei branch
  "vecchi" che lo includa). Il sito sta in `docs/` di quel branch (`docs/index.html`, `docs/it/`,
  `docs/en/`, `docs/assets/`); si aggiorna facendo `git merge develop` nel branch e poi ritoccando le
  pagine HTML. Prima di pulire branch, controlla sempre che `website` sia escluso.
- **Nuove feature**: staccare un branch da `develop` con nome `feature/NOME_FEATURE`, fare gli
  sviluppi lì e, a lavoro finito, mergiare tutto in `develop`.

## 10. Cosa NON fare

- Non introdurre framework ML completi (candle, burn, tch) come dipendenza del percorso core
  (ammessi come riferimento nei test, previa nota in PROGRESS.md).
- Non aggiungere un build step Node obbligatorio per la dashboard.
- Non lavorare su router/dashboard/docker prima che M4 sia chiuso, salvo richiesta dell'utente.
- Non dichiarare speedup senza benchmark salvato.
