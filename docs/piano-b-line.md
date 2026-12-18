# Piano: portare rustico alle prestazioni di B-Line sulla Arc Pro B60

Scritto il 2026-12-17 dopo l'analisi di B-Line ([`analisi-b-line.md`](analisi-b-line.md)). Segue il piano
B60 P1–P10 ([`piano-prestazioni-b60.md`](piano-prestazioni-b60.md)), che resta valido per le verifiche
obbligatorie (test di matvec, golden SYCL, clippy, identità dello speculative, bench su `--sycl 0` e
`--sycl 2`). Si esegue **una voce alla volta, in ordine** (AGENTS.md §2); le stime di guadagno sono stime
da confermare con la misura (AGENTS.md §2.3).

## Obiettivi (1× B60, Qwen4-35B-A3B, contesto 0–16k)

| metrica | oggi | B-Line | obiettivo |
|---|--:|--:|--:|
| decode, senza speculative | 66,8 tok/s | 97,4 | **≥ 95** |
| decode, con drafter (mix di testi) | 66,8 | 175–260 | **≥ 180** |
| prefill a 4k–32k | 430–450 tok/s | ~3.670 (32K) | **≥ 3.000** |
| 4 utenti insieme, totale | non misurato | ~300–340 | **≥ 300** |

Vincoli che restano: niente tipi SYCL fuori da `rustico-sycl`, iperparametri dai metadata, greedy identico
con e senza speculative, nessuna perdita di qualità non misurata (golden, perplexity, top-1).

## Decisioni (prese il 2026-12-17)

Esito: **DQ-1 → convertitore a GGUF** (D-046), **DQ-2 → IQ3_XXS più percorso Q4_0/Q8_0** (D-047),
**DQ-3 → ESIMD in una libreria separata** (D-048). Le opzioni valutate restano sotto per riferimento.

- **DQ-1 — Pesi del drafter DFlash2.** Sono safetensors BF16 (RadixArk, Apache-2.0, 790 MB). APP.md esclude
  formati diversi da GGUF "per ora". Opzioni: (a) convertitore `tools/` safetensors → GGUF (BF16 o Q8_0)
  con architettura `dflash2`, il motore resta solo GGUF (consigliata); (b) lettore safetensors minimo in
  `rustico-gguf`.
- **DQ-2 — Formato degli esperti.** Restare su IQ3_XXS (meno byte, kernel più difficili per DPAS) o
  supportare anche GGUF Q4_0 / Q8_0 (int simmetrici a blocchi, diretti per DPAS) e/o un riordino al
  caricamento. Consigliato: tenere IQ3_XXS come riferimento e aggiungere il percorso Q4_0/Q8_0 in F3/F6,
  decidendo sui numeri.
- **DQ-3 — ESIMD.** Usare `sycl::ext::intel::esimd` e `xmx::dpas` nel C++ di `rustico-sycl` (solo icpx, solo
  GPU Intel; il ripiego SPIR-V generico resta per gli altri dispositivi). Consigliato: sì, dietro una
  libreria separata come fa B-Line (128 GRF + 256 GRF).

---

## F0 — Misura comune e tetti (prerequisito, piccolo) — fatto 2026-12-17

**Esito** (`docs/bench/2026-12-17-roofline-b60.md`): 2,29 GB di pesi per token, matvec a 213 GB/s (47% del
picco), tetto ~200 tok/s sui soli matvec. Verifica: k=8 costa **3,1×** un decode, k=16 15–17× (GEMM f32).
Nel passo da 8: IQ4_XS multi-token a 28 GB/s, slot di esperti non uniti (4,9 GB per passo), 2,8 ms di logit.
Client (`scripts/stream_bench.py`): 62,7 tok/s a 1 utente, 86,6 totali a 4. Il punto 4 (B-Line sulla stessa
B60) non è stato fatto. Trovato un problema: in batch il greedy cambia testo (PROGRESS.md, Problemi noti).

**Perché**: confrontare al 5% richiede lo stesso metodo, e sapere quanta banda resta per kernel.

**Come**:
1. `rustico bench --roofline`: per ogni tensore letto in un token, byte e tempo di dispositivo → GB/s e
   percentuale dei 456 GB/s della B60; totale byte/token (tetto teorico di tok/s).
2. Curva di costo della verifica: tempo di un passo a k = 1, 2, 4, 8, 16 righe sulla B60 (il dato che D-040
   aveva solo su CUDA con esperti sulla CPU). Salvarla: è l'input del modello di costo di F2.
3. Script di bench in stile B-Line: risposte da 512 token in streaming, 4 prompt (codice + 3 testi), mediana,
   thinking spento, tok/s = (token − 1) / (ultimo chunk − primo chunk).
4. Facoltativo: far girare B-Line sulla stessa B60 (serve il modello int4 pre-cotto, ~45 GB, e oneAPI 2026.2)
   per avere il riferimento sulla stessa macchina (B60 in Thunderbolt 3).

**Accettazione**: `docs/bench/AAAA-MM-GG-roofline-b60.md` con byte/token, GB/s per kernel e curva k=1..16.

## F1 — Verifica multi-riga economica (sblocca lo speculative)

**Misura attesa**: oggi il denso legge i pesi una volta per NT token, ma gli esperti girano slot per slot
(`matvec_ids`) e il percorso ordinato per esperto parte solo da 16 token (`GEMM_MIN_TOKENS`).

**Dove**: `crates/rustico-sycl/cpp/rsycl.cpp` (`mmvq` forma `IDS`), `src/backend.rs` (`moe_ffn`).

**Come**:
1. Per 2–16 righe: ordinare gli slot per esperto (`moe_sort` già esiste) e lanciare un mmvq "per esperto con
   R righe" che legge ogni blocco di pesi una volta e accumula R righe (come il pack per esperto di B-Line,
   `kernels/moe/moe.cpp`, `pack_rows`).
2. Esperto condiviso come slot in più negli stessi lanci.
3. Regola dei bit: ogni riga deve avere gli stessi bit che avrebbe da sola (test come
   `split_k_several_tokens_match_one_token_bit_for_bit`, esteso agli esperti).

**Dal F0, in ordine di peso**: matvec IQ4_XS multi-token (473 µs contro 80 a un token), slot di esperti
uniti per esperto (4,9 → ~2,5–3 GB per passo), soglia del GEMM (`GEMM_MIN_TOKENS` 16: a 16 token il passo
costa 2,8× quello a 15), copia dei logit (2,8 ms per 8 token; la soluzione piena è F4).

**Accettazione**: passo da 8 righe ≤ 2× un passo da 1 riga sulla B60; test bit per bit; identità dello
speculative con `--spec ngram,mtp --spec-force`.

**Subito dopo**: rimisurare n-gram e MTP con il modello di costo (D-040 va rivista con i numeri della B60).

**Fatto (2026-12-17, D-050)**: matvec multi-token che decodifica ogni parte una volta (tutti i tipi a prodotto
intero), slot degli esperti uniti per esperto da 3 token (`moe_sort` con elenco degli esperti usati),
`GEMM_MIN_TOKENS` 16 → 192, `bench --verify-text`. Passo da 8 token 3,13× → **2,46×** un decode (testo);
16 token 261 → 63 ms; 4 utenti 86,6 → ~98 tok/s totali; identità dello speculative verificata. Obiettivo
2× non raggiunto: i matvec densi multi-token restano a ~100 GB/s (caricamenti q8_1 per token, servono kernel
DPAS: F3) e la copia dei logit (2,8 ms) richiede il campionamento sul dispositivo (F4).
(`docs/bench/2026-12-17-f1-iq4xs.md`, `docs/bench/2026-12-17-f1-verify.md`)

## F2 — Drafter a blocchi DFlash2 (la leva più grande, ×1,8–2,6 attesi)

**Prerequisiti**: DQ-1, F1.

**Come** (riferimento: `b-line/src/arch/common/dflash.cpp`, `kernels/drafter/dflash.cpp`,
`docs/drafting.md`):
1. Conversione / caricamento dei pesi (DQ-1) e `DFlashConfig` con i controlli di B-Line: `is_causal`,
   `num_target_layers` nullo, chiavi extra accettate solo ai valori neutri. **Convertitore fatto**:
   `rustico convert-dflash --src <cartella HF> --out drafter.gguf [--type bf16|q8_0]`
   (`crates/rustico-cli/src/convert_dflash.rs`, arch GGUF `dflash2`; provato solo su un drafter sintetico,
   i pesi veri di RadixArk non sono sul disco).
2. **Feature tap** in `rustico-model`: catturare per i layer 19, 23, 27, 31, 35 l'input dell'attenzione del
   layer successivo (mix HC dei 4 flussi, tap 1 di B-Line) in un buffer del dispositivo durante il passo.
3. Passata del drafter (5 layer: conv, q/kv, attenzione causale a blocchi 16q/2kv, MLP, lm_head condivisa
   o propria) come implementazione `Drafter` in `rustico-spec`; prima su CPU di riferimento, poi SYCL.
4. Catena di 8 token prima, alberi (7 nodi) dopo; `cut = 0` (verificare tutto) come default da misurare.
5. Rollback: snapshot per posizione già esistenti (D-044) + log di replay DeltaNet per 8 righe.

**Accettazione**: accettazione media ≥ 2,5 token per passo sul mix di F0; decode ≥ 150 tok/s con il drafter
sul kernel di oggi (poi sale con F3); greedy identico byte per byte con drafter acceso e spento.

**Fatto su CPU (2026-12-18, D-051)**: loader `dflash2`, feature tap (input del mixer del layer L + 1),
passata f32 di riferimento, catena di 7 nello scheduler (`run`/`serve --spec dflash2 --drafter`). Sul
riferimento CPU (4 prompt × 48 token): greedy identico con e senza drafter, **2,84 token per passo** (codice
6,71, matematica 2,56, chat 2,44, prosa 1,88; `docs/bench/2026-12-17-f2-dflash2-cpu.md`). Restano la passata
sul dispositivo, il tap con più utenti, gli alberi e la misura dei tok/s sulla B60.

**Sulla B60 (2026-12-18)**: matrici del drafter sul dispositivo (`OnBackend<SyclBackend>`), greedy identico;
passata ~12,5 ms (top-k della testa sul dispositivo), verifica 40 ms, decode 16 ms. Codice 62,6 → 112–119
tok/s, matematica 70,0, chat 45,7 e prosa 40,2 (sotto i 3,3 token per passo del pareggio; `docs/bench/2026-12-18-f2-dflash2-sycl.md`). Restano le attivazioni sul
dispositivo, il tap con più utenti e gli alberi.

## F3 — Kernel di decode per Xe2 (ESIMD + DPAS, fusioni)

**Prerequisito**: DQ-3. Obiettivo: ogni matvec pesante ≥ 70% della banda (oggi 40–190 GB/s).

**Come**, in ordine di peso nel profilo:
1. **Blocco MoE in 4 lanci**: route (top-k con chiavi a 32 bit), gate_up + SwiGLU, down, combine pesata,
   esperto condiviso come slot. Forme per 1, 2, 4, 8, 16 righe.
2. **HC fuse**: combine + RMSNorm in un lancio; SiLU + up + gate mix in un altro (`hc_fused.cpp`).
3. **GEMM ESIMD con `xmx::dpas<8,8>` bf16** anche a 1–2 righe, split-K e forme "una sola onda". Prima sui
   formati che si allargano facilmente (Q8_0, Q4_0, Q4_K/Q5_K), poi IQ con le griglie in SLM; misurare
   contro il dp4a attuale e tenere il migliore per tipo e forma.
4. Libreria a 256 GRF (`-doubleGRF`) solo per i kernel che fanno spill a 128.
5. Riduzione dei comandi per token (oggi 1.858): obiettivo < 600.

**Accettazione**: decode senza speculative ≥ 95 tok/s a profondità 0, ≥ 85 a 16k; golden e perplexity
invariati entro la tolleranza di P6; identità dello speculative.

## F4 — Campionamento e lm_head sul dispositivo

**Come**: lm_head a due stadi (logit a bassa precisione → shortlist di tile da 16 colonne → ricalcolo esatto
solo sui tile scelti) e greedy/top-k sul dispositivo; all'host torna l'id del token (o i candidati per il
campionamento con temperatura). I logit interi si scaricano solo se una richiesta chiede i logprobs.

**Accettazione**: nessun download da 1 MB per token in greedy; stesso token scelto del percorso attuale su
tutto il golden (o differenze spiegate da pari merito); tg migliorato di almeno quanto valeva la copia.

## F5 — Grafo del passo su Level Zero (rivedere D-045)

**Prerequisiti**: F3 (pochi nodi), F4 (nessuna copia in memoria paginabile alla fine del passo).

**Come** (riferimento: `Model::record_step_graph` / `run_graph`): chiave (righe, righe per segmento, parità
dei buffer, bucket della lunghezza del contesto); posizioni e lunghezze come dati sul dispositivo; buffer
fissi; LRU; ripiego senza grafo se la registrazione fallisce. Grafo anche per la passata del drafter.

**Accettazione**: Level Zero ≥ OpenCL in decode; guadagno misurato e salvato, altrimenti si chiude di nuovo.

## F6 — Prefill con XMX (obiettivo ≥ 3.000 tok/s)

**Come**:
1. **GEMM W·A8 con DPAS int8**: attivazioni quantizzate int8 per (riga, gruppo da 128); pesi riordinati al
   caricamento in tile per DPAS (passo esplicito e testato, AGENTS.md §5). Questo evita il collo di D-043
   (decodifica dei pesi in SLM a ogni tile): la decodifica si fa una volta, al caricamento, non a ogni prompt.
   Costo: memoria. Valutare (a) riordino solo dei formati a interi semplici, (b) riordino IQ → int8
   per gli esperti a parità di VRAM, (c) oneDNN come confronto.
2. Riferimento per il codice: shader coopmat di llama.cpp (MIT) e `w4a8_rows` / `onednn_pf` di B-Line.
3. **Flash attention con DPAS** per i layer QSA a gruppi di righe; **scan DeltaNet a chunk da 64 righe**.
4. Chunk di prompt da 4.096 righe, MoE ordinato per esperto con blocchi densi.

**Accettazione**: pp ≥ 3.000 tok/s a 4k–32k; top-1 del golden invariato (la condizione che fece scartare
`joint_matrix` in D-043).

## F7 — Throughput con più utenti

**Come**: passi a righe fisse (fino a 32) che mischiano verifica dei draft e decode di più slot; più draft
verificati per utente quando gli utenti sono 8–16; misurare 1/4/16 utenti con lo script di F0.

**Accettazione**: 4 utenti ≥ 300 tok/s totali; nessuna regressione a 1 utente.

## F8 — Facoltativi

- KV `int8` K / `int4` V (come `int8-v4`) per più contesto nella stessa VRAM.
- Esperti int8 come opzione di qualità (B-Line: KL 0,027 contro 0,061).
- Preset "fast" lato server (budget di thinking dimezzato): costa poco, ma è qualità, non velocità.

## Ordine e stima

| fase | dipende da | guadagno atteso (stima) |
|---|---|---|
| F0 | — | nessuno, serve a misurare |
| F1 | F0 | sblocca F2 |
| F2 | DQ-1, F1 | ×1,8–2,6 sul decode di un utente |
| F3 | DQ-3 | ×1,3–1,45 sul decode di base |
| F4 | — | qualche % + permette F5 |
| F5 | F3, F4 | qualche % (soprattutto Level Zero) |
| F6 | DQ-2/DQ-3 | ×6–7 sul prefill |
| F7 | F1, F2 | throughput multi-utente |

F2 e F3 si moltiplicano: con F3 sopra 95 tok/s e 2,5 token accettati per passo, il drafter porta sopra
l'obiettivo di 180 tok/s.
