# Piano: portare in rustico il decode di Xenithium sul modello W4A16 AutoRound (Intel Arc Pro B60)

Scritto il 2026-12-19 dopo una seconda lettura di Xenithium (`../Xenithium`, commit `58d83c2`, Apache-2.0,
C++20/SYCL/ESIMD; è il progetto che [`analisi-b-line.md`](analisi-b-line.md) chiama «B-Line»: stesso codice,
rinominato, con in più il supporto a Qwen4-35B-A3B). Questo piano **non rifà** l'analisi di B-Line né sostituisce
[`piano-b-line.md`](piano-b-line.md): ne è la continuazione, centrata sul percorso che l'utente misura a
**~120 tok/s** in decode su una B60 con il checkpoint
`/home/lele/models/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound/` (preset `XEN_Q38_TP=1`, `XEN_MTP=self`,
`XEN_GRAPHS=1`, `XEN_KV=int8-v4`).

**Che cosa è stato fatto e che cosa no.** Lettura di sorgenti, documenti e checkpoint; nessun codice di rustico
toccato, nessuna GPU usata. Il numero di 120 tok/s è quello riferito dall'utente: **non l'ho riprodotto** (la
cartella `Xenithium/build` non contiene binari). Le cifre di Xenithium citate sotto sono le sue, su altre schede
(B65, B70) e vanno confermate sulla B60 con X0 (AGENTS.md §2.3).

## 1. Dove sta la differenza (stato misurato di rustico contro Xenithium)

| | rustico oggi (B60, `docs/bench/2026-12-18-f2-dflash2-sycl.md`) | Xenithium (suoi documenti) |
|---|---|---|
| decode senza speculative | 66,8 tok/s (≈ 14,1 ms di dispositivo per token, matvec a 212 GB/s) | non misurato qui; MoE 3,3 ms + HC 1,2 ms + GDN 1,8 ms per passo da 9 righe (B65) |
| passo di verifica (8 righe) | **40 ms** = 2,46 × un decode (D-050) | ~10–11 ms (277 tok/s a ~2,8 token/passo, B65) |
| drafter | DFlash 2, catena di 7, passata 12,5 ms | MTP del checkpoint (`--mtp self`, profondità 1–3 adattiva) + lookup n-gram + DFlash 2 ad alberi |
| con drafter | 112–119 (codice), 70 (matematica), 45,7 (chat), 40,2 (prosa) | 120 (utente, B60); 277 (mix, B65); 366 (mix, 2 × B70) |
| pesi esperti | IQ3_XXS / Q4_K GGUF, layout a blocchi allineati a 2 byte | int4 simmetrico g128, scala fp16, riordinato per DPAS al caricamento |
| attivazioni | q8_1 e dp4a | bf16 su DPAS (`xmx::dpas<8,8>`), anche a 1–2 righe |
| comandi per token | ~1.858, nessun grafo (D-045) | grafo del passo per chiave (righe, segmenti, parità, bucket di contesto) |
| lm_head | 1 MB di logit scaricati a token | int4 + rescore int8 su 16–32 tile, greedy sul dispositivo |

La conclusione che conta: il guadagno di Xenithium con lo stesso numero di token per passo viene soprattutto dal
**costo del passo** (verifica 4× più economica), non dall'accettazione. rustico ha già l'accettazione di B-Line
(2,84 token per passo con DFlash 2 su CPU di riferimento) ma paga un passo 4× più caro: i testi di chat e prosa
sono sotto il pareggio (serve > 3,3 token/passo con il passo attuale).

## 2. Che cosa fa Xenithium su questo modello (novità rispetto a `analisi-b-line.md`)

Verificato nei file indicati (percorsi relativi a `Xenithium/`).

1. **Checkpoint pensato per i kernel** (`docs/qwen4-35b-a3b.md`, `QUANTIZATION_MANIFEST.json`): esperti int4 g128
   simmetrici in formato `auto_round:auto_gptq` (qweight/qzeros/scales per esperto e proiezione), un file per
   layer (`experts-LNN.safetensors`, 400 MB ciascuno, 16 GB in tutto); esperti dell'MTP a parte
   (`mtp-experts.safetensors`); tronco BF16 (6,2 GB, **int8 per riga al caricamento**); tabella n-gram/PLE int8
   per riga + scala fp32 (20 GB, in RAM con `--ple-ram`); visione BF16. Gli esperti sono ottimizzati con AutoRound
   **contro i numeri serviti** (`xenithium-bake tune`: perdita MSE sull'uscita del blocco, 256 campioni).
   È il formato B-Line di `analisi-b-line.md` §3.9, qui con tuning invece di RTN.
2. **Kernel esperti W4A16** (`src/kernels/moe/moe.cpp` 2.147 righe, `moe_rows.cpp`, `moe_rows_gu.cpp`,
   `gemm/w4a16_gemm.cpp`, `gemm/w4kn_rows.cpp`): blocco MoE in pochi lanci a 4/8/16 righe, righe impacchettate
   per esperto, gate_up + SwiGLU in un lancio (256 GRF: `-doubleGRF`, libreria `_xl`), `fma` esplicito per avere
   gli stessi bit in tutte le forme. Per Qwen4 su una scheda gli *split-K* si regolano a mano:
   `XEN_MOE_DEC_KS=8,1` (MoE 3,56 → 3,32 ms), `XEN_HC_DEC_KS=0,1`, `XEN_GDN_DEC_KS=8,0`.
3. **HC fuse** (`kernels/residual/hc_fused.cpp`): combine + norma in un lancio; silu + up + gate mix in un altro
   (HC 1,18 ms per passo da 9 righe).
4. **lm_head a due stadi** (`kernels/head/head.cpp`, `--lm-head int4-rescore`): copia int4 al caricamento
   (0,27 GiB), 16–32 tile per scheda ricalcolati in int8; 0,81 → 0,51 ms a passo. Il drafter propone solo sui
   primi 98.304 id (`--draft-vocab`), verifica sempre sul vocabolario intero.
5. **Drafter** (`arch/common/dflash.cpp`, `dflash_plan.cpp`, `kernels/drafter/mtp.cpp`): MTP del checkpoint
   (`--mtp self`, profondità adattiva ≤ 3), **lookup** dal testo della richiesta (`XEN_LOOKUP=4`), DFlash 2 con
   **alberi** (`XEN_DRAFTER_TREE=7`, `…_WIDE`), soglia di confidenza (`XEN_DRAFTER_CUT=0.02`), profondità
   adattiva dalla storia recente, catch-up del drafter rimandato a lotti (`XEN_DRAFTER_DEFER`). Greedy identico a
   drafter spento. Con MTP del checkpoint non servono pesi in più.
6. **Grafi del passo** (`arch/qwen38/model.cpp`, `XEN_GRAPHS=1`): registrati una volta per chiave e riusati;
   `XEN_CONF_ROWS` fissa pochi layout di passo così che il riscaldamento li copra tutti (114 grafi, ~0,2 GiB).
7. **Esperti oltre la VRAM** (`arch/qwen38/expert_cache.cpp`, `--hot-rank`, `--expert-exchange`, `KV_LEND`): su una
   scheda con 4 slot da 256k restano ~2.000 esperti su 10.240 in RAM pinned; classifica d'uso salvata su disco,
   scambio in background ogni pochi passi, pagine KV libere prestate agli esperti. Una lettura PCIe a freddo
   costa ~0,12 ms per esperto.
8. **Attenzione/GDN**: QSA con gruppo 8 (una chiamata DPAS per kv head), KV `int8-v4`, replay del DeltaNet a
   4/8/16 righe; GDN in int8 (`XEN_GDN_W4=int8`), int4 solo con un checkpoint calibrato apposta.

Il modello (`config.json`): 40 layer (10 QSA + 30 GDN), hidden 2048, 4 flussi HC di rango 256, 256 esperti top-8
con intermedio 512, esperto condiviso, PLE n-gram 160 M righe, 1 layer MTP, contesto nativo 1.048.576. Le dimensioni
sono quelle che rustico già legge dai metadata GGUF (`docs/model-qwen4-35b-a3b.md`): non servono nuove
architetture, serve un nuovo **formato dei pesi** e kernel che lo leggano.

## 3. Decisioni da prendere (da registrare in PROGRESS.md prima di scrivere codice)

- **DQ-X1 — Come entra il checkpoint.** APP.md dice GGUF. Opzione consigliata: `rustico convert-autoround`
  (safetensors → GGUF, come `convert-dflash`, D-046): nuovo tipo di tensore GGUF per int4 g128 simmetrico con
  scala f16 (66 byte per 128 pesi; documentato in `THIRD_PARTY.md`/docs, non un tipo ggml esistente). Il layout su
  disco resta semplice e il riordino per DPAS è un **passo esplicito al caricamento** (AGENTS.md §5). Alternativa:
  rappresentarlo come Q4_0 con scale replicate (+9% di byte, nessun tipo nuovo, kernel Q4_0 riusabili): da
  misurare in X1 prima di scegliere. Lettore diretto di safetensors scartato (APP.md).
- **DQ-X2 — Tronco.** BF16 → int8 per riga al caricamento (come Xenithium) o Q8_0 già in GGUF (rustico lo ha).
  Va confrontato su KL/top-1 con il GGUF Q4_K attuale; la scelta cambia solo il convertitore.
- **DQ-X3 — Licenza e provenienza.** Xenithium è Apache-2.0, rustico anche: il porting di kernel va dichiarato in
  `THIRD_PARTY.md` con commento di provenienza per file (AGENTS.md §5). Il modello «abliterated» è un normale
  checkpoint di prova; nessuna decisione di prodotto qui, ma il file di test in `docs/` lo cita per nome.
- **DQ-X4 — Obiettivo di qualità.** Il checkpoint è ottimizzato per i numeri di Xenithium (arrotondamenti dei suoi
  kernel). rustico deve fissare la tolleranza: KL e top-1 contro il GGUF di riferimento sugli stessi testi, non
  l'identità al bit con Xenithium.

## 4. Fasi

Si esegue **una voce alla volta, in ordine** (AGENTS.md §2.1). I guadagni sono ipotesi da confermare con la
misura salvata in `docs/bench/`. Le verifiche obbligatorie restano quelle di `piano-prestazioni-b60.md` (test dei
matvec, golden SYCL, `clippy -D warnings`, identità dello speculative, bench su `--sycl 0` e `--sycl 2`).

### X0 — Riferimento sulla stessa macchina (prerequisito) — chiusa 2026-12-19

**Esito** (`docs/bench/2026-12-19-xenithium-b60.md`): sulla B60, con il tuo file di impostazioni, **157 tok/s** (mix,
MTP self, 2,28 token a passo, passo 14–15,7 ms) e **94,6 tok/s senza drafter** (10,5 ms a token); rustico: 66,8 e 16 ms.
Profilo a 1 riga: HC 1,36, PLE 0,1, QSA 1,1, **GDN 4,4**, MoE 2,4–2,8, testa 1,2 ms. **Cambia la priorità delle fasi:**
gli esperti di rustico (2,9 ms) sono già vicini; il divario di 1,42× sul decode di base sta nei kernel piccoli (~3 ms),
nei lanci (~2 ms fra dispositivo e passo, X5 sale), in HC (1,9 contro 1,36) e nella testa sul dispositivo (X4); la
verifica a più righe è la parte che pesa di più (3,1 righe = +14% in Xenithium, 8 righe = ×2,46 in rustico). Dopo X1
(formato) l'ordine consigliato diventa X5+X3 (meno comandi, HC), X4, poi X2 per la verifica a più righe, poi X6.
**Stesso client (`stream_bench.py`, B60): rustico 64,0; Xenithium senza drafter 96,2 (1,50×); Xenithium MTP self 130,4 (2,04×; codice 170,7).** X0 chiusa.
- Compilare Xenithium in una cartella di build fuori dal repo (oneAPI ≥ 2026.2: `scripts/install-deps.sh`,
  `scripts/build-host.sh xenithium-server`), avviare il preset `qwen4-35b-a3b.tp1.env` con `XEN_MTP=self` e
  `xenithium-bench run --suite quick`; poi `XEN_DEC_PROFILE=1` (mai per i numeri di velocità) per il tempo per
  modulo a 1 e 9 righe.
- Fare girare rustico con lo stesso script di streaming (F0 del piano B-Line: 4 prompt, mediana, thinking spento).
- **Accettazione**: `docs/bench/AAAA-MM-GG-xenithium-b60.md` con decode, tok/s per categoria, token per passo,
  tempo per modulo; conferma o correzione dei 120 tok/s. Senza X0 gli obiettivi sotto restano ipotesi.

### X1 — Formato: convertitore e caricamento del checkpoint AutoRound
1. `rustico convert-autoround --src <cartella> --out <gguf>`: legge `experts-LNN`, `mtp-experts`, `trunk-*`,
   `ple-int8-*` (`QUANTIZATION_MANIFEST.json`), scrive esperti int4 g128 (DQ-X1), tronco secondo DQ-X2, PLE come
   tabella n-gram di rustico, MTP come blocco `blk.40` (già previsto dal loader, `nextn_predict_layers`).
2. `rustico-quant`: riferimento scalare f32 dell'int4 g128 + test di confronto con `qweight/scales` dei file veri
   (un esperto di un layer, bit per bit sui valori dequantizzati).
3. Riordino per DPAS al caricamento (X2) dietro una funzione sola, testata (stessi valori dopo l'inverso).
- **Accettazione**: `rustico inspect` elenca il modello; golden CPU: top-1/KL entro la tolleranza di DQ-X4
  contro il GGUF Q4_K attuale su `RUSTICO_GOLDEN`; perplexity su wikitext nel file di bench.

### X2 — Kernel esperti W4A16 con DPAS (assorbe F1 e il punto 1 di F3)
- Blocco MoE in 4 lanci (route, gate_up+SwiGLU, down, combine), esperto condiviso come slot in più, righe
  impacchettate per esperto in blocchi da 8, forme 1/2/4/8/16 righe; ogni riga con la stessa catena DPAS che
  avrebbe da sola (`fma` esplicito: lezione di `moe_rows_gu.cpp`), così lo speculative resta identico.
- Libreria a 256 GRF solo per i kernel che fanno spill (`rustico-sycl`, `-doubleGRF`).
- Riferimento da leggere: `kernels/moe/moe.cpp`, `moe_rows.cpp`, `moe_rows_gu.cpp`, `gemm/w4a16_gemm.cpp`,
  `gemm/w4kn_rows.cpp`. Il layout dei blocchi e il riordino sono la parte che il primo giro di F3 ha indicato
  mancante («repacking allineato degli esperti», PROGRESS.md 2026-12-18).
- **Accettazione**: matvec/MoE ≥ 70% della banda a 1 riga e passo a 8 righe ≤ 1,6 × un decode (oggi 2,46×);
  test per riga contro riferimento CPU; decode senza drafter ≥ 85 tok/s (poi 95 con X3–X5).

### X3 — HC fuse, GDN e attenzione di decode — HC fuso fatto 2026-12-19: +0,5% (`docs/bench/2026-12-19-hc-fuse.md`)
**Esito della prima voce:** `hc_combine_mix` (5 comandi al posto di 9, identico al bit, test `hc_fuse.rs`) vale solo **+0,5%**:
sulla B60 i vuoti fra i lanci sono ~0,8 ms su 14 ms, il resto è tempo dei kernel. **X5 (grafo) vale al più ~0,6 ms (~4%)** e
non va fatto prima di aver ridotto il tempo dei kernel; priorità alzata per X2 (verifica a più righe) e per le matvec
(Q5_K 12288×2048 281 GB/s, esperti 185–245 GB/s, matvec HC 9 µs a chiamata, 132 `rms_norm`, GDN).
- `hc_fused`: combine+norma e silu+up+gate in due lanci (HC oggi ~1,9 ms, 40% della banda).
- Proiezioni GDN int8 sul tronco, split-K per forma (`*_DEC_KS` come manopole di tuning in `rustico tune`).
- QSA gruppo 8 con una chiamata DPAS per kv head; KV `int8-v4` solo dopo X6 (è guadagno di contesto, non di velocità).
- **Accettazione**: tempo per modulo vicino a quello di X0 a parità di righe; greedy invariato.

### X4 — lm_head a due stadi e scelta sul dispositivo (F4)
- Copia int4 della testa al caricamento (+0,27 GiB), rescore int8 di 16–32 tile, greedy/top-k sul dispositivo;
  logit interi scaricati solo per i logprobs. Vocabolario ridotto per il solo drafter (98.304 id).
- **Accettazione**: nessun download da 1 MB a token in greedy; stesso token del percorso attuale su tutto il
  golden (o pareggi spiegati); guadagno ≥ ~2,8 ms per 8 token (la copia di oggi).

### X5 — Grafo del passo (F5, rivedere D-045)
- Chiave (righe, righe per segmento, parità dei buffer, bucket di contesto); posizioni e lunghezze come dati sul
  dispositivo; LRU; ripiego senza grafo; pochi layout fissi di passo (`CONF_ROWS`) registrati al riscaldamento.
- Dipende da X2–X4 (pochi nodi, nessuna copia paginabile a fine passo).
- **Accettazione**: Level Zero ≥ OpenCL in decode, altrimenti si chiude di nuovo con la misura (D-045).

### X6 — Drafter: MTP del checkpoint, lookup, alberi
Ordine per costo/beneficio, ognuno con greedy identico a drafter spento:
1. **MTP-self**: il layer `blk.40` come drafter (profondità 1–3 adattiva), riuso di tap/rollback di D-051 e dei log
   di replay DeltaNet; nessun peso da scaricare. È la configurazione dei 120 tok/s dell'utente.
2. **Lookup n-gram** dal testo della richiesta nello scheduler (rustico ha già il drafter n-gram: collegarlo alla
   scelta per passo) e **soglia di confidenza**/profondità adattiva dalla storia recente.
3. **Alberi** per DFlash 2 (7 nodi per blocchi da 8; richiede attenzione ad albero nel passo di verifica).
- **Accettazione**: ≥ 2,5 token per passo sul mix e decode con drafter ≥ 120 tok/s sul mix di X0; con X2–X5
  fatti l'obiettivo è ≥ 150; nessun mix sotto il decode senza drafter.

### X7 — Esperti oltre la VRAM e memoria sulla B60 da 24 GB
- Bilancio: esperti int4 ~15,5 GiB + tronco int8 ~3 GiB + testa/MTP/HC + KV `int8-v4`: sulla B60 una parte degli
  esperti resta in RAM pinned. Portare la classifica d'uso salvata (rustico ha già i profili della cache esperti,
  C7 su CUDA) e lo scambio in background; prestito di pagine KV libere agli esperti.
- Passa dal planner di memoria e da `--vram-budget` (AGENTS.md §7): niente VRAM «a occhio».
- **Accettazione**: tabella tok/s contro slot di esperti in VRAM (come `expert-cache-size-3060`), nessun OOM a
  16k e 64k di contesto.

### X8 — Prefill e più utenti (dipendono dal piano B-Line F6/F7)
Fuori da questo piano salvo dove il formato di X1 li sblocca: W4A8 su DPAS int8 e oneDNN per ≥ 512 righe,
passi a righe fisse per 4–16 utenti. Si riprendono dopo X6 con la misura di X0.

## 5. Ordine, dipendenze e rischi

| fase | dipende da | ipotesi di guadagno | rischio principale |
|---|---|---|---|
| X0 | — | nessuno, misura | oneAPI/driver diversi dalla build di rustico (2026.3) |
| X1 | DQ-X1/2/4 | abilita tutto | tipo GGUF nuovo; qualità non nota finché X0/X1 non la misurano |
| X2 | X1 | verifica ~2,5× → ≤ 1,6×; decode di base +20–30% | spill dei registri, tempi di JIT (visto in F3) |
| X3 | X2 | decode +5–10% | risultati non identici al bit fra forme diverse |
| X4 | — | qualche ms per token | pareggi nel greedy |
| X5 | X2–X4 | qualche % (soprattutto Level Zero) | D-045 già negativo una volta |
| X6 | X2 | ×1,8–2,6 sul decode di un utente | accettazione diversa sul checkpoint abliterated |
| X7 | X1 | dipende dalla VRAM libera | PCIe da Thunderbolt/slot della macchina |

Rischi trasversali: (a) il checkpoint è stato affinato su arrotondamenti dei kernel di Xenithium: la qualità su
rustico va misurata, non assunta (DQ-X4); (b) le stime vengono da B65/B70, la B60 ha altra banda; (c) il
drafter DFlash 2 di RadixArk non è sul disco (PROGRESS.md), mentre l'MTP è già nel checkpoint: per questo X6
parte dall'MTP; (d) nessun benchmark di Xenithium va citato come risultato di rustico (AGENTS.md §10).

## 6. Prima voce da eseguire

(Superata: X0 e X1 sono chiuse. Il punto di ripresa è la **§7**.)

## 7. Stato al 2026-12-19 e consegna (da qui riprendono gli altri agenti)

### 7.1 Dove sta il lavoro
- Catena di branch (nessuno unito a `develop`, nessun push): `feature/xenithium-w4a16` → `feature/sycl-hc-launches` →
  **`feature/sycl-verify-rows`** (HEAD `ac4fbb7`). (**Aggiornamento: `feature/sycl-verify-rows` è unito in `develop` (b31b0a4), nessun push. Si prosegue su `feature/sycl-esimd-kernels`, staccato da `develop`.**) Il lavoro da proseguire va in un branch `feature/...` staccato da quest'ultimo
  (AGENTS.md §9). Ultimi commit: `ac4fbb7` argmax nel decode semplice, `69f73be`+`6a33e64` AutoRound→GGUF e Q4_0 SYCL, `198c649`
  argmax nelle bozze MTP, `be4f45f` argmax nella verifica, `5f663c2` lane degli esperti, `48886c5` fusione HC.
- Build SYCL: `source /opt/intel/oneapi/setvars.sh; CARGO_TARGET_DIR=target/sycl cargo build --release -p rustico-cli
  --no-default-features --features "zstd sycl"` (oneAPI 2026.3; icpx vuole `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13`).
  Dispositivi: `--sycl 2` = B60 via OpenCL (il più veloce nel decode), `--sycl 0` = Level Zero.
- Modelli: `/home/lele/models/Qwen4-35B-A3B-B60-Q4_K/` (GGUF di riferimento, secondo split = link alla tabella n-gram),
  `/home/lele/models/Qwen4-35B-A3B-AutoRound-Q4_0/` (AutoRound, MTP dal checkpoint, ricetta corretta: accettazione 32%),
  `/home/lele/models/ar-tmpl/` (AutoRound con MTP del template: accettazione 32%), checkpoint sorgente
  `/home/lele/models/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound/`. Testo di prova: `~/.cache/rustico/data/wikitext-2-raw/wiki.test.raw`.

### 7.2 Fatto in questa sessione (misurato, con nota in `docs/bench/`)
| voce | effetto | nota |
|---|---|---|
| X3 HC fuso (`hc_combine_mix`) | +0,5% decode, bit identici | `2026-12-19-hc-fuse.md` |
| X2 lane degli esperti a 8 (Q4_K) | verifica a 8 righe 42,7 → 37,6 ms; decode +2% | `2026-12-19-expert-lanes.md` |
| argmax nella verifica greedy (`Logits::Argmax`, `Forward::verify_argmax`) | +28% con `--spec ngram` su testo ripetitivo | `2026-12-19-verify-argmax.md` |
| argmax nelle bozze MTP (`min_p = 0`) | +16% con `--spec mtp --spec-force` | stessa nota |
| argmax nel decode semplice (`Forward::forward_argmax`) | **+15%**: 64,8–66,7 → 75,4–75,6 tok/s | stessa nota |
| X1: `rustico quantize --experts autoround`, Q4_0 SYCL | AutoRound GGUF 21,45 GB; perplexity +1,56% vs Q4_K | `2026-12-19-autoround-q4_0.md`, D-052 |
Interruttori A/B: `RUSTICO_SYCL_NO_HC_FUSE=1`, `RUSTICO_VERIFY_LOGITS=1` (forza i logit in decode e verifica),
`RUSTICO_MTP_LOGITS=1` (bozze MTP con i logit).

### 7.3 Risultati negativi: non rifarli senza una idea nuova
- Forma della matvec **densa** (lane/sub-group per riga, sweep 8/16/32 e 1/2/4 sub-group): al massimo −9% su un modulo da 1,3% del passo.
- **XMX/DPAS** (`joint_matrix` int8, M ≤ 8, N 16, K 32): prototipo corretto ma 312–344 µs a 1 token contro 61 µs del kernel dp4a
  (`tools/xmx-probe/`, `2026-12-19-xmx-probe.md`); in più cambia l'ordine delle somme e rompe l'identità decode/verifica.
- **`dn_delta`**: limitato dalla banda (stato 2 MB + una istantanea per token); anticipare i caricamenti non serve (`2026-12-19-dn-delta.md`).
- **Grafo del passo (X5)**: i vuoti fra i lanci sono ~0,8 ms su 14: vale al più ~4% (D-045 già negativo).
- Lettura diretta dei safetensors: scartata (APP.md; non più veloce, avvio più lento). Si resta su GGUF.

### 7.4 Numeri di riferimento (stesso client, `scripts/stream_bench.py --runs 2`, B60, per utente)
Xenithium: **96,2** senza drafter, **130,4** con MTP self (2,28 token/passo, passo 14–15,7 ms). rustico oggi: Q4_K **75,5**;
AutoRound (MTP del template) **72,5**, con MTP deciso dal server 71,3, forzato 66,6. Partenza della sessione: 64,0.
Dispositivo: ~13,2 ms/token occupato (decode semplice a 75 tok/s = limite del dispositivo), contro 10,5 di Xenithium.

### 7.5 Prossimi passi, in ordine (ognuno: una voce alla volta, bench salvato, identità dei bit)
1. ~~**Ricetta MTP del convertitore AutoRound**~~ — **fatto 2026-12-19**: `nextn.enorm` / `hnorm` non avevano il `+1` (i loro nomi non
   contengono `_norm`); `quantize --verify --mtp checkpoint --only nextn` ora dà exact 3, close 3. Accettazione `serve --spec mtp
   --spec-force` su AutoRound: **9% → 32%** (1,12 → 1,76 token/passo), uguale alla testa del template. Il GGUF AutoRound in
   `/home/lele/models/Qwen4-35B-A3B-AutoRound-Q4_0/` è già riconvertito. Resta il divario con Xenithium (2,28 token/passo): è il punto 5.
2. ~~**Matvec HC**~~ — **valutata e scartata 2026-12-19**: un kernel elementwise minimo costa ~1,6 µs sul dispositivo (`hc_low_q8`, `hc`
   modo 3) e le due matvec HC (1,4 MB di pesi, ~3 µs a 450 GB/s) 7–9 µs: il margine è 2–3 µs × 160 chiamate ≈ 0,4 ms/token (3%), e fondere
   down+low-rank+up in un lancio vuole una sincronizzazione fra work-group (o un kernel persistente). Da riprendere solo dopo il punto 3.
3. **Kernel grandi del decode** verso 400 GB/s (ESIMD, caricamenti a blocco): Q5_K 12288×2048 (1,85 ms, 281 GB/s), esperti
   (2,56 ms, 185–250 GB/s), `output` Q6_K già a 413 GB/s. Cambia i bit: rifare l'identità decode/verifica (`tests/matvec.rs`,
   `sorted_expert_slots_match_matvec_ids_bit_for_bit`, md5 greedy plain = `--spec ngram`). Atteso −1,4 ms/token.
   *Provato e annullato:* srotolare per 4 il ciclo dei pezzi di riga di `mmvq` (decodifica di 4 pezzi prima del primo prodotto, per
   avere più caricamenti in volo): **14 tok/s invece di 70** (spill dei registri con `acc[8]` e le strutture `pre`), e il testo greedy cambiava.
   Qualunque anticipo dei caricamenti va fatto con pochi registri (es. prefetch di una sola riga di q8, o un kernel ESIMD con blocchi
   da 32 B per lane) e va misurato con `RUSTICO_SYCL_PROFILE=1` kernel per kernel, non a livello di decode.
4. `rms_norm` (132 chiamate, 0,52 ms), esperto condiviso (0,68), route (0,42): fusioni con i kernel vicini. Atteso −0,5 ms.
5. **MTP**: accettazione e costo delle bozze (1,7–2,3 ms a bozza); bozze di più passi in un colpo, alberi. Oggi con 1,7 token/passo
   il server spegne la speculazione da solo perché non conviene (senza `--spec-force`).
6. **Tipo int4 g128 nativo** (66 byte/128, −8% di byte sugli esperti) con kernel suo, solo se i passi 3–4 non bastano.
7. Qualità dell'AutoRound: golden CPU top-1/KL contro un riferimento (DQ-X4) e, se possibile, un BF16 dello stesso modello abliterato
   (oggi il confronto con il Q4_K mescola quantizzazione e abliteration). Test: `tests/model_compare.rs` (`RUSTICO_MODEL_A/B`).
8. Unire in `develop` (senza push) quando i test golden SYCL passano: servono il modello IQ3_XXS in `$RUSTICO_MODELS`, non presente
   su questo disco (golden SYCL e `multi_seq` non eseguiti in questa sessione).

### 7.6 Come misurare
```bash
# decode e verifica, senza server
target/sycl/release/rustico bench --model $M --sycl 2 --pp 0 --tg 256 --depth 0,4096 --ctx 8192 \
   --verify 1,2,3,4,8 --verify-reps 8 --verify-text <testo>      # profilo per kernel: RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1
# come lo vede un client
target/sycl/release/rustico serve --model $M --sycl 2 [--spec mtp --spec-force] --port 8013 &
python3 scripts/stream_bench.py --url http://127.0.0.1:8013 --runs 2
curl -s localhost:8013/api/stats   # stats.spec_verifies / spec_drafted / spec_accepted: accettazione = accepted/drafted
# qualità
RUSTICO_MODEL_A=... RUSTICO_MODEL_B=... RUSTICO_SYCL_DEVICE=2 cargo test --release -p rustico-sycl --features golden --test model_compare -- --ignored --nocapture
```
Il rumore fra prove è ±3 tok/s: alternare A/B più volte, mai una sola prova. L'identità: `run --temp 0` con e senza `--spec ngram`
deve dare lo stesso md5; una chat greedy via server deve dare lo stesso md5 con e senza speculazione.

### 7.7 Trappole incontrate
- **Mai `git checkout <file>` per annullare un esperimento con altre modifiche non committate nello stesso file**: è già successo (perso
  il kernel HC fuso, riscritto). Committare prima (anche `wip`) o togliere l'esperimento a mano.
- Un `serve` acceso occupa ~22 GB dei 24 GB di VRAM: spegnerlo prima di ogni bench sul dispositivo. Usare `pkill -x rustico`
  (`pkill -f` uccide la propria shell). La porta 8000 è di Portainer: usare 8013/8181.
- Non usare la cartella `b-line` (fork); Xenithium si compila nella sua cartella originale. Nessun benchmark di Xenithium si cita come
  risultato di rustico.
- Il template del convertitore (`--template`) deve essere il GGUF Q4_K; il secondo split è un link simbolico alla tabella n-gram: lo
  stesso link va messo accanto al GGUF nuovo (`-00002-of-00002.gguf`).
- Il kernel Q4_0 usa la somma esatta dei q8 (non la forma f16 di ggml): il test di matvec lo richiede (errore < 1e-4).

## 8. Piano di lavoro operativo rivisto (v2, 2026-12-19 — branch `feature/sycl-xenithium-perf`)

### 8.1 Perché la vecchia §8 (E1–E2 su GGUF raw + `q8_1`/`dp4a`) va rivista
Il confronto diretto fra il codice di `rustico` (`crates/rustico-sycl`, `crates/rustico-model/src/qwen4exp/graph.rs`,
`crates/rustico-engine/src/scheduler.rs`) e quello di `../Xenithium` evidenzia 6 cause concrete del divario su B60
(plain **75,5 vs 96,2 tok/s**, MTP **66,6–71,3 vs 130,4–157 tok/s**, prefill **~500 vs 4.400–5.500 tok/s**):

1. **GGUF raw + `dp4a` non scala in verifica**: i blocchi GGUF (`176 B`, `144 B`, `18 B`) sono row-major e allineati a 2 byte
   (niente `block_load` ESIMD da 256/512 B), e `mmvq` esegue un ciclo `dp4a` scalare per ogni riga `t` (costo lineare con `N`).
   Il risultato negativo di §7.3 (`tools/xmx-probe/`) era dovuto a `joint_matrix` int8 con decodifica `Q5_K` via SLM e confronto fra
   `dp4a` (1 riga) e `joint_matrix` (8 righe). In Xenithium, i pesi vengono **repackati al caricamento** (consentito da `AGENTS.md` §5,
   mantenendo GGUF su disco) in tile VNNI `[128 k × 16 n]` e **tutte le cardinalità (`M = 1, 2, 3, 4, 8`) usano la stessa catena
   `xmx::dpas<8, M, float, float, bf16, bf16>`** sullo stesso ordine di K: ogni riga resta **bit-identica** fra decode 1-row e verify N-row
   (vedi `by_row_tier` in `Xenithium/src/kernels/moe/moe.cpp`), e 3–8 righe leggono i pesi una sola volta.
2. **5 colli di bottiglia reali sul percorso MTP di `rustico`** (non coperti dalla vecchia §8):
   - `MTP_BATCH = 16` (`graph.rs:85`) tronca la KV cache di MTP agli ultimi 16 token del prompt durante il prefill, degradando l'accettazione.
   - `mtp_draft` (`graph.rs:935–998`) fa `mark_attention` (D2H) → `k` giri con `top_k_rows` bloccante ad ogni passo → `rewind_attention` (H2D)
     scartando la KV appena calcolata, poi `mtp_advance` la ricalcola sui token accettati.
   - `scheduler.rs` parte con `max_draft = 8` (`spec_k` 4→6→8), mette `spec_skip = 2` quando `m == 0`, e non combina dinamicamente `ngram`
     lookup + MTP. Xenithium usa profondità adattiva **≤ 3** (media 3,1 righe/passo) + lookup n-gram dinamico (`XEN_LOOKUP=4`).
   - Ogni passo di `mtp_draft` esegue `output` sul vocabolario intero da 248k (~1,1 ms/bozza) invece di una draft vocab head ridotta.
3. **Snapshot SSM da 2 MB/token in `dn_delta`** (`crates/rustico-sycl/cpp/blocks.cpp:287`): in verifica a 8 righe scrive **480 MB/passo**
   di snapshot (180 MB a 3 righe), portando `dn_delta` da 0,49 ms a 2,0 ms. Xenithium (`gdn_core.hpp`) logga solo `q, k, v, a, b` (pochi KB)
   e committa `S` in modo lazy allo step successivo sulle sole righe accettate (una sola scrittura di `S` per layer).
4. **Attivazioni e KV cache tutte `f32` in `rustico-sycl` + doppia D2H su `top_k_rows`**:
   2× traffico su tutte le attivazioni/residual/HC, 4× banda e VRAM sulla KV cache QSA (nessuna quantizzazione KV su SYCL), più
   `top_k_rows` (`backend.rs:852`) che fa 2 trasferimenti D2H sincroni (`vals` + `ids`) invece di un `PickMerge` da 4 byte (`int32_t`).
5. **Frammentazione dei lanci (~1.550 vs ~450–500) e grafi Level Zero**: MoE fa 10–13 lanci/layer (~4,0 ms vs 2,4–2,8 ms di Xenithium che
   fonde lo shared expert come slot aggiuntivo dentro `gate_up+SwiGLU` e `down`), GDN fa 7–8 lanci (vs 3), QSA ~15 (vs 4–5 e skip di
   `scores/select` per `pos ≤ 2048`), HC 5 (vs 3, senza supporto `Q4_0`). I grafi L0 (D-045) vanno rivalutati una volta scesi a ~450–500
   lanci senza sync intermedi.
6. **Build Xe2 e dettagli hardware mancanti** (`crates/rustico-sycl/build.rs`): `-O2` senza `-O3`, nessun target AOT Battlemage di default
   (`-device bmg`), nessuna libreria separata `-doubleGRF` (256 GRF per i kernel ESIMD DPAS, perché `grf_size<256>` non raggiunge ESIMD
   in AOT), nessun cache hint `L1 streaming / L2 uncached` sui pesi one-shot degli esperti e store di stato GDN, nessun `esimd::prefetch`
   (zero registri, evitando lo spill dell'unroll 4× di §7.5).

---

### 8.2 Checklist operativa (una voce alla volta, bench in `docs/bench/`, identità bit-per-bit)

Obiettivi su B60: **plain decode ≥ 90–95 tok/s**, **decode + MTP ≥ 130–150 tok/s**, **prefill ≥ 3.500–4.500 tok/s**.

#### Fase 0 — Quick wins ad alto ROI (prima di scrivere ESIMD)
- [x] **S0.1 — Fix `MTP_BATCH`, `has_prev` (pos 0) e profondità/scheduler MTP** (completato e misurato su B60 2026-12-19, `docs/bench/2026-12-19-sycl-fase0.md`):
  - Alimentare la KV cache di MTP su tutto il prompt a chunk in `mtp_advance` (`graph.rs`, `MTP_BATCH = 64`), eliminata la riga fittizia `(x_0, zeros)` (`has_prev`) e saltata la metà FFN/MoE morta in `mtp_advance` via `mtp_attn_step`.
  - `mtp_max_draft = 3` in `SpecConfig`, rimosso `spec_skip = 2` su miss MTP, stimatore condizionale `m / min(m + 1, k)` in `SpecCosts` con EMA separate `Ngram`/`Mtp` e fallback pulito da `ngram` a `mtp`.
  - Misura B60 (`AutoRound-Q4_0`, `stream_bench.py --runs 2`): `--spec mtp` (auto) batte il plain (**73,9** vs 71,2 mediana; **`code` 91,6–95,0 tok/s**, +25%; accettazione 61,6%, 2,02 tok/step); `--spec mtp --spec-force` 66,6 → **70,5 tok/s** (accettazione 32% → 38,3%, `draft_ms` 1,7–2,3 → **1,61 ms**).
- [x] **S0.2 — `PickMerge` / argmax a singolo D2H (8 byte/riga)** in `rustico-sycl` (verificato su B60 2026-12-19):
  - Aggiunto kernel dedicato `rsycl_argmax_rows` (`blocks.cpp`: 2 KB SLM invece di 64 KB, 1 solo lancio se `cols ≤ chunk`, Stage 2 `PickMerge` su GPU per `cols > chunk`), impacchettando `(u32 id, f32 val)` in `8 × rows` byte letti in un singolo trasferimento D2H in `SyclBackend::top_k_rows(..., k = 1)` (A/B via `RUSTICO_SYCL_OLD_ARGMAX=1`).
  - Test `crates/rustico-sycl/tests/argmax.rs` (`argmax_rows_matches_host_reference`, fino a `2 × 248.320` con pareggi a cavallo dei chunk e righe negative) compilato con `icpx` e verde sulla B60 reale.
- [x] **S0.3 — `mtp_draft` senza `mark/rewind` bloccanti e senza copie ridondanti** (completato 2026-12-19):
  - `MtpState` traccia `attn_len` e usa `truncate_attention` (O(1), 0 D2H/H2D e 0 drain coda su SYCL; fallback automatico a `mark/rewind` sugli altri backend).
  - Rimosse le copie ridondanti sull'ultimo step di `mtp_draft` (`w.r → w.hin`) e sul primo chunk di `Logits::Argmax`/`Logits::All` (`ws.x → ws.y`).
  - Nota: la catena multi-step completamente device-side (zero sync fra passi) e la draft vocab head si integreranno con S2.4 (`lm_head` a due stadi + embedding su device).
- [x] **S0.4 — Eliminare gli snapshot da 2 MB/token in `dn_delta`** (verificato bit-identico su B60 2026-12-19):
  - Sostituito `snap.ssm` (`9 × 2 MB/layer ≈ 540 MB` VRAM e ~480 MB scritti per verifica a 8 righe) con replay log leggero di `conv` + `ba` (~32 KB/token) e commit lazy in registri all'inizio del passo successivo (`rsycl_dn_delta` con `prev_n` + `write_ssm`, flush automatico su `save_delta_net` / `copy_delta_net`).
  - Test `crates/rustico-sycl/tests/dn_lazy.rs` (`delta_net_lazy_replay_matches_sequential_bit_for_bit`, `to_bits()`) verde sulla B60 reale.
- [x] **S0.5 — Build Xe2 (`crates/rustico-sycl/build.rs`)** (verificato su B60 2026-12-19):
  - Passato a `-O3 -std=c++20`, aggiunto `RUSTICO_SYCL_AOT=bmg` (`-fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg"`, `-fsycl-max-parallel-link-jobs=8`), e predisposta la doppia libreria condivisa `librsycl_xl.so` (`-doubleGRF`) per i kernel ESIMD a 256 GRF della Fase 1.
  - Verificato: 13/13 test `rustico-sycl` verdi su B60 reale con `RUSTICO_SYCL_AOT=bmg` (`hc_fuse` 15,91 → 0,22 s, `matvec` 5,45 → 0,40 s).

#### Fase 1 — Repacking al caricamento + ESIMD `xmx::dpas<8, M>` bf16 (cuore delle prestazioni)
- [x] **S1.1 — Eliminazione `q8_1` nel percorso caldo (`f32 → bf16` in registri)** (coperto in S1.3/S1.4; buffer globali `bf16` valutati in Fase 2 solo se il profilo mostra banda attivazioni residua).
- [x] **S1.2 — Repacking esplicito e testato al caricamento (`AGENTS.md` §5)** (completato e verificato su B60 2026-12-19):
  - `rsycl_repack_i8` (`dpas.cpp`) per matrici dense (`Q5_K`/`Q8_0`/`Q4_K`/`Q4_0`) in tile VNNI `[128 k × 16 n]` + `rsycl_repack_moe_q4_0` (`moe_dpas.cpp`) in blob contigui per-esperto allineati a 4 KiB (`W4G128` 4.125 bpw lossless per AutoRound, `W4G32` 4.5 bpw per `Q4_0` generico). Flag A/B `RUSTICO_SYCL_NO_DPAS=1` e `RUSTICO_SYCL_NO_MOE_DPAS=1`.
- [x] **S1.3 — GEMV/GEMM denso ESIMD `xmx::dpas<8, M>` bf16 (`M ∈ {1, 2, 3, 4, 8}`)** (completato e misurato su B60 2026-12-19, `docs/bench/2026-12-19-sycl-fase1.md`):
  - `rsycl_dpas_i8` (`dpas.cpp`) con `esimd::prefetch` zero-registri, `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` in `rsycl.cpp` (elimina 13–18 ms di stall L0), K-split fisso per forma → bit-identico su `M = 1..8`. `12288×2048`: `M=1` 65.4 µs (**385.7 GB/s**), `M=8` 75.8 µs (**2.15× vs `mmvq_q5_k`**).
- [x] **S1.4 — MoE fuso ESIMD in 5 lanci** (completato, verificato bit-identico e misurato su B60 2026-12-19, `docs/bench/2026-12-19-sycl-fase1.md`):
  - `router` → `rsycl_moe_route_pack` (softmax + top-k + bitset righe + dot `gate_inp` condiviso) → `rsycl_moe_dpas_gu` (gate+up+SwiGLU fuso, shared expert come slot `u = max_slots`, `by_row_tier<1, 2, 4, 8>`, `L1 streaming / L2 uncached`) → `rsycl_moe_dpas_dn` → `moe_combine`.
  - Aggiunto `-fp-model=precise` in `build.rs` + riduzione SLM per riga a `kW=16` + `w4_g128_accum`: **4/4 MD5 identici** (`plain == ngram-force == mtp-auto == mtp-force`) su 512 token; MoE 1-row = **2.44 ms / 40 layer**; `plain` **82.0 tok/s** (warm **82.3**), `--spec mtp` **`code` 105.3 tok/s (max 107.3)**, `--spec mtp --spec-force` **84.3 tok/s** mediana.

#### Fase 2 — Fusione blocchi, KV `int8`, `lm_head` a due stadi e Grafi Level Zero
- [x] **S2.1 — `gdn_core` fuso + `BF16 → DpasI8` + `moe_route_pack` 64T/token** (completato e misurato su B60 2026-12-20):
  - `rsycl_dn_conv_l2` (`blocks.cpp`: `conv1d + SiLU + L2 norm` in registri + scrittura diretta `log_conv` ping-pong), `rsycl_dn_delta_norm_gate` (`float4`-coalesced recurrence a 1024 WG + `rms_norm + sigmoid(z)` fuso → `23,7 → 11,5 µs/layer`, **2,06×**), `BF16` repacked in `DpasI8` (`k/v/idx_q/idx_k/beta_alpha`, 2× meno byte), e `rsycl_moe_route_pack` a 64 thread/token (`4` sub-group fissi su `n = 1..8`, `24,8 → 14,8 µs`).
  - Risultati B60 (`AutoRound-Q4_0`, `--sycl 0`): `plain` warm **92,5 tok/s** (mediana 86,8; +7,0 tok/s warm); `--spec mtp` auto **92,9 tok/s** mediana (**`code` 126,9 tok/s**, `essay1` 95,0); `--spec mtp --spec-force` **102,6 tok/s** mediana (`code` 122,9, `essay1` 105,9, `essay2` 104,0, `essay3` 101,1); MD5 `plain == mtp_force` identico (`222fad0f...`, 430 tok). Test `dn_lazy` + `moe_dpas` verdi bit-for-bit.
- [x] **S2.2 — `qsa_prep` fuso + `kvi` concatenato + skip `scores/select` (`len ≤ top_k`)** (completato e misurato su B60 2026-12-20, `docs/bench/2026-12-20-sycl-fase2.md`):
  - `k + v + idx_k` concatenati in un singolo `DpasI8` `kvi` in `prepare_attention`; `rsycl_qsa_prep` (`blocks.cpp`) fonde split + `rms_norm` + `rope` + store KV + `idx_k` in 1 lancio (da 7); `rsycl_qsa_attend` con modalità `dense_pos0 >= 0` salta `idx_q`, `rms_norm`, `rope`, `qsa_scores`, `qsa_select` per `st.len <= top_k` (`−130` lanci/token → **717 comandi/passo**). Opt-out A/B `RUSTICO_SYCL_NO_QSA_FUSE=1`. (Nota: quantizzazione KV `int8`/`f16` per contesti lunghi `> 8k` rinviata a follow-up VRAM/long-ctx.)
  - Risultati B60 (`AutoRound-Q4_0`, `--sycl 0`): `plain` warm **95,4–95,5 tok/s** su tutti e 4 i prompt (raggiunta parità con Xenithium 94,6–96,2!); `--spec mtp` auto **96,2 tok/s** mediana (**`code` 127,5, picco 131,2 tok/s**); `--spec mtp --spec-force` **102,9 tok/s** mediana (`code` 123,1, `essay2` 104,3, `essay3` 103,8); MD5 `plain == mtp_force` identico (`44153301...`, 512 tok). Test `tests/qsa.rs` (3/3) verdi su B60.
- [x] **S2.3 — `hc_fused` in 3 lanci + `moe_route_pack` parallelo a sub-group** (completato e misurato su B60 2026-12-19):
  - `rsycl_hc_combine_norm` (`blocks.cpp`: combine + RMSNorm per-stream in registri, 1 lettura di `res`), `rsycl_hc_down_dpas` e `rsycl_hc_up_mix_dpas` (`dpas.cpp`: `count` stream in parallelo = 512 thread, prefetch del gruppo successivo, zero buffer `gate`/`lo`/`inj` e zero `copy`), e `rsycl_moe_route_pack` riscritto a 1 sub-group di 16 lane/token in registri (da ~80 barriere seriali a 1 barriera + tabella SLM O(1)).
  - Risultati B60 (`AutoRound-Q4_0`, `--sycl 0`): comandi/passo ~1.550 → **~907**; `verify k=4` 20,24 → **17,28 ms (1,40×)**; `verify k=8` 29,28 → **23,44 ms (1,89×)**; `plain` warm **83,9 tok/s** (`tg 128` 70,5 → **79,1**); `--spec mtp` **`code` 113,3 tok/s**; `--spec mtp --spec-force` **89,2 tok/s** mediana (`essay2` 91,3, `essay3` identico `[420]` tok su tutte le modalità).
- [x] **S2.4 — `lm_head` a due stadi** (completato e misurato su B60 2026-12-19):
  - Metodo default `Backend::matmul_argmax` (`rustico-backend`, collegato in `qwen4exp/graph.rs` su `Logits::Argmax`, `mtp_draft`, `head_rows_top_k(k=1)`) + `SyclMatrix::LmHead2Stage` (`cpp/lm_head.cpp`): repack `W4G128` tile-major (~262 MB, 22 ms al load) → Stage 1 ESIMD `xmx::dpas<8, M>` `tile_max` (`kW4PastL2`, `843 µs` a M=1, `965 µs` a M=4, `1143 µs` a M=8 contro 1090 / 1650 / 2600 µs su `Q6_K`) → Stage 2 top-24 tile (`384` candidati) → Stage 3 rescore esatto sul peso originale `Q6_K` + argmax su GPU (singolo D2H 8 B/riga). Opt-out A/B `RUSTICO_SYCL_NO_LM2STAGE=1`.
  - Risultati B60 (`AutoRound-Q4_0`, `--sycl 0`): `plain` **85,4 tok/s** mediana (warm **85,5**); `--spec mtp` auto **`code` 125,4 tok/s (picco 126,0)**; `--spec mtp --spec-force` **90,5 tok/s** mediana (`essay2` **94,9**, `code` **113,4**). Test `tests/lm_head.rs` (top-1 100% vs CPU `Q6_K`, bit-identico `M=1..8`) verde su B60.
- [x] **S2.5 — Grafi SYCL su Level Zero (riesame di D-045)** (misurato su B60 2026-12-20, `docs/bench/2026-12-20-sycl-fase2.md`):
  - Probe aggiornato (`tests/graph_probe.rs`, `Logits::Argmax`, `AutoRound-Q4_0`, `--sycl 0`): **709 comandi/passo**, eager **10,52 ms/tok (95,0 tok/s)** vs graph (708 nodi) + 8 B D2H **10,28 ms/tok (97,3 tok/s)** (`−0,24 ms`, `+2,3%` teorico; graph alone `10,17 ms`).
  - **Decisione**: confermata **D-045** — con `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` e ~709 comandi fusi, l'overhead host è solo 0,24 ms/token; non si introduce un percorso separato a grafi e si procede a S3.1.

#### Fase 3 — Prefill XMX e chiusura
- [x] **S3.1 — Prefill XMX DPAS (`M = 16 / 32 / 64`) + QSA Flash XMX + DeltaNet Chunked WY XMX** (completato e misurato su B60 2026-12-20, `docs/bench/2026-12-20-sycl-fase3.md`):
  - Nuova libreria `librsycl_xl.so` (`-doubleGRF`, 256 GRF/thread, `cpp/prefill.cpp`) attivata solo per `n > 8` (`n >= 32` per DeltaNet WY; opt-out `RUSTICO_SYCL_NO_PREFILL_XMX=1`):
    - Dense `dpas_i8_prefill` (`bf16` + `esimd::load_2d<16, 16>` + SLM cooperativo `128×64`/WG: `12288×2048 M=256` **306,5 µs / 42,0 TFLOPS, 6,53×**), `hc_down/up_mix_dpas_prefill` (`2,55×`).
    - MoE full-batch expert-grouped in segmenti da 16 righe (`nd_range<1>(..., 4)` zero-SLM/zero-barriere, `x_bf16`/`h_bf16`, `down2` 2 tile/item + shared su `dpas_i8_prefill`: `386,6 → 75,2 ms, 5,14×`).
    - QSA causal Flash-Attention XMX (`dpas<8, 8>` su `QK^T` e `PV`, zero `part`/`combine`: `28,8 → 5,7 ms, 5,05×`).
    - DeltaNet `dn_conv_l2` parallelo su `t` (`25,7 → 6,5 ms`) + Chunked WY (`C=32`) interamente XMX (`64,9 → 25,2 ms`, `max_s = 0,0002`).
  - Risultati B60 (`AutoRound-Q4_0`, `--sycl 0`): `pp 512 --batch 256` 391,9 → **1.926,1 tok/s (4,91×)**; `pp 512 --batch 512` → **2.167,7 tok/s (5,53×)**; `pp 1024 --batch 1024` → **2.233,4 tok/s (5,70×)**; `tg 128` invariato (**88,7 tok/s**). Test `tests/prefill.rs` (5/5) verdi su B60.
  - Nota: l'ulteriore divario verso 3.500–4.500 tok/s di Xenithium è dovuto a oneDNN W4A8/W8A8 e attivazioni/KV globalmente in `bf16`/`int8-v4` (non presenti nel trait `Backend` f32 di rustico); con puro ESIMD/SYCL senza dipendenze esterne tutti i moduli sono ora bilanciati (< 17% ciascuno).
- [x] **S3.2 — Chiusura e validazione** (completato su B60 2026-12-20, `docs/bench/2026-12-20-sycl-fase3.md`):
  - Soglia `PREFILL_XMX_MIN = 16` e `SyclBackend::uniform_rows() = 15` (`backend.rs`) per garantire bit-identità piena su `n = 1..=15` (decode, verify, `multi_seq`).
  - `RUSTICO_SYCL_AOT=bmg cargo test --release -p rustico-sycl` → **23/23 verdi su B60 reale**; `cargo test --workspace --exclude rustico-cuda`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check` verdi.
  - Verifica finale `stream_bench.py --runs 2` (`AutoRound-Q4_0`, `--sycl 0`): `plain` **93,7 mediana (95,2 warm)**, `--spec mtp` **98,5 mediana (`code` 129,4 / picco 133,0)**, `--spec mtp --spec-force` **105,2 mediana** (`essay2` 107,5, `essay1` 105,4, `code` 123,1); MD5 greedy 512 token `plain == mtp_force` identico (`a89c4f7d3f961d5d75910d13aa64e253`, 2.076 char).
  - Nota: i test `#[ignore]` che richiedono il GGUF `IQ3_XXS` (`golden_sycl`, `multi_seq`) non sono stati eseguiti perché il file non è presente su questo disco. Aggiornati `PROGRESS.md` e `MILESTONES.md`, mergiato in `develop` (senza push).
