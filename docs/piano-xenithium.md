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

**X0** (serve la B60: la scheda è visibile come `Battlemage G21 [Arc Pro B60]`), poi **DQ-X1** (una riga in
PROGRESS.md → Decisioni) e **X1**.
