# Analisi di B-Line (Xenithium) e confronto con `rustico`

Scritto il 2026-12-17 leggendo il repository `../b-line` (VERSION 1.0.0). Il piano d'azione che ne deriva è
in [`piano-b-line.md`](piano-b-line.md). Le cifre di B-Line sono quelle pubblicate nel suo repository
(README, `docs/b70-cookbook.md`, `docs/drafting.md`): **non sono state rimisurate qui**.

## 1. Che cos'è

- **B-Line** è un fork non ufficiale di **Xenithium** (Niluthon, Apache-2.0, commit upstream `ab8e45b8`),
  fatto da nxtlvltech per **Qwen4-35B-A3B** e Qwen3.8-Flash-Next sulle **Intel Arc Pro B70/B65/B60**.
- Motore nativo **C++20 / SYCL / ESIMD** (~140k righe), server OpenAI-compatibile, web UI, installer,
  supporto 1–8 schede (tensor parallel 2/4 con trasporto peer-to-peer o via host).
- Il modello è **lo stesso di rustico** (Qwen4-35B-A3B: 30 layer Gated DeltaNet + 10 QSA, MoE 256×top-8,
  hyper-connections a 4 rami, Engram/PLE 20B, contesto 1M) e una delle schede è **la stessa (B60, 24 GB)**:
  il confronto è diretto.
- Licenza Apache-2.0 (come rustico): il porting di codice è consentito mantenendo provenienza, NOTICE e
  `THIRD_PARTY.md` (AGENTS.md §5).

Organizzazione del codice (`src/`):

| cartella | contenuto |
|---|---|
| `arch/qwen38/` | il modello Qwen3.8/Qwen4 (`model.cpp` 3.7k righe: passo di decode, grafi; `prefill.cpp`; `moe.cpp`, `gdn.cpp`, `qsa.cpp`, `hc.cpp`, `head.cpp`, `ple*.cpp`, `drafter.cpp`, `mtp.cpp`) |
| `kernels/` | kernel ESIMD/SYCL per famiglia: `gemm/` (W4A16, W4A8, int8, oneDNN), `moe/`, `linear_attention/` (GDN), `attention/` (QSA, GQA, flash attention), `residual/` (HC fusi), `head/`, `embed/` (PLE), `drafter/` (DFlash, DSpine, MTP), `comm/` (mailbox multi-scheda) |
| `core/batch_engine.cpp` | scheduler a slot (continuous batching), passi multi-riga |
| `model/kv_spill.cpp` | spill del KV su RAM/NVMe (Tier-2) |
| `load/`, `quant/`, `tools/` | caricamento, bake dei pesi (`xenithium-bake`), probe, bench |
| `server/`, `text/` | HTTP, tokenizer, Jinja, JSON vincolato |

## 2. Numeri pubblicati sulla B60 (1 scheda) e confronto

| | B-Line, 1× B60 | rustico, 1× B60 (TB3) |
|---|--:|--:|
| Formato esperti | int4 simmetrico g128 RTN (~4,1 bpw) | GGUF GSQ-RCO-IQ3_XXS (~3 bpw, misto IQ/K-quant) |
| Decode 1 utente, **drafter spento** | **97,4 tok/s** (rc4, issue #6) | **66,8** (0) / 63,9 (4k) / 61,6 (16k) |
| Decode 1 utente, drafter DFlash2 acceso | 175–260 tok/s secondo il testo (codice 238–248, prosa 133–209; bench mix 250–260) | — (n-gram/MTP: nessuno speedup, D-040) |
| 4 utenti insieme, totale | 297–343 tok/s | non misurato su B60 |
| Prefill | **~3.670 tok/s a 32K** (1 scheda); 6.350 su 2 B60 | 507 (pp512) / 447 (4k) / 429 (16k) |
| Decode a 32K di profondità | 221–246 (2 schede, drafter acceso) | ~61 (16k) |

Note sul confronto:
- Su B70 (608 GB/s contro 456 della B60) B-Line fa 141–144 tok/s col drafter spento e 322–334 acceso.
- Nella config 24 GB di B-Line su una sola B60 ~9.050 esperti su 10.240 stanno in VRAM; gli altri girano
  sulla CPU. Nonostante questo e nonostante pesi **più pesanti** (int4 g128 contro ~3 bpw), B-Line fa
  1,45× rustico senza drafter: la differenza è nell'efficienza dei kernel, non nei byte.
- Metodo diverso: B-Line misura tok/s dal client in streaming su risposte di 512 token; rustico usa
  `rustico bench --tg 128`. Da allineare prima di confrontare al 5% (piano, F0).

**Distanze da colmare:** decode senza drafter ~1,45×, decode con drafter ~2,6–3,9×, prefill ~7–8×.

## 3. Da dove viene la velocità di B-Line

### 3.1 Speculative decoding con drafter a blocchi (la leva più grande: ×1,8–2,6)

- **DFlash 2** (RadixArk, `Qwen4-35B-A3B-Dflash2`, Apache-2.0, 5 layer, ~395M parametri, BF16,
  safetensors 790 MB). Non è autoregressivo: **una passata propone un blocco di 8 token** (16 con DSpine),
  condizionato su feature lette da 5 layer del modello grande (19, 23, 27, 31, 35).
- **Feature tap** (`--drafter-feat-tap 1`): con le hyper-connections ogni layer ha 4 flussi; B-Line legge
  l'input che l'attenzione del layer successivo vede (il mix appreso dei 4 flussi), non la media.
- **Alberi**: fino a 7 nodi per blocchi da 8 righe, 15 per 16; catene oltre 4 flussi o oltre 64K.
- **Verifica**: un passo del modello grande su 8–16 righe; il costo è vicino a quello di una riga perché
  i kernel leggono i pesi **una volta** per tutte le righe (§3.2). Token accettati per passo: 2,6–5,4.
- `XEN_DRAFTER_CUT=0`: verifica sempre tutti i token proposti (più veloce che tagliare quelli incerti).
- Ogni passata del drafter è registrata come **grafo SYCL** e rieseguita.
- In greedy l'uscita è identica col drafter acceso e spento (verificato byte per byte).

Questo ribalta D-040 di rustico: là la verifica di k token costava k decode perché gli esperti stavano in
parte sulla CPU e ogni token sceglie esperti diversi. Sulla B60 tutto il modello sta in VRAM, e con kernel
multi-riga la verifica di 8 token costa poco più di un decode.

### 3.2 Kernel di decode scritti per Xe2: ESIMD + DPAS (XMX) anche a poche righe

- Tutti i GEMM caldi sono **ESIMD** con **`xmx::dpas<8,8>` bf16** (systolic XMX), anche nel decode a 1–2
  righe (`gemm_m<1>`, `gemm_m<2>`, `w4a16_gemm_m4`, `gemm16`, `gemm32`: forma scelta per numero di righe).
  I codici int4 vengono allargati a bf16 in registro e il fattore di scala si applica per gruppo di 128.
- **Due librerie di kernel**: 128 GRF di default, **256 GRF (`-doubleGRF`)** solo per quelli che a 128
  fanno spill (`libxenithium_kernels_xl.so`).
- **Split-K** e forme "packed" che fanno stare un lancio in una sola onda di thread della scheda.
- **Epiloghi fusi**: gate|up con SwiGLU nell'epilogo (`*_swiglu`), tabella SiLU da 65.536 valori indicizzata
  dai bit bf16 (risultato bit per bit uguale al kernel non fuso).
- **Bit indipendenti dalle altre righe**: ogni riga di un passo multi-riga ha gli stessi bit che avrebbe da
  sola (catena DPAS per riga, somme in ordine fisso). È quello che garantisce l'identità dello speculative.

### 3.3 Blocco MoE in 4 lanci, righe impacchettate per esperto

`kernels/moe/moe.cpp`, `moe_rows*.cpp`:
1. **route**: router + top-k con chiavi a 32 bit (bf16 ordinabile << 16 | id esperto), massimo ad albero;
2. **gate_up**: un item calcola gate e up dello stesso tile (x caricato una volta), SwiGLU dentro;
3. **down**: due tile adiacenti per item, h in SLM;
4. **combine**: somma pesata (e scambio fra schede).

L'esperto condiviso è **uno slot in più** negli stessi lanci. Con 16–32 righe ogni esperto instradato ha in
media 1,5–2 righe: le righe vengono **impacchettate per esperto** in blocchi densi da 8 (bitmap → pack), così
ogni esperto legge i suoi pesi una volta per tutte le sue righe. rustico invece fa router, route, gate, up,
swiglu, down, combine e tre matvec dell'esperto condiviso come comandi separati (~1.858 comandi per token).

### 3.4 Hyper-connections fuse

`kernels/residual/hc_fused.cpp`: **combine + RMSNorm in un lancio** (valori tenuti in registro fra le due
passate, norma in SLM in ordine fisso) e **SiLU + up GEMM + gate mix in un altro**. Nel profilo di rustico le
matvec HC (`down_inject` Q8_0 260×8192, `hc up` 8192×256) erano fra i kernel più costosi.

### 3.5 lm_head a due stadi e scelta sul dispositivo

`kernels/head/head.cpp`: logit int4 → per ogni scheda i migliori `--lm-head-tiles` tile da 16 colonne →
ricalcolo int8 solo su quei tile → `greedy_pick` sul dispositivo. Torna all'host l'id del token, non 248.320
logit (rustico scarica 1 MB di logit per token). lm_head int8 a ~92% della banda.

### 3.6 Grafi del passo (Level Zero)

`Model::record_step_graph` / `run_graph` (`arch/qwen38/model.cpp:2661`): ogni passo di decode è un grafo
SYCL registrato una volta per chiave **(righe, righe per segmento, tre parità dei buffer ping-pong,
`bound` del contesto arrotondato a bucket)** e rieseguito. Le informazioni che cambiano a ogni token
(posizioni, lunghezze) stanno in memoria del dispositivo; i buffer sono fissi; LRU sui grafi; se la
registrazione fallisce il passo gira senza grafo. È la risposta concreta alle obiezioni di D-045.

### 3.7 Attenzione, KV e DeltaNet

- **KV `int8-v4`**: K int8, V int4 (404 B per head-token), scritto dal kernel `prep` insieme a RoPE e
  compressione dei blocchi per l'indexer.
- **QSA**: punteggio dell'indexer su **DPAS** (8 chiavi compresse × 16 colonne di query), selezione top-512
  blocchi con istogrammi in SLM, attenzione sui blocchi scelti; istanza `G = 8` per Qwen4 (8 query head per
  kv head: una chiamata DPAS piena, nessuna riga di riempimento).
- **GDN decode** con log di replay per 4/8/16 righe (rollback dei draft senza rieseguire); **GDN prefill**
  con `gdn_scan` a chunk di 64 righe.

### 3.8 Prefill

- GEMM multi-riga: ≤ 32 righe → kernel di decode; 33–511 → **ESIMD W4A8** (attivazioni int8, DPAS int8);
  ≥ 512 → **oneDNN** W4A8.
- Attenzione: **flash attention ESIMD** a gruppi di 40 righe (`attn_fa`, XL), variante sparsa oltre 16K.
- Chunk di prompt da **4.096 righe** (8.192 provati), routing degli esperti per chunk, passata di contesto
  del drafter dopo il primo token.

### 3.9 Formato dei pesi pensato per i kernel (bake)

| parte | formato |
|---|---|
| esperti instradati | int4 **simmetrico g128 RTN**, scala fp16, codici riordinati per DPAS ("s4 order", VNNI) |
| tronco denso (attenzione, GDN, esperto condiviso, mixer HC) | BF16 su disco → **int8 per riga** al caricamento |
| Engram/PLE (20,5B) | int8 per riga + scala fp32, **residente in RAM host** (16 righe lette per token) |
| lm_head | int8 per riga (+ int4 per il primo stadio) |
| router, norme, conv, indexer | BF16 |

Misure loro di qualità: KL 0,061 / top-1 91,6% rispetto a BF16. Gruppi da 16 o rotazioni Hadamard danno KL
più basso ma rallentano del 14% (più byte di scale) senza risposte migliori. Opzione int8 per gli esperti:
KL 0,027, 364 contro 424 tok/s.

### 3.10 Serving

16 slot (fino a 32), passi da 32 righe (più draft verificati per utente con 8–16 utenti), prefix cache,
spill del KV su RAM/NVMe, preset "fast" (budget di thinking dimezzato). Top-k MoE ridotto opzionale.

## 4. Cosa ha già rustico e cosa manca

| tecnica | B-Line | rustico oggi |
|---|---|---|
| Modello intero in VRAM sulla B60 | sì (24 GB: ~88% esperti) | sì (IQ3_XXS, Engram in host) |
| Matvec a prodotti interi | DPAS bf16 su int4 | dp4a su q8_1 (porting mmvq di ggml) |
| Matvec multi-token che legge i pesi una volta | sì, fino a 32 righe | sì per il denso (`NT`), non per gli esperti (slot per slot) |
| MoE fuso / righe per esperto | 4 lanci, pack per esperto | ~10 comandi per layer, ordinamento solo da 16 token (GEMM) |
| HC fuse | sì | no (matvec Q8_0 separate) |
| Comandi per token | pochi per layer, grafo | ~1.858, niente grafo (D-045) |
| Campionamento sul dispositivo | greedy + shortlist di tile | logit scaricati (1 MB/token) |
| Speculative | DFlash2 a blocchi + alberi, ×1,8–2,6 | n-gram e MTP implementati, nessuno speedup (D-040, misurato su CUDA) |
| Prefill XMX | W4A8 DPAS + oneDNN, flash attention DPAS | GEMM f32 a tile; `joint_matrix` provato e scartato (D-043) |
| QSA sparsa | DPAS + top-512 | sì (P1: 72 µs select, 97 µs attend per layer) |
| KV quantizzato | int8 K / int4 V | q8_0, q4_0, paginata |
| Engram in RAM host | sì | sì |
| Prefix cache / spill KV | sì | sì (M6) |
| Continuous batching | 16–32 slot | scheduler multi-seq (M5), non misurato sulla B60 |

## 5. Lezioni principali

1. **La leva n. 1 è lo speculative a blocchi**, e sulla B60 è finalmente economica: il motivo per cui D-040
   l'ha chiusa (esperti sulla CPU) non vale con il modello tutto in VRAM, a patto che la verifica multi-riga
   legga ogni peso una volta.
2. **I kernel di decode vanno scritti per Xe2** (ESIMD, DPAS, doppio GRF, fusioni), non portati dal CUDA:
   rustico è a 40–190 GB/s per kernel su 456, B-Line ad almeno ~92% sull'lm_head.
3. **Il formato dei pesi segue il kernel**: int4 simmetrico a gruppi e int8 per riga si allargano a bf16 in
   registro e vanno dritti nei DPAS; i codebook IQ no (D-043). Un riordino al caricamento (AGENTS.md §5) o
   formati GGUF semplici (Q4_0, Q8_0) aprono la strada.
4. **Meno lanci e grafo** arrivano dopo le fusioni: un grafo con 1.858 nodi guadagna poco (D-045), uno con
   poche centinaia e con l'id del token come unica uscita sì.
5. **Identità bit per bit delle righe** come regola di progetto di ogni kernel multi-riga: è ciò che rende
   lo speculative verificabile (AGENTS.md §6).
