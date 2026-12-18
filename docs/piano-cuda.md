# Piano: prestazioni CUDA (RTX 3060 6 GB e 12 GB), idee da Strata

Scritto il 2026-12-18 leggendo il repository di Strata (`../Strata`, motore C++/CUDA/HIP/SYCL, licenza MIT) e
confrontandolo con `rustico-cuda`. Strata usa la **stessa architettura ibrida** di rustico (esperti in RAM,
cache degli esperti in VRAM, esperti mancanti calcolati dalla CPU in parallelo) e fa girare la stessa famiglia
di modelli (Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next) anche su RTX 3060. Molte sue scelte si possono
quindi portare quasi alla lettera.

Pensato per essere eseguito da un agente, **una voce alla volta e in ordine di priorità** (AGENTS.md §2). Ogni
voce dice cosa fa Strata, cosa fa oggi rustico, come intervenire e quando è finita. **I guadagni sono stime**:
quelli citati da Strata sono misure loro, su macchine e modelli diversi dai nostri, e vanno confermati con
`rustico bench` su questa macchina prima di dichiarare qualunque speedup (AGENTS.md §2.3).

## Contesto da sapere prima di iniziare

- **Hardware**: questa macchina ha la RTX 3060 Laptop 6 GB (sm_86), ~38 GB di RAM a ~19 GB/s misurati, 16
  thread. Più avanti ci sarà una RTX 3060 **12 GB** su seldon. Le voci vanno pensate per entrambe: su 6 GB
  la cache degli esperti è piccola (~20% dei byte degli esperti con IQ3_XXS), su 12 GB circa due terzi.
- **Modello**: `~/Modelli/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`. Lo shard 2 è la
  tabella Engram/n-gram (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, link simbolico voluto).
- **GPU condivisa**: prima di lanciare qualunque cosa sulla GPU, controllare che nessun'altra sessione stia
  misurando (le misure si sporcano a vicenda).
- **Licenza**: Strata è MIT. Portare codice è consentito con commento di provenienza e voce in
  `THIRD_PARTY.md` / `THIRD_PARTY.it.md` (AGENTS.md §5). Le idee senza codice non richiedono attribuzione, ma
  citarle nel bench è buona pratica.
- **Dove guardare in Strata**: la documentazione è in `../Strata/docs/` (`DETAILS.md` §"Speed settings" e
  §"RTX 30 series", `HOW_IT_WORKS.md`, `EXPERTDEC.md`, `MMVQ_IL_TABLE.md`, `QSAROWS.md`, `QWEN36.md`); il motore
  in `../Strata/engine/src/` (`kernels/cuda/`, `q4lite/` per la geometria Qwen4, `inkling2/hybrid_doorbell.cu`,
  `q4lite/q4_dflash2_bw.*`, `q4lite/q4_moe_cpu*.cpp`).

## Stato misurato di rustico su CUDA (RTX 3060 6 GB, IQ3_XXS)

| Misura | Valore | Fonte |
|---|--:|---|
| decode @64k | 37,5–40 tok/s (1,37–1,43× llama.cpp) | PROGRESS.md, M4/M5 |
| decode a contesto corto, `serve` | 23,5–38 tok/s secondo il testo | `docs/bench/2026-12-11-speculative-ngram.md` |
| prefill pp512 @4k | 275 tok/s (376 con `--prefill-gpu-min-tokens 43`) | PROGRESS.md, 2026-12-10 |
| prefill rispetto a llama.cpp | ~3× più lento | PROGRESS.md |
| verifica di 2 / 3 / ~5 token | 48 / 115 / 149 ms contro 26 ms di un decode | `docs/bench/2026-12-11-speculative-ngram.md` |
| quota degli esperti su CPU nel decode | ~79% del tempo del token | `docs/budget-decode.md` |

Il prefill tiene la GPU occupata circa metà del tempo reale: il resto è attesa dell'host (router, esperti su
CPU, upload). Fonte: `docs/bench/2026-12-10-prefill-profile.md`.

Per confronto, Strata dichiara su una RTX 3060 12 GB in modalità ibrida (Qwen3.6-35B-A3B UD-Q4_K_XL, solo 37
esperti su 256 per layer in VRAM): decode **~60 tok/s**, pp2048 **~2.000 tok/s**, e il drafter MTP che rende
**~1,6×** su una richiesta singola (`../Strata/docs/QWEN36.md`). Su quella macchina llama.cpp fa pp2048 1.328 e
tg 48–52. È un modello diverso e quantizzato in modo diverso, ma indica dove sta il margine: **il prefill** e
**la verifica a più token**.

## Verifiche obbligatorie per ogni voce

1. `cargo test -p rustico-cuda --release` (i test `backend_ops` in debug sono molto lenti: usare `--release`).
2. Golden CUDA: `RUSTICO_MODELS=$HOME/Modelli cargo test --workspace --release --features golden -- --ignored`.
3. `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all`.
4. **Identità dello speculative** (AGENTS.md §6): `serve` senza speculazione e con `--spec ngram,mtp
   --spec-force` (e `--spec dflash2 --drafter …` dopo C6), stessi prompt greedy, testi identici
   (`scripts/spec_check.py --dump/--compare`, `scripts/dflash_check.sh`). **Con percorsi fissati e cache esperti
   spenta**: `--prefill-gpu-min-tokens 64 --no-prefill-cpu-share --cpu-threads 6 --expert-cache 0`; con la cache
   accesa il testo cambia comunque (GPU e CPU arrotondano diversamente lo stesso esperto,
   `docs/bench/2026-12-18-calibration.md`). Ogni kernel che cambia il percorso a
   un token deve cambiare allo stesso modo quello a più token, altrimenti verifica e decode arrotondano in modo
   diverso.
5. Bench `rustico bench --pp 512 --tg 128 --depth 0,4096,32768`, A/B alternati, almeno due ripetizioni,
   stato termico annotato (D-029). Il risultato va in `docs/bench/` (italiano e inglese). Negli A/B fissare i
   percorsi scelti dalla calibrazione (`--prefill-gpu-min-tokens`, `--cpu-threads`, eventualmente
   `--no-prefill-cpu-share`) e annotare la riga `calibration:` di ogni avvio: 60–90 µs per coppia = macchina scarica.

## Voci in ordine di priorità

### C0 — Misura di partenza e costo della verifica (prerequisito, nessun codice)

- **Cosa**: rifare la tabella dello stato su `develop` aggiornato. Aggiungere il costo del passo di verifica
  per k = 1…7 con `rustico bench --verify-text scripts/data/verify_text.txt` (esiste già dopo F1, va
  controllato che passi dal percorso CUDA). Il testo vero condivide molti esperti tra token vicini, quelli
  casuali quasi mai (`docs/bench/2026-12-17-f1-verify.md`).
- **Perché**: serve il numero r = (costo di una riga in più della verifica) / (costo di un decode). Decide se
  MTP e DFlash2 possono rendere (vedi C5, C6). La misura del 2026-12-11 (r ≈ 0,85) è anteriore ad alcuni
  cambi e usava bozze n-gram.
- **Facoltativo**: se è pratico, far girare Strata sulla stessa macchina come riferimento (serve la
  conversione del GGUF descritta in `../Strata/docs/QWEN4_35B.md`).
- **Finita quando**: bench salvato con decode, prefill e r per k = 1…7, su 6 GB.

### C1 — Prefill: pezzi più grandi e anello di upload dimensionato in byte

- **Strata**: legge il prompt a pezzi fino a 8.192 token (32.768 come opzione). Gli esperti del layer
  successivo viaggiano sul PCIe mentre gira l'attenzione del layer corrente, in un anello dimensionato in
  **byte** (non in numero di esperti). `--prefill auto` sceglie il pezzo più grande che tiene pieno l'anello, e
  la cache degli esperti **presta** al prompt la VRAM che può liberare.
- **rustico oggi**: pezzi da 512. Ogni pezzo carica sulla GPU tutti gli esperti usati e non in cache
  (`prefill_group` alla volta, due gruppi in volo). Il costo degli upload è quasi lo stesso per 512 token o per
  4.096, quindi con pezzi piccoli domina: con IQ3_XXS sono ~11 GB di esperti per passata completa su un PCIe
  da ~12 GB/s.
- **Come**: (a) misurare pp a 512 / 1024 / 2048 / 4096 token per pezzo con il budget di VRAM attuale;
  (b) far scegliere al planner di memoria il pezzo più grande che sta nel budget, prestando slot della cache
  esperti durante il prefill e restituendoli dopo; (c) anello di upload in byte con sovrapposizione al layer
  precedente (in parte c'è già).
- **Stima**: è la leva più grande su CUDA. Con pezzi da 2.048–4.096 il prefill potrebbe passare da ~275–376 a
  800–1.500 tok/s su 6 GB. Da misurare.
- **Finita quando**: pp a 4k e 32k misurato, golden verdi, nessun OOM al limite di `--vram-budget`.

### C2 — Prefill: quota della CPU per gli esperti con pochi token

- **Strata** (`STRATA_PREFILL_CPU_SHARE=auto`, attivo di default su CUDA): nei pezzi sotto i 3.072 token, la
  CPU calcola gli esperti a cui il pezzo manda pochi token (≤ 8) mentre la GPU lavora sugli altri. `auto`
  misura per layer i tempi dei due lati e attiva la quota solo se conviene.
- **rustico oggi**: nel prefill tutti gli esperti mancanti vengono caricati sulla GPU. Un esperto con 1–3
  token costa un upload intero per pochissimo calcolo.
- **Come**: in `crates/rustico-cuda/src/experts.rs`, nel percorso di prefill, separare gli esperti con ≤ N
  token e mandarli al pool CPU (`rustico_cpu::kernels::experts`, che già raggruppa i token per esperto) in
  parallelo agli upload. N e l'attivazione vanno scelti da una misura online, come fa `SpecCosts`.
- **Stima**: riduce i byte caricati nei pezzi piccoli; utile soprattutto finché C1 non permette pezzi grandi.
  +10–30% sul prefill corto, da misurare.
- **Attenzione**: cambia gli ultimi bit (CPU e GPU arrotondano in modo diverso). Va documentato e le golden
  devono restare nella tolleranza.

### C3 — Decode: una parte degli esperti mancanti sul PCIe invece che sulla CPU

- **Strata** ("PCIe share", attivo di default su CUDA): degli esperti mancanti nel decode, una frazione viene
  copiata sulla GPU e calcolata lì, il resto dalla CPU, in parallelo. La frazione parte da una sonda del link
  ed è raffinata nelle prime finestre con `L / (L + k·R)` (L = banda PCIe, R = byte di esperti al secondo del
  pool CPU), tenuta tra 0,10 e 0,95. Strata misura +12% con un pool forte e fino a +100% con pool deboli
  (2–4 worker).
- **rustico oggi**: i mancanti vanno sempre alla CPU. Il PCIe nel decode trasporta solo le ammissioni in
  cache (asincrone) e le uscite della CPU.
- **Come**: in `experts.rs`, decode: dopo il router, dividere i mancanti in due insiemi. Il primo va in upload
  su uno stream dedicato verso slot temporanei e passa per il matvec GPU; il secondo va al pool CPU. Somma
  finale sulla GPU come oggi. Frazione stimata online.
- **Stima**: la RAM fa ~19 GB/s e la CPU ne usa ~14,6 per gli esperti: il DMA può prendere parte del resto. Su
  questa macchina mi aspetto +5–15% di decode; da misurare. Più utile con meno thread liberi (server con altri
  carichi).
- **Attenzione**: GPU e CPU arrotondano diversamente, quindi l'output cambia negli ultimi bit secondo la
  frazione. La frazione deve essere deterministica per un dato stato (niente dipendenza dai tempi dentro una
  richiesta), oppure va documentato che il greedy può cambiare a parità quasi esatta.

### C4 — Verifica a più token economica (prerequisito di C5 e C6)

Insieme di cambi piccoli che rendono una riga in più della verifica molto meno cara di un decode.

1. **Esperti in cache raggruppati per esperto sulla GPU**: portare su CUDA quello che F1 ha fatto su SYCL
   (`MV_SORTED`: un blocco legge le righe di un esperto una volta per tutti i suoi slot, ogni tipo
   quantizzato decodifica una parte una volta per tutti i token). In Strata è `native_expert_grouped` più
   `EXPDEC` (attivazioni del gruppo in shared memory, `../Strata/docs/EXPERTDEC.md`). Stessi bit del percorso
   per slot: test bit per bit come `sorted_expert_slots_match_matvec_ids_bit_for_bit`.
2. **Matvec densi a 2–8 colonne interlacciati** (`native_mmvq_il`, `../Strata/docs/MMVQ_IL_TABLE.md`): copia
   interlacciata delle attivazioni q8_1 e tabella per architettura di quante righe prende un warp (1, 2, 4 o
   0) per tipo, numero di token e numero di righe. Strata ha una tabella sm_86 misurata su RTX 3060. Stessi bit
   del kernel semplice.
3. **Punteggi QSA con le query nei registri** per la verifica (`QSA_ROWS`, `../Strata/docs/QSAROWS.md`):
   ~20 µs in meno per riga e per chiamata a 131k su RTX 3060. Conta solo a contesto lungo.
4. **CPU**: il pool raggruppa già i token per esperto (`rustico_cpu::kernels::experts`). Controllare che nella
   verifica tutti i token di un layer arrivino in una sola chiamata, e misurare il riuso con
   `--verify-text`.
- **Finita quando**: r misurato per k = 1…7 (come in C0) e confrontato. Obiettivo indicativo: r ≤ 0,6 su
  6 GB e ≤ 0,4 su 12 GB.

### C5 — MTP su CUDA rivalutato, con soglia di confidenza

- **Strata**: MTP con profondità fino a 4 e `--spec-min-p 0.5`. Un token di bozza si aggiunge solo se il
  drafter gli dà probabilità ≥ 0,5. Su una 3060 12 GB ibrida misura ~1,6× su una richiesta singola. Le bozze
  da ricerca nel prompt si usano solo dove accettazione e costo misurati dicono che conviene.
- **rustico oggi**: MTP c'è, ma D-040 lo ha giudicato senza speedup. La catena non si ferma per confidenza.
- **Come**: dopo C4, aggiungere a `SpecConfig` una soglia di probabilità minima (per MTP e per DFlash2) che
  tronca la bozza al primo token sotto soglia. Con righe di verifica care, non pagare quelle quasi certamente
  rifiutate conta molto (posizioni tenute misurate in F2: 73/39/23/14%). Rimisurare MTP su 6 GB e poi su 12 GB.
- **Stima**: su 6 GB pareggio o poco più. Su 12 GB, se C4 porta r verso 0,4, +20–50%. Il dato di Strata
  (1,6×) dice che su una 3060 12 GB è raggiungibile.
- **Finita quando**: bench con e senza MTP su 6 GB, identità greedy verificata, decisione registrata (D-040
  aggiornata).

### C6 — DFlash2 sul dispositivo CUDA

- **Strata** (`../Strata/engine/src/q4lite/q4_dflash2_bw.{hpp,cu}`, MIT): drafter DFlash2 per Qwen4-35B-A3B
  su GPU NVIDIA da sm_75 in su:
  - pesi Q4_0/Q8_0 (~145 MiB);
  - riusa embedding e `lm_head` del target, con top-16 esatto sulle 7 posizioni in ~0,09 ms;
  - attenzione GQA bf16 e prodotti int8 su tensor core;
  - catturabile in un CUDA graph, senza sincronizzazioni con l'host;
  - albero ibrido da 16 nodi, oppure due blocchi concatenati quando il primo è molto confidente;
  - tap "block-input", lo stesso tap 1 usato in F2.

  **Nota**: Strata stesso lascia MTP come scelta automatica, perché DFlash2 "non ha ancora vinto su tutte le
  schede".
- **rustico oggi**: drafter di riferimento f32 su CPU (F2, branch `feature/f2-dflash2`, 2–4 s a passata), tap e aggancio nello scheduler
  già generici sul trait `Backend`.
- **Come**: passata del drafter su CUDA dietro `BlockDrafter`. Prima f32/f16 semplice per la correttezza (test
  contro il riferimento CPU di `rustico-cpu::reference::dflash`), poi pesi quantizzati e grafo. Il planner di
  memoria deve contare il drafter (~150–500 MiB secondo la quantizzazione) togliendolo alla cache esperti. Gli
  alberi vengono dopo la catena.
- **Dipende da**: C4 (senza verifica economica non rende). Da confrontare con C5 sulla stessa macchina.
- **Finita quando**: identità greedy, token per passo uguali al riferimento CPU sugli stessi prompt, tok/s
  misurati con e senza, scelta di default motivata.

### C7 — Cache degli esperti: profilo iniziale e scambi che non fanno aspettare

- **Strata**:
  - parte da un **profilo degli esperti**, una classifica per (layer, esperto) costruita da tracce di
    routing (`--dump-routing`, `tools/make_profile.py`), così la cache è calda dal primo token;
  - durante l'uso si adatta alla conversazione;
  - su sm_86 usa di default `ADAPT_NOWAIT` e `ADAPT_LAG=2`: una finestra non aspetta mai un upload della
    cache, e usa gli scambi solo quando hanno due finestre;
  - dimensiona la cache come budget, rileggendo la VRAM libera dopo aver scritto gli slot (sotto Windows una
    cache troppo grande non fallisce ma va in RAM di sistema e crolla la velocità).
- **rustico oggi**: LFU con decadimento, che parte vuoto. Un esperto ammesso si usa quando l'upload è finito
  (non c'è attesa, ma neanche un profilo).
- **Come**: (a) `rustico profile-experts` (o un flag di `serve`) che scrive una classifica dai conteggi di
  routing su testi tipici; (b) al caricamento, riempire gli slot secondo il profilo; (c) misurare la velocità
  delle prime 1–2 richieste e lo stato stazionario.
- **Stima**: soprattutto sulla prima richiesta dopo l'avvio (oggi la cache è fredda). In stato stazionario
  poco. Da misurare.

### C8 — CUDA graphs per il decode e per le finestre di verifica (D-035)

- **Strata**: cattura in un grafo la finestra da 1 token e quelle di verifica (una per larghezza). Nel modo
  ibrido la GPU chiama la CPU con un "doorbell": un flag in memoria pinned che l'host serve, poi scrive un flag
  su cui lo stream aspetta. Così anche il passo con esperti su CPU resta un solo grafo
  (`../Strata/engine/src/inkling2/hybrid_doorbell.cu`).
- **rustico oggi**: D-035 è ancora aperta. Su SYCL il grafo è stato misurato e non adottato (D-045), ma su
  CUDA il costo di lancio per kernel è diverso e va misurato lì.
- **Come**: prima misurare con `nsys` quanto tempo per token passa tra un kernel e l'altro e nelle 40
  sincronizzazioni per layer con la CPU. Solo se è più di ~1 ms, catturare un grafo per forma (1 token,
  k token) con attese su memoria (`cuStreamWaitValue32` / `cuStreamWriteValue32`) al posto delle sincronizzazioni
  dell'host.
- **Stima**: 0–2 ms per token (fino a ~5% del decode a 40 tok/s). Più utile dopo C4, quando la verifica ha più
  kernel piccoli.

### C9 — Piccoli interruttori per sm_86 (da provare uno alla volta)

Strata attiva per sm_86 un insieme di cambi che danno gli stessi bit e li ha tenuti solo dove togliendoli si
perdeva velocità (`../Strata/docs/DETAILS.md` §"RTX 30 series"). In tutto +10% di decode su RTX 3060 12 GB
(60,4 → 66,5 tok/s, 8 coppie su 8). Quelli che hanno un analogo in rustico:

- `SIDE_MIXER`: il lavoro del mixer che dipende solo dall'input gira su un ramo parallelo del grafo;
- `GU_SWIGLU`: gate e up fusi con SwiGLU nello stesso kernel;
- `ATTN_DAILY`: attenzione del decode per le finestre di verifica (+3,2% su 3060 dopo un prompt di 30K);
- `QSA_SPLIT_ATTN`: attenzione QSA divisa in parti (+2,8% su 3060, ma cambia leggermente i bit);
- `CPU_IQ_ALL_EXACT1`: kernel AVX2 per le righe i-quant a un token, con lo stesso ordine delle somme di ggml.

Ognuno vale 0,3–3%. Vanno provati solo dopo le voci grandi, con A/B ripetuti, e tenuti solo se il guadagno
supera il rumore.

## Cosa non portare (per ora)

- **Tabella n-gram su SSD e livello file** (`--ple-io`, letture dirette, prefetch di I/O): servono quando gli
  esperti non stanno in RAM. Qui il modello sta tutto nella cache di pagina.
- **Divisione su più GPU, `DISJOINT_EXPERT_CACHE`**: una sola scheda.
- **Kernel per sm_120 / sm_80 / Volta, FP4/FP8**: non sono il nostro hardware.
- **`ROUTE_TAIL_SKIP` e `ROUTE_PRIOR`**: cambiano il routing e quindi la qualità. Strata stesso li ha tolti dai
  default per regressioni nelle sessioni lunghe.

## Ordine consigliato e stima complessiva

1. C0, la misura.
2. C1 + C2, il prefill: il divario più grande.
3. C4, poi C5 (MTP con soglia): decide se la speculazione rende sulla 3060.
4. C3, il PCIe share.
5. C6, DFlash2 su CUDA, solo se C5 mostra che la verifica è abbastanza economica.
6. C7, C8, C9.

Ordini di grandezza attesi (stime, non misure): prefill 2–4× su 6 GB; decode +5–15% da C3 e +5% da C8/C9; con
la speculazione, su 12 GB +20–50% se C4 riesce, su 6 GB probabilmente poco.
