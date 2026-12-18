# Piano: prestazioni del decode SYCL sulla Intel Arc Pro B60

Scritto il 2026-12-17 dopo le sessioni di profilo e split-K (`docs/bench/2026-12-17-sycl-decode-profile.md`,
`docs/bench/2026-12-17-sycl-splitk.md`). Pensato per essere eseguito da un agente, **una voce alla volta e
in ordine di priorità** (AGENTS.md §2). Ogni voce dice cosa è stato misurato, dove intervenire, come, e
quando è finita. Le stime di guadagno sono **stime**, da confermare con la misura.

## Contesto da sapere prima di iniziare

- **Branch**: `feature/sycl-decode-latency` (staccato da `develop`, non ancora mergiato). Continuare lì, o
  staccarne uno nuovo da quello; mergiare in `develop` a serie chiusa (AGENTS.md §9).
- **Hardware**: la B60 è in un box **Thunderbolt 3** (PCIe 3.0 x4 tunnelato). Il link conta solo per le
  sincronizzazioni (15–25 µs ciascuna) e per il caricamento; nel decode tutto il modello sta in VRAM.
- **Dispositivi**: `--sycl 0` è la B60 **via OpenCL**, `--sycl 2` la stessa scheda **via Level Zero**
  (`rustico hw`). Misurare su entrambi; OpenCL è oggi leggermente più veloce in decode.
- **Ambiente**: `source /opt/intel/oneapi/setvars.sh` prima di build e run; build con
  `cargo build --release --features sycl -p rustico-cli`; modello in
  `~/Modelli/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`; i golden vogliono
  `RUSTICO_MODELS=$HOME/Modelli`.
- **Profilo**: `RUSTICO_SYCL_PROFILE=1 RUSTICO_PROFILE_TG=1 rustico bench --sycl 0 --pp 0 --tg 128 [--depth N --ctx M]`
  stampa il tempo di dispositivo per chiamata e per forma della matrice, misurato con i timestamp del
  dispositivo. I tempi dei kernel sono attendibili; le pause dello stesso run no (con `enable_profiling`
  il run rallenta). Il rapporto fra tempo occupato e tempo reale si ricava confrontando con un run senza
  profilo. `RUSTICO_SYCL_PROFILE=drain` è il vecchio profilo serializzato.
- **Split-K**: `RUSTICO_SYCL_SPLITK=<n>` cambia la soglia (default 1024, 0 = spento), utile per gli A/B.
- **Rumore**: le misure variano di ~1–2%; il primo run Level Zero dopo ogni ricompilazione è lento
  (JIT, non verificato): scartarlo. Alternare A e B e ripetere almeno due volte.

## Stato misurato (commit `1bf5107`, OpenCL `--sycl 0`)

| profondità | pp512 tok/s | tg tok/s | tempo reale per token | GPU occupata per token |
|--:|--:|--:|--:|--:|
| 0 | 475 | 47.8 | 21.2 ms | 20.2 ms |
| 4096 | 182 | 25.5 | 39 ms | – |
| 16384 | 168 | 19.0 | 52.5 ms | 41.7 ms |

A profondità 0 la GPU è occupata ~95% del tempo: il limite sono i kernel. A 16k due kernel di attenzione
prendono metà del tempo e compare una pausa di ~11 ms per token non spiegata.

Profilo a profondità 0 (ms di dispositivo per token): `output` Q6_K 2.4 · Q8_0 8192×256 1.6 · Q8_0
260×8192 1.3 · Q5_K 12288×2048 1.2 · IQ4_XS 12288×2048 1.1 · esperti IQ3_S 2.0 · esperti IQ2_XXS 0.7 ·
Q8_0 512×2048 0.7 · Q5_K 2048×4096 0.7.

Profilo a 16k: `qsa_select` 1.10 ms per layer (11.0 ms per token), `qsa_attend` 1.09 ms per layer
(10.9 ms per token), il resto come a profondità 0.

## Verifiche obbligatorie per ogni voce

1. `cargo test -p rustico-sycl --release` (tre test di matvec, compreso
   `split_k_several_tokens_match_one_token_bit_for_bit`).
2. Golden SYCL: `RUSTICO_MODELS=$HOME/Modelli cargo test -p rustico-sycl --release --features golden -- --ignored` (4 test).
3. `cargo clippy -p rustico-sycl -p rustico-cli --release --features rustico-cli/sycl --all-targets -- -D warnings`, `cargo fmt --all`.
4. **Identità dello speculative** (AGENTS.md §6). Avviare `rustico serve --sycl 0 --ctx 4096` senza
   speculazione, poi con `--spec ngram --spec-force` e con `--spec ngram,mtp --spec-force`. Inviare gli
   stessi prompt greedy (`scripts/spec_check.py --dump`, oppure `/v1/completions` con temperatura 0 e
   160 token, ogni prompt due volte per passare anche dalla cache prefisso) e confrontare i testi
   (`scripts/spec_check.py --compare`). Devono essere identici. Ogni kernel che cambia il percorso a un
   token deve cambiare allo stesso modo quello multi-token (2–15 token), altrimenti la verifica e il decode
   arrotondano in modo diverso.
5. Bench `rustico bench --sycl 0` e `--sycl 2` con `--pp 512 --tg 128`, e per le voci di attenzione anche
   `--depth 0,4096,16384 --ctx 20000`; documento in `docs/bench/AAAA-MM-GG-*.md` (+ `.it.md`), voce in
   PROGRESS.md, spunta in MILESTONES.md (M13, "Prestazioni del decode sulla B60").

---

## P1 — Attenzione sparsa a contesto lungo (la voce più importante) — fatto 2026-12-17

**Esito** (`docs/bench/2026-12-17-sycl-qsa.md`): tg a 16k 22,9 → 44,9 tok/s, a 4k 25,9 → 46,1, a 46k 41,1;
pp a 4k 182 → 447; `qsa_select` 1104 → 72 µs, `qsa_attend` 1083 → 97 µs per layer. Golden e identità dello
speculative ok. Accettazione raggiunta.

**Misura**: a 16k `qsa_select` + `qsa_attend` valgono ~22 ms per token su 41.7 di GPU; il decode scende da
47.8 (profondità 0) a 19.0 tok/s, anche se con l'attenzione sparsa dovrebbe restare quasi costante (APP.md
§3.2). Anche il prefill a profondità crolla (475 → 168).

**Dove**: `crates/rustico-sycl/cpp/blocks.cpp`: `rsycl_qsa_select` (riga ~362) e `rsycl_qsa_attend`
(riga ~405); chiamati da `sparse_attention` in `crates/rustico-sycl/src/backend.rs`.

**Perché è lento**:
- `qsa_select`: un work-group da 256 per token ripete **512 volte** (budget 2048 token / 4) un massimo su
  tutti i blocchi visibili, con 9 barriere a ogni giro: costo ~O(512 × contesto).
- `qsa_attend`: un work-group per (testa, token), cioè **16 work-group in decode** su tutta la GPU. Ogni
  lane calcola da sola prodotti scalari da 256 dimensioni con letture non contigue, e la somma su V è un
  ciclo seriale sulle 2048 celle.

**Come**: portare l'implementazione CUDA, che risolve già entrambi i problemi:
- selezione: `qsa_select` in `crates/rustico-cuda/kernels/blocks.cu` (riga ~488). È una radix-select a
  istogramma sui bit dei float (soglia, conteggio dei pari merito, compattazione con prefix-scan), con il
  caso rapido «tutti i blocchi visibili» quando `visible <= n_top`;
- attenzione: `qsa_attend_part_*` + `qsa_attend_combine` (righe ~684–890): le celle sono divise in parti
  su più work-group, ogni parte produce (m, s, acc) e la combinazione fa il merge log-sum-exp. Leggere K/V
  una volta per testa KV (16 teste Q su 2 teste KV: GQA 8:1) e usare sub-group per cella con letture
  contigue.

**Vincoli**: l'ordine delle celle selezionate cambia la somma. Il riferimento host
(`select_positions` in `crates/rustico-backend/src/host.rs`) ordina per punteggio decrescente, a parità
l'indice minore; il golden confronta con tolleranza, quindi l'ordine può cambiare ma va scelto
**deterministico**, e decode e verifica (n token) devono dare gli stessi bit per lo stesso token.
Aggiungere un test kernel contro `select_positions` e l'attenzione di riferimento, con contesti sotto e
sopra il budget e con pari merito nei punteggi.

**Accettazione**: tg a 16k ≥ 35 tok/s (stima: ~22 ms di attenzione → ~1–2 ms); tg a 4k e 16k entro ~10%
di quello a profondità 0 al netto della voce P2; pp a 4k ≥ 300; golden e identità dello speculative ok.

## P2 — Pausa dell'host a contesto lungo (~11 ms per token a 16k) — chiusa 2026-12-17

**Esito (2026-12-17, chiusa per l'accettazione)**: dopo P1 lo scarto a 16k è ~1 ms per token (22,3 ms reali
contro 21,5 occupati nel run profilato): la pausa spariva con i kernel lunghi. Non fatto il `perf`. Il profilo
conta ora le `free` (`… N frees (each waits)`): in decode non ce ne sono a ogni token nel bench; con un prompt
corto e una generazione lunga lo slot dei punteggi cresceva ogni 4 token. Ora gli slot di scratch che crescono
raddoppiano: `run -n 1500` 546 → 269 `free`, velocità invariata (45,1/46,1 contro 45,4/46,2 tok/s).

**Misura**: a 16k il tempo reale per token (52.5 ms) supera il tempo occupato della GPU (41.7 ms) di
~11 ms; a profondità 0 lo scarto è ~1 ms. Qualcosa sull'host cresce col contesto o blocca la coda.

**Come indagare** (prima di cambiare codice):
- `perf record -g` sul processo durante `rustico bench --sycl 0 --pp 0 --tg 64 --depth 16384 --ctx 17000`,
  e `perf report` sul thread principale;
- contare le sincronizzazioni implicite: `rsycl_free` fa `q.wait()`, quindi ogni `DeviceBuf` liberato nel
  decode svuota la coda (controllare `scratch()` e `grow()` in `backend.rs` e gli snapshot dello
  speculative). Il profilo conta già `wait` e upload: aggiungere un contatore delle `free`;
- ipotesi da verificare: righe Engram lette dal mmap con page fault (il bench usa token casuali, la
  tabella da 20 GiB non sta tutta in page cache); allocazioni sull'host proporzionali al contesto.

**Accettazione**: causa trovata e documentata; se è correggibile, scarto fra tempo reale e GPU occupata
≤ 2 ms per token a 16k.

## P3 — `output` (lm_head) Q6_K: 2.4 ms per token a 175 GB/s

**Dove**: matvec generico Q6_K, `crates/rustico-sycl/cpp/rsycl.cpp` (`rsycl_matvec`) e `lane_sum_n` in
`cpp/dequant.h` (ramo K-quant). La matrice è 248320 × 2048 (417 MB), letta una volta per token.

**Come**: più righe per sub-group (2–4) per ammortizzare la lettura di x e i calcoli di indirizzo; letture
dei pesi a 32/64 bit invece che a byte; decodifica delle scale una volta per blocco. Riferimenti:
`mmvq` di ggml (porting ammesso, AGENTS.md §5, con attribuzione in THIRD_PARTY.md) e la variante CUDA del
progetto. Per gli esperimenti di matvec già tentati e scartati vedi `docs/bench/2026-12-16-sycl-vulkan-opt.md`
(«Tried and dropped»).

**Vincoli**: stesso cambiamento nel percorso multi-token (test bit per bit).

**Accettazione**: ≥ 350 GB/s (≤ 1.2 ms per token); stima −1.2 ms → ~+6% di decode.

**Fatto (2026-12-17)**: 2402 → 1135 µs, **367 GB/s**. Le letture larghe e più righe per work-group con la
decodifica float danno al massimo 193 GB/s; serve il prodotto intero di `mmvq` (attivazioni q8_1, `dp4a`
con il builtin IGC `__builtin_IB_dp4a_ss`: `dot_acc` non diventa l'istruzione), con due righe per sub-group.
Decode +7–10% (OpenCL 48,2 tok/s a 16k, Level Zero 46,8). Il percorso float resta con
`RUSTICO_SYCL_NO_MMVQ=1`. Dettagli: `docs/bench/2026-12-17-sycl-q6k.md`. Per P6 la stessa strada (prodotti
interi) è più promettente delle letture larghe.

## P4 — Righe corte: Q8_0 8192×256 (hc up), 1.6 ms per token

**Misura**: 80 chiamate per token da 19.8 µs (2.2 MB → 112 GB/s). Ogni riga ha solo 8 blocchi Q8_0:
un sub-group per riga lavora pochissimo e paga l'avvio e la riduzione.

**Come**: più righe per sub-group (es. 4 righe × 8 lane, o 8 righe × 4 lane) quando `nb` è piccolo, scelta
automatica come per lo split-K (`splitk_ways` in `rsycl.cpp`). Con lo split-K e il decodificatore
condiviso questa forma è peggiorata da 16.4 a 19.8 µs: tenerne conto.

**Vincoli**: test bit per bit fra un token e più token, da estendere alle forme a righe corte.

**Accettazione**: ≤ 8 µs per chiamata; stima −0.9 ms per token.

**Fatto (2026-12-17)**: 19,8 → 12,2 µs (obiettivo ≤ 8 non raggiunto), ma con la stessa strada di P3
per tutti i Q8_0: 260×8192 16,4 → 11,9, 512×2048 9,2 → 7,6, 2048×512 11,1 → 7,0; Q8_0 per token −1,26 ms,
decode OpenCL 51,7 → 55,1 tok/s. Template `mmvq<T, lpr, nw>` con lane e sub-group per riga dalla forma
(anche Q6_K `output` 1073 → 1010 µs). Precisione: nuovo test wikitext a batch di 8 token, perplexity −0,26%.
Resto: la quantizzazione q8_1 è un comando a parte (~1,2 µs per chiamata); fonderla o condividerla fra le
matrici che leggono lo stesso input. Dettagli: `docs/bench/2026-12-17-sycl-q8-rows.md`.

## P5 — Matvec degli esperti IQ: tabelle in memoria locale

**Misura** (ms per token, GB/s): IQ3_S 512×2048 1.0 (127) e 2048×512 1.0 (106), IQ2_XXS 0.7 (**31**),
IQ3_XXS 0.4 + 0.27 (46), IQ2_S 0.6. Le tabelle grid e dei segni (`T_IQ2XXS`, `ksigns`, … in
`cpp/dequant.h`, righe ~14–45) vengono lette dalla memoria globale per ogni valore.

**Dove**: `rsycl_matvec_ids` in `cpp/blocks.cpp` (e `lane_sum_*` in `dequant.h`).

**Come**: copiare in memoria locale le tabelle che servono a quel tipo all'inizio del work-group (IQ2_XXS:
256 voci u64 + ksigns 128 byte), oppure metterle in memoria costante; decodificare 8 valori per lettura
di griglia invece di uno (il GEMM lo fa già con `val8`, vedi D-043 e
`docs/bench/2026-12-16-sycl-vulkan-opt.md`; nel matvec lo stesso tentativo era peggiorato: misurare).

**Accettazione**: IQ2_XXS e IQ3_XXS ≥ 150 GB/s, IQ3_S ≥ 200; stima −1.5 ms per token.

**Fatto (2026-12-17), soglie di banda non raggiunte**: prodotti interi (`vec_dot_iq*_q8_1` dal CUDA) nella
forma `IDS` del template `mmvq`; IQ2_XXS 68 → 20 µs, IQ3_XXS 67 → 24, IQ3_S 29 → 24 (gate/up) e 34 → 27
(down), 102–149 GB/s. Su 64 token 277 → 178 ms: −1,5 ms per token come stimato; decode OpenCL 55,1 → 59,4
tok/s. Le griglie in memoria locale (l'idea qui sopra) non danno niente (181 ms contro 178). Perplexity
invariata. Dettagli: `docs/bench/2026-12-17-sycl-iq-experts.md`.

## P6 — Matvec medi K-quant e IQ4_XS (12288×2048, 2048×4096)

**Misura**: Q5_K 12288×2048 87 µs (198 GB/s), IQ4_XS 12288×2048 112 µs (120 GB/s), Q4_K 12288×2048
80 µs (177 GB/s), Q5_K 2048×4096 33 µs (175 GB/s). In tutto ~3.5 ms per token.

**Come**: dopo P3, applicare le stesse tecniche (più righe per sub-group, letture larghe); IQ4_XS è il più
lontano dalla banda.

**Accettazione**: ≥ 300 GB/s per forma; stima −1.2 ms per token.

**Fatto (2026-12-17), soglia raggiunta solo in parte**: prodotti interi (`vec_dot_q4_K/q5_K/iq4_xs_q8_1`) nel
template `mmvq`, minimo di lane per riga secondo il tipo (32 per IQ4_XS e Q4_K). Q4_K 250–303 GB/s, Q5_K
262–297, IQ4_XS 132–169. Su 64 token 291 → 198 ms (−1,46 ms per token); decode OpenCL 59,4 → 65,3 tok/s.
Corretta anche la quantizzazione q8_1 (divisione non arrotondata correttamente sul dispositivo). Dettagli:
`docs/bench/2026-12-17-sycl-kquants.md`.

## P7 — Usabilità e avvio (piccole, indipendenti)

- `rustico hw` e i messaggi di `--sycl` mostrano il backend del dispositivo (OpenCL / Level Zero); oggi
  la B60 appare due volte con lo stesso nome. Valutare `--sycl` senza indice = la B60 Level Zero, o
  documentare la scelta in `docs/sycl-setup.md`.
- Compilazione AOT dei kernel per la B60 (`-fsycl-targets=spir64_gen` con il device `bmg`) per eliminare
  la JIT al primo uso: avvio più rapido e niente primo run lento. Va tenuto il fallback SPIR-V per altri
  dispositivi Intel.

**Fatto in parte (2026-12-17)**:
- `rustico hw` elenca backend e memoria di ogni dispositivo SYCL; il nome del motore diventa
  `sycl:… (OpenCL)`. Nessuna scelta automatica: OpenCL è +5% in decode, Level Zero +2% nel prefill e
  riporta la memoria libera. Documentato in `docs/sycl-setup.md` §5.
- JIT: il driver Intel tiene già i binari compilati in `~/.cache/neo_compiler_cache`. Con la cache
  `run -n 1` impiega 6,4 s, senza (`NEO_CACHE_PERSISTENT=0`) 17,6 s: il costo della JIT (~11 s) c'è solo
  al primo run dopo una build o un aggiornamento del driver. La cache del runtime SYCL non aggiunge niente.
- AOT: `RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21,spir64` (SPIR-V tenuto per gli altri dispositivi), con
  `intel-ocloc`. Primo avvio senza cache del driver 16–18 → 6,6 s; velocità e output invariati; build della
  libreria +28 s; ripiego SPIR-V provato sulla UHD (golden). Resta opzionale: con la cache del driver il
  guadagno c'è solo al primo avvio dopo una build. `docs/bench/2026-12-17-sycl-aot.md`.

## P8 — Confronto con llama.cpp sulla stessa scheda — fatto 2026-12-17

`../llama.cpp/build-vulkan` è configurato ma la build si ferma: manca `SPIRV-Headers`
(`sudo apt install spirv-headers`, da fare a cura dell'utente). La build SYCL richiede oneMKL. Quando
sono disponibili: `llama-bench` con lo stesso GGUF a profondità 0/4096/16384, risultati in `docs/bench/`
(chiude la voce aperta di M13).

**Fatto (2026-12-17)**, `docs/bench/2026-12-17-llamacpp-b60.md`: decode rustico SYCL (OpenCL) 66,8 / 63,9 /
61,6 tok/s contro llama.cpp Vulkan 43,3 / 35,9 / 36,4 e llama.cpp SYCL 9,0 / 12,1 / 12,0 (senza oneDNN);
prefill llama.cpp Vulkan 957 / 790 / 541 contro rustico 507 / 447 / 429. Il prefill (XMX) è il prossimo
obiettivo.

## P9 — Leggere la memoria del dispositivo su SYCL e Vulkan (piccola, serve a `--hardware auto`) — fatto 2026-12-17, SYCL non verificato (Resizable BAR spento)

Oggi `serve --hardware auto` legge la VRAM solo con CUDA (`device_summary`); su `--sycl`/`--vulkan` la
VRAM risulta ignota e la fascia ricade su `desktop` (`crates/rustico-cli/src/serve.rs`, `device_vram`).
Una B60 da 24 GB dovrebbe risultare `workstation`.

- **Vulkan**: `DeviceInfo::vram_bytes` esiste già (heap device-local più grande). Basta esporre una
  funzione che dato l'indice restituisca quel valore senza creare il backend completo.
- **SYCL**: `rustico-sycl` espone solo `devices()` (nomi). Aggiungere in `cpp/rsycl.cpp` una
  `rsycl_device_mem(i, &total, &free)` con `info::device::global_mem_size` e, dove il driver la offre,
  l'estensione Intel per la memoria libera (`ext_intel_free_memory`); la versione stub restituisce 0.
  **Da verificare sulla scheda**: se OpenCL e Level Zero riportano la stessa cifra e se la memoria
  libera è disponibile su entrambi (la B60 compare due volte, vedi P7). Se manca, ripiego: totale da
  sysfs `xe` (`/sys/class/drm/card*/device/`, stessa fonte della card hardware della dashboard) e
  nessuna misura del libero.
- `device_vram(a)` in `serve.rs` usa queste funzioni per `--sycl N` / `--vulkan N`; `--cpu` resta `None`.
- Per `--hardware auto|max` su queste schede il budget VRAM `auto` diventa «memoria libera meno un
  margine» solo se il libero è leggibile, altrimenti il totale.
- **Test**: unità sulla scelta della fascia (già in `hardware.rs`); in `rustico-sycl` un test che il
  totale sia > 0 e ≥ il libero, saltato con lo stub. **Fatto quando**: `rustico serve --sycl 0
  --hardware auto` stampa «workstation» sulla B60 e `rustico profiles` resta invariato.

## P10 — Budget su SYCL e Vulkan: controllo «entra o no» prima del caricamento — fatto 2026-12-17 per `serve`, verificato su Vulkan

Oggi `--vram-budget` e la parte VRAM di `--ram-budget` non hanno effetto su SYCL/Vulkan: il modello
viene caricato in blocco senza piano. `--ram-budget` limita soltanto `--prefix-cache-ram`, senza
sottrarre ciò che il modello occupa (`serve.rs`, rami `--sycl`/`--vulkan`/`--cpu`).

Non serve un piano a cache di esperti come su CUDA: su questi backend ogni peso sta nel dispositivo.
Basta una stima e un confronto.

1. **Stima** dei byte da mettere sul dispositivo: somma dei tensori del GGUF caricati (esperti inclusi,
   MTP solo con `--spec mtp`) + cache K/V del contesto (`--ctx`, tipo `--cache-type-k/v`) + attivazioni
   e stati DeltaNet. Riusare `rustico_moe::plan` con un'opzione «tutto sul dispositivo» invece di una
   seconda stima: i numeri restano coerenti con `rustico inspect --vram-budget`.
2. **Confronto** con `--vram-budget` (se non `auto`) e con la memoria del dispositivo (P9). Se non entra:
   errore prima di allocare, con le tre parti più grandi e il suggerimento (`--ctx` più basso, K/V
   `q4_0`, un quant più piccolo), come fa `BudgetTooSmall`. Con `auto` e memoria ignota: nessun controllo.
3. **`--ram-budget`**: sottrarre dal tetto la RAM del modello (embedding, parte mappata) prima di
   ridurre `--prefix-cache-ram`, come già fa il ramo CUDA (`plan.bytes_in(Place::Ram)`).
4. **Messaggio di avvio** con stima e budget, per vedere subito quanto margine resta.

- **Rischio**: la stima non conosce la frammentazione né il costo dei kernel/JIT; tenere un margine
  fisso (prima proposta 650 MiB come CUDA) e confrontare la stima con la memoria realmente allocata dopo
  il caricamento (misurare, poi registrare lo scarto in `docs/bench/`).
- **Test**: unità sul confronto (budget troppo piccolo → errore con le parti più grandi; `auto` →
  nessun errore; MTP conta solo se attivo); prova reale sulla B60 con un budget volutamente basso.
- **Dipende da P9** per il caso `auto`; il caso con budget esplicito si può fare prima.

## Da non fare ora

- **Grafo SYCL del decode**: rivalutato dopo P1–P7 (2026-12-17, `docs/bench/2026-12-17-sycl-graph-probe.md`).
  Solo Level Zero ha i grafi; un probe che riesegue un passo registrato dà 15,59 → 15,02 ms/token, cioè
  Level Zero circa alla pari con OpenCL senza grafo. Non adottato (D-045). Nella stessa occasione: input
  q8_1 condiviso fra i matvec di un blocco e logit copiati senza vettori temporanei, tg OpenCL 65,3 → 67,2.
- **XMX (`joint_matrix`)** per il prefill: provato e scartato (D-043).
- Gli esperimenti di matvec già scartati in `docs/bench/2026-12-16-sycl-vulkan-opt.md`.

## Dopo la serie

- Rimisurare la speculazione sulla B60 (ngram, MTP): con decode e verifica più rapidi il bilancio di D-040
  e D-044 può cambiare.
- Mergiare il branch in `develop` (senza push se l'utente non lo chiede).

Stima complessiva, da verificare: profondità 0 da 20.2 a ~15–16 ms di GPU per token (~60 tok/s); 16k da
52.5 a ~18–22 ms (~45–55 tok/s).
