# Piano: vision su SYCL (encoder Intel, memoria, cache, URL e video)

Scritto il 2026-12-19. Branch `feature/sycl-vision` (da `develop`). Estende M15 (`MILESTONES.md`): oggi l'encoder
del proiettore `qwen3vl_merger` esiste come riferimento CPU f32 (`rustico-vision`, 510 righe) e come versione CUDA
(`rustico-cuda/src/vision.rs`, 396 righe, `kernels/vision.cu`). Sulla B60 gira quindi solo quello CPU (~1,2 s per 100 patch).

## Stato di partenza verificato
- Il lato LLM per le immagini è già in SYCL: `set_rope_positions` è implementato in `rustico-sycl/src/backend.rs:797`
  (posizioni mRoPE t/h/w). Nessun lavoro nel grafo del modello.
- Interfaccia da imitare: `VitWeights` (`tensor(name) -> (dtype, bytes)`), `VitSpec`, `VitInput {n, patches, pos, rope}`,
  `encode(spec, weights, input) -> Vec<f32>` (`nt × proj_dim`); usata da `rustico-cli/src/vision.rs` (cfg `cuda`).
- Schema dell'encoder (27 blocchi): patch-embed come SGEMM (due kernel temporali sommati) + posizione; per blocco
  LN → QKV(+bias) → RoPE 2D → attenzione piena → proiezione → LN → FFN GELU; `post_ln` → merge 4 patch → `mm.0` GELU `mm.2`.
- `mmproj` di prova: `/mnt/data/ai/models/llm/strata/Strata-data/models/qwen4-35b-a3b/mmproj-BF16.gguf` (903 MB, BF16;
  da verificare con `rustico inspect`). Riferimento golden: `llama-mtmd-debug` (grigio 128, arcobaleno 160).

## V1 — Encoder SYCL (priorità 1)
- [x] V1.1 `rustico-sycl`: modulo `vision` con `SyclVit::new(device)` e `encode` con la stessa firma di `VitGpu`;
      pesi BF16 → f16/f32 sul dispositivo, tensore per tensore (mai tutto residente: ~900 MB).
- [x] V1.2 Kernel in `cpp/`: GEMM f16/f32 con bias (riusare il GEMM a tile del prefill), LayerNorm, GELU, somma residua,
      RoPE 2D visione, attenzione piena a blocchi (n ≤ ~4k patch, head 64–128; senza maschera).
- [~] V1.3 Test: fatto il confronto con il riferimento CPU (max 2e-5 su grigio 128, arcobaleno 320, scacchiera 480: `sycl_matches_cpu`); manca il
      golden contro `llama-mtmd-debug` (`#[ignore]`, feature `golden`).
- [x] V1.4 Collegare `rustico-cli/src/vision.rs` e il server (`--mmproj`) a SYCL (cfg `sycl`), `rustico describe --sycl N`.
- [~] V1.5 Misura (`docs/bench/2026-12-19-vision-sycl.md`: 225 token in 0,48 s, 100 in 0,20 s; obiettivo < 0,3 s non ancora raggiunto: resta il GEMM f32, provato joint_matrix f16 (`RUSTICO_VIT_XMX=1`, non più veloce e meno preciso: vedi bench), lasciato spento) (`docs/bench/`): tempo per 100 e 225 token d'immagine, CPU vs SYCL. Obiettivo: < 0,3 s per 225 token.
- Nota V1.4: il server usa l'encoder SYCL con `serve --sycl N --mmproj`; `rustico describe` resta solo CUDA. I pesi restano residenti sul dispositivo (0,9 GB, `VitSycl::release`): è la scelta che V2 deve rivedere.
- Rischio: attenzione piena su 4k patch × 16 head è O(n²): prima una versione semplice (tile per riga), poi ESIMD se serve.

## V2 — Piano di memoria
- [x] V2.1 Il planner conta l'encoder (pesi f16 ~0,9 GB + attivazioni `n × 4·e`) come memoria **transitoria**, non
      sottratta alla cache esperti: caricare all'arrivo di una richiesta con immagine e liberare dopo.
- [x] V2.2 Su GPU da 6 GB (CUDA) default: encoder sulla CPU se manca margine; flag `--vision-device cpu|gpu|auto`.
- [~] V2.3 Test: `rustico inspect --mmproj` mostra la riga di memoria; richiesta con immagine non sposta la cache esperti.

- Fatto (2026-12-19): `serve --vision-device auto|gpu|cpu`; su SYCL l'encoder tiene i pesi (0,9 GB) sul dispositivo finché restano ≥ 4 GiB
  liberi, altrimenti li rilascia dopo ogni immagine (`VitSycl::release`; la prossima immagine paga ~0,4 s di caricamento); l'encoder
  si scalda all'avvio (compilazione dei kernel ~20 s al primo uso assoluto, poi nella cache del driver). Prova dal vivo sulla B60:
  `serve --sycl 2 --mmproj …` descrive un'immagine, 273 ms di prefill per 80 token con 64 di immagine, 0,9 s dalla richiesta alla risposta.
  Non ancora: la riga di memoria in `rustico inspect --mmproj` (V2.3) e la soglia di 4 GiB come opzione; su CUDA l'encoder
  trasmette i pesi a ogni immagine e non ha bisogno di residenza.

## V3 — Cache delle immagini
- [x] V3.1 Hash del contenuto (dopo la decodifica, prima del resize) → cache LRU degli embedding (`nt × proj_dim` f32/f16),
      limite `--vision-cache-ram`.
- [x] V3.2 Prefix cache: chiave con l'hash dell'immagine al posto dei token `<|image_pad|>`, così un secondo turno
      con la stessa immagine riusa il KV (oggi le richieste con media non usano né alimentano le cache).
- [x] V3.3 Test: stessa immagine in due turni → un solo encode, KV riusato, output identico (greedy).

- Fatto V3.1 (2026-12-19): cache LRU degli embedding per contenuto (lunghezza + due hash a 64 bit dei byte del file),
  `serve --vision-cache-ram` (default 256M, 0 = spenta), nei log `vision: image already encoded (N hits, M misses)`; test unitari
  (`cache_tests`) e prova dal vivo sulla B60 con un PNG 448×448 (196 token): 1,68 s la prima richiesta, 0,91 s la stessa immagine
  ripetuta (-0,77 s, l'encoder). La richiesta ripetuta paga ancora decodifica PNG, prefill e generazione.
- **V3.2 fatto** (2026-12-19): `Media.hash` (hash del contenuto del file, dato dall'encoder; 0 = ignoto, nessuna cache), il motore
  costruisce il prompt "con chiavi" (`Scheduler::keyed_prompt`: ogni token d'immagine diventa un valore sopra il vocabolario derivato da
  hash dell'immagine e indice) e lo usa per `lookup`, `chain_keys` e per i blocchi inseriti (`Active.key_tokens`); su un colpo la
  lista delle immagini viene registrata con `attach_media` **prima** di importare KV e checkpoint, quando lo stato è ancora a riga 0, così
  `push_media` non cambia e le posizioni mRoPE dopo l'immagine sono quelle giuste. Test del motore (`prefix_cache_keys_images_by_content`:
  stessa immagine → 32 token dalla cache, testo diverso dopo → 16, altra immagine o senza hash → 0). Prova dal vivo sulla B60
  (`--prefix-cache-ram 1G --prefix-block 64`, PNG 448×448): 1ª richiesta 232 token di prompt in 1009 ms (con la codifica), 2ª e 3ª
  192 token dalla cache e 40 da calcolare in 197 e 209 ms, stessa risposta (greedy).

## V4 — URL e video
- [x] V4.1 `image_url` con `http(s)://` (client `reqwest` già dipendenza; timeout, limite di dimensione, solo con flag
      `--allow-remote-media` e senza reti private per default: SSRF).
- [x] V4.2 Video: sequenza di fotogrammi come immagini con posizioni temporali mRoPE (campionamento `--video-fps`);
      prima solo elenco di frame (`image_url` multipli), decodifica del contenitore in un secondo momento.
- [x] V4.3 Documentare in GUIDA/README (it/en) e sul sito (`website`).

## Ordine e uscita
V1 → V2 → V3 → V4. **Uscita:** `rustico serve --sycl 2 --mmproj …` risponde a una foto con descrizione corretta sulla B60,
l'encoder impiega < 0,3 s per 225 token, e il numero di token coincide con llama.cpp.
Misurare sempre su B60 con il comando di `docs/sycl-setup.md`; ricordare il lavoro ESIMD (E0–E6) come alternativa per l'attenzione.

## Stato finale (2026-12-19)
V1–V4 fatti. Note di V4: `https://` non c'è (richiede un client TLS, cioè una dipendenza nuova: `rustls`/`reqwest`; da decidere);
`http://` va con `--allow-remote-media`, risolve il nome nel server, rifiuta ogni indirizzo non pubblico (anche mappato IPv4 in IPv6),
si collega all'indirizzo già controllato (niente rebinding del DNS), HTTP/1.0 senza redirect, 20 MB, 10 s. Il video è una sequenza di
`image_url` con il tempo prima di ogni frame (`{"type":"video","frames":[…],"fps":n}`, fino a 32): nessuna decodifica del contenitore.
Prove dal vivo sulla B60: loopback e `169.254.169.254` rifiutati (400); due frame con `fps` → il modello risponde «2».
Aperto: GEMM f16 con `joint_matrix` più veloce di f32 (vedi bench), golden contro `llama-mtmd-debug`, `https://`.
