# Backend SYCL: installazione e prova (M13)

*Italiano · [English](sycl-setup.md)*

Il crate `rustico-sycl` compila sempre: senza oneAPI usa uno *stub* sull'host (`rustico_sycl::is_stub()` è `true`) e i test girano, ma **non provano nulla su GPU**. Per usare la Arc Pro B60 serve il compilatore DPC++.

## 1. Installare oneAPI (Ubuntu / Pop!_OS 24.04)

Il modo ufficiale è il repository APT di Intel (<https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html>, scegli Linux → APT). Serve almeno il pacchetto del compilatore:

```bash
sudo apt install intel-oneapi-compiler-dpcpp-cpp      # icpx, libsycl
sudo apt install libze-intel-gpu1 libze1 intel-opencl-icd   # runtime Level Zero/OpenCL per la B60
source /opt/intel/oneapi/setvars.sh
sycl-ls                                                # deve elencare la B60 (level_zero:gpu)
```

(Con driver `xe` e Mesa recente il runtime Level Zero può servire una versione più nuova di quella dei repository Ubuntu: vedi le note di compute-runtime di Intel.) Aggiungi il tuo utente ai gruppi `render` e `video` se `sycl-ls` non vede la scheda.

## 2. Compilare e provare

```bash
source /opt/intel/oneapi/setvars.sh
cargo clean -p rustico-sycl                 # per forzare il ricompilo con icpx
cargo test -p rustico-sycl -- --nocapture   # stampa "stub: false" se ha usato SYCL davvero
# opzionale: compilazione AOT per Battlemage, tenendo SPIR-V per gli altri dispositivi (sezione 5)
RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21,spir64 cargo test -p rustico-sycl -- --nocapture
```

`stub: false` e l'errore relativo ≲ 1e-6 sono il criterio di riuscita dello spike. Se `icpx` non compila `cpp/rsycl.cpp`, l'errore è nel codice SYCL, mai provato: riportalo e si corregge.

## 3. Provare il modello (dopo lo spike)

```bash
source /opt/intel/oneapi/setvars.sh
cargo build --release -p rustico-cli --features sycl
./target/release/rustico hw                      # sezione "SYCL devices": non deve dire "host stub"
./target/release/rustico run --model M.gguf --sycl 0 --prompt "The capital of France is" -n 16 --temp 0
RUSTICO_SYCL_DEVICE=0 RUSTICO_MODELS=$HOME/Modelli cargo test --release -p rustico-sycl --features golden --test golden_sycl -- --ignored --nocapture
```

Il modello intero gira sul dispositivo (attivazioni, cache KV e stati ricorrenti compresi; sull'host restano solo il gather dell'embedding e l'hashing di Engram). Per confrontare i backend usa `--temp 0`: altrimenti `run` campiona con un seed casuale. Velocità dopo il piano B60 (`docs/piano-prestazioni-b60.md`, P1–P6; `docs/bench/2026-12-17-sycl-kquants.it.md`): pp512 ≈ 510, tg ≈ 65 tok/s a profondità 0 e ≈ 60 a 16k su OpenCL (primo giro, `docs/bench/2026-12-16-sycl-vulkan-opt.it.md`: 468 / 39,7; Vulkan ≈ 267 / 29,5). Aggiornamento 2026-12-19 (`docs/bench/2026-12-19-verify-argmax.it.md`): con l'argmax sul dispositivo un file a esperti Q4_K decodifica a 72–75 tok/s con `serve` (client in streaming), l'AutoRound Q4_0 a 72,5; i numeri IQ3_XXS qui sopra non sono stati rimisurati. `RUSTICO_SYCL_PROFILE=1` stampa il tempo per kernel (la coda viene svuotata dopo ogni chiamata: più lento, ma mostra dove va il tempo del dispositivo). `rustico serve --sycl 0` e `rustico bench --sycl 0` funzionano come quelli Vulkan; `docker/Dockerfile.intel` impacchetta la build Intel (non ancora costruita). I kernel dei blocchi non hanno stub host (D-042): i golden test e `run --sycl` richiedono un dispositivo SYCL reale, senza i golden test saltano. I golden hanno un lock interno (due contesti SYCL insieme abortiscono).

## 5. Quale dispositivo, e il primo avvio

`rustico hw` elenca ogni dispositivo SYCL con il suo backend e la memoria. La stessa scheda compare una volta per backend:

```
- [0] Intel(R) Arc(TM) Pro B60 Graphics — OpenCL, 23.4 GiB
- [1] Intel(R) UHD Graphics — OpenCL, 36.1 GiB
- [2] Intel(R) Arc(TM) Pro B60 Graphics — Level Zero, 23.9 GiB (23.4 GiB free)
- [3] Intel(R) UHD Graphics — Level Zero, 36.1 GiB (26.5 GiB free)
```

Quali dispositivi compaiono, e in che ordine, **dipende dal runtime SYCL caricato**. Con il runtime 2026.2 le voci Level Zero compaiono solo con l'ambiente di oneAPI (`setvars.sh`), dopo quelle OpenCL (come sopra); senza, `--sycl 0` è la B60 su OpenCL. Con il runtime 2026.3 (compilatore 2026.3, con o senza `setvars.sh`) Level Zero viene prima: `[0]` B60 Level Zero, `[1]` UHD Level Zero, `[2]` B60 OpenCL, `[3]` UHD OpenCL. Controlla sempre `rustico hw` nell'ambiente in cui esegui. Il nome del backend (`sycl:… (OpenCL)`) è anche nella stringa del dispositivo del motore (`/v1/models`, dashboard).

**Quale scegliere.** Sulla B60 (2026-12-17, `docs/bench/2026-12-17-sycl-kquants.it.md`) OpenCL è più veloce in decode del ~5% (65,3 contro 62,2 tok/s a profondità 0) e Level Zero nel prefill del ~2% (520 contro 510 tok/s). OpenCL inoltre non riporta la memoria libera, quindi il controllo del budget (`--vram-budget auto`) può usare solo il totale. Il testo prodotto è lo stesso con entrambi. L'indice non viene scelto in automatico.

**Primo avvio dopo una build.** I kernel sono SPIR-V, compilati per la scheda dal driver al primo uso (JIT). Il driver Intel tiene il risultato in `~/.cache/neo_compiler_cache` (attivo di default). Il JIT costa quindi ~11 s solo al primo run dopo una ricompilazione o un aggiornamento del driver: `rustico run -n 1` impiega 17,6 s con `NEO_CACHE_PERSISTENT=0` e 6,4 s con la cache. La cache del runtime SYCL (`SYCL_CACHE_PERSISTENT=1`) non aggiunge niente.

**AOT (opzionale).** Per saltare quel primo JIT si possono compilare i kernel in anticipo per Battlemage. Serve il compilatore offline di Intel `ocloc`: `sudo apt install intel-ocloc`, dallo stesso PPA del runtime.

```bash
RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21,spir64 cargo build --release -p rustico-cli --features sycl
```

`spir64` tiene una copia SPIR-V per ogni altra GPU Intel (la UHD, altre generazioni). Il solo `intel_gpu_bmg_g21` dà un binario che gira solo su Battlemage. Senza `ocloc` la build con questi target fallisce (con un avviso di `build.rs`), e la build di default (JIT) non cambia. Misurato sulla B60 (`docs/bench/2026-12-17-sycl-aot.it.md`): il primo avvio senza cache del driver scende da 16–18 s a 6,6 s, velocità del decode e output non cambiano, e ogni build della libreria SYCL richiede ~28 s in più. L'AOT conviene quindi per una build di release avviata su macchine con la cache del driver fredda, non durante lo sviluppo.

## 6. oneMKL e la trappola di `compiler/latest`

Installare `intel-oneapi-mkl-devel` (serve solo per compilare il backend SYCL di llama.cpp) porta con sé un *runtime* più nuovo del compilatore (2026.3) senza `icpx`, e sposta lì `/opt/intel/oneapi/compiler/latest`. Dopo `setvars.sh`, quindi, `icpx` non è più nel `PATH`. Ora `build.rs` cerca anche in ogni `/opt/intel/oneapi/compiler/<versione>/bin` e prende la più recente che ha `icpx`. Avvisa se l'ambiente di oneAPI è impostato ma non trova il compilatore, perché altrimenti la build ricadrebbe in silenzio sullo stub host. Per avere compilatore e runtime della stessa versione: `sudo apt install intel-oneapi-compiler-dpcpp-cpp` (aggiorna il compilatore alla 2026.3). Fatto sulla macchina di riferimento il 2026-12-17: con icpx 2026.3 rustico dà la stessa velocità e gli stessi risultati golden (`docs/bench/2026-12-17-llamacpp-b60.it.md`).
