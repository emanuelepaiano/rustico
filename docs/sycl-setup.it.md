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
# opzionale: compilazione AOT per Battlemage invece del JIT da SPIR-V
RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21 cargo test -p rustico-sycl -- --nocapture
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

Il modello intero gira sul dispositivo (attivazioni, cache KV e stati ricorrenti compresi; sull'host restano solo il gather dell'embedding e l'hashing di Engram). Per confrontare i backend usa `--temp 0`: altrimenti `run` campiona con un seed casuale. Velocità dopo il primo giro di ottimizzazione (`docs/bench/2026-12-16-sycl-vulkan-opt.it.md`): pp512 ≈ 468, tg ≈ 39.7 tok/s sulla B60, contro ≈ 267 / 29.5 di Vulkan. `RUSTICO_SYCL_PROFILE=1` stampa il tempo per kernel (la coda viene svuotata dopo ogni chiamata: più lento, ma mostra dove va il tempo del dispositivo). `rustico serve --sycl 0` e `rustico bench --sycl 0` funzionano come quelli Vulkan; `docker/Dockerfile.intel` impacchetta la build Intel (non ancora costruita). I kernel dei blocchi non hanno stub host (D-042): i golden test e `run --sycl` richiedono un dispositivo SYCL reale, senza i golden test saltano. I golden hanno un lock interno (due contesti SYCL insieme abortiscono).
