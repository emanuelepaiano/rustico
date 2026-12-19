# SYCL backend: installation and testing (M13)

*[Italiano](sycl-setup.it.md) · English*

The `rustico-sycl` crate always builds: without oneAPI it uses a host *stub* (`rustico_sycl::is_stub()` is `true`) and the tests run, but they **prove nothing on a GPU**. To use the Arc Pro B60 you need the DPC++ compiler.

## 1. Install oneAPI (Ubuntu / Pop!_OS 24.04)

The official way is Intel's APT repository (<https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html>, choose Linux → APT). You need at least the compiler package:

```bash
sudo apt install intel-oneapi-compiler-dpcpp-cpp      # icpx, libsycl
sudo apt install libze-intel-gpu1 libze1 intel-opencl-icd   # Level Zero/OpenCL runtime for the B60
source /opt/intel/oneapi/setvars.sh
sycl-ls                                                # must list the B60 (level_zero:gpu)
```

(With the `xe` driver and a recent Mesa, the Level Zero runtime may need a newer version than the one in the Ubuntu repositories: see Intel's compute-runtime notes.) Add your user to the `render` and `video` groups if `sycl-ls` does not see the card.

## 2. Build and test

```bash
source /opt/intel/oneapi/setvars.sh
cargo clean -p rustico-sycl                 # to force a rebuild with icpx
cargo test -p rustico-sycl -- --nocapture   # prints "stub: false" if it really used SYCL
# optional: AOT compilation for Battlemage, keeping SPIR-V for the other devices (section 5)
RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21,spir64 cargo test -p rustico-sycl -- --nocapture
```

`stub: false` and a relative error ≲ 1e-6 are the success criterion of the spike. If `icpx` fails to compile `cpp/rsycl.cpp`, the error is in the SYCL code, which has never been tried: report it and it will be fixed.

## 3. Try the model (after the spike)

```bash
source /opt/intel/oneapi/setvars.sh
cargo build --release -p rustico-cli --features sycl
./target/release/rustico hw                      # "SYCL devices" section: must not say "host stub"
./target/release/rustico run --model M.gguf --sycl 0 --prompt "The capital of France is" -n 16 --temp 0
RUSTICO_SYCL_DEVICE=0 RUSTICO_MODELS=$HOME/Models cargo test --release -p rustico-sycl --features golden --test golden_sycl -- --ignored --nocapture
```

The whole model runs on the device (activations, KV cache and recurrent state included; only the embedding gather and the Engram hashing stay on the host). Use `--temp 0` to compare backends: `run` otherwise samples with a random seed. Speed after the B60 plan (`docs/piano-prestazioni-b60.md`, P1–P6; `docs/bench/2026-12-17-sycl-kquants.md`): pp512 ≈ 510, tg ≈ 65 tok/s at depth 0 and ≈ 60 at 16k on OpenCL (first round, `docs/bench/2026-12-16-sycl-vulkan-opt.md`: 468 / 39.7; Vulkan ≈ 267 / 29.5). Update 2026-12-19 (`docs/bench/2026-12-19-verify-argmax.md`): with the arg-max on the device a Q4_K-experts file decodes at 72–75 tok/s through `serve` (streaming client), AutoRound Q4_0 at 72.5; the IQ3_XXS figures above were not re-measured. `RUSTICO_SYCL_PROFILE=1` prints the time per kernel (the queue is drained after every call: slower, but it shows where the device time goes). `rustico serve --sycl 0` and `rustico bench --sycl 0` work like the Vulkan ones; `docker/Dockerfile.intel` packages the Intel build (not built yet). The block kernels have no host stub (D-042): the golden tests and `run --sycl` need a real SYCL device, and without one the golden tests skip. Run the golden tests with `--test-threads=1` or leave them to their internal lock (two SYCL contexts at once abort).

## 4. Notes from the first run on the B60 (2026-12-16)

- **Resizable BAR and Above 4G Decoding must be on in the BIOS.** Without them the Level Zero runtime aborts (`Resizable BAR not detected` in `drm_neo.cpp`) and `sycl-ls` crashes, while Vulkan (Mesa) still works. Check: `lspci -vv -s <bus> | grep "Region 2"` must show a size close to the VRAM (32G), not 256M.
- Ubuntu's own `libze-intel-gpu1` (23.x) is too old for Battlemage: use the PPA `ppa:kobuk-team/intel-graphics` (`libze-intel-gpu1`, `libze1`, `intel-opencl-icd`).
- On Ubuntu 24.04 `icpx` picks GCC 14 even when only `libstdc++-13-dev` is installed ("C++ header location not resolved"): `build.rs` passes `--gcc-install-dir` for the newest GCC that has the headers (`RUSTICO_SYCL_GCC` overrides).
- The SYCL library is linked by `icpx` into `librsycl.so` (device code is finalized only by `icpx -fsycl` at link time); the binaries find it and `libsycl` through RUNPATH, no `LD_LIBRARY_PATH` needed in the build tree.
- `sycl-ls` lists the B60 twice (Level Zero and OpenCL): see section 5.

## 5. Which device, and the first start

`rustico hw` lists every SYCL device with its runtime backend and memory. The same card shows up once per backend:

```
- [0] Intel(R) Arc(TM) Pro B60 Graphics — OpenCL, 23.4 GiB
- [1] Intel(R) UHD Graphics — OpenCL, 36.1 GiB
- [2] Intel(R) Arc(TM) Pro B60 Graphics — Level Zero, 23.9 GiB (23.4 GiB free)
- [3] Intel(R) UHD Graphics — Level Zero, 36.1 GiB (26.5 GiB free)
```

Which devices appear, and in which order, **depends on the SYCL runtime that gets loaded**. With the 2026.2 runtime the Level Zero entries appear only with oneAPI's environment (`setvars.sh`), after the OpenCL ones (as above); without it `--sycl 0` is the B60 on OpenCL. With the 2026.3 runtime (compiler 2026.3, with or without `setvars.sh`) Level Zero comes first: `[0]` B60 Level Zero, `[1]` UHD Level Zero, `[2]` B60 OpenCL, `[3]` UHD OpenCL. Always check `rustico hw` in the environment you run in. The backend name (`sycl:… (OpenCL)`) is also in the engine's device string (`/v1/models`, dashboard).

**Which one.** On the B60 (2026-12-17, `docs/bench/2026-12-17-sycl-kquants.md`), OpenCL decodes ~5% faster (65.3 against 62.2 tok/s at depth 0) and Level Zero prefills ~2% faster (520 against 510 tok/s). OpenCL also reports no free memory, so the budget check (`--vram-budget auto`) can only use the total. Both give the same text. The index is not chosen automatically.

**First start after a build.** The kernels are SPIR-V, compiled for the card by the driver on first use (JIT). The Intel driver keeps the result in `~/.cache/neo_compiler_cache` (on by default). The JIT therefore costs ~11 s only on the first run after a rebuild or a driver update: `rustico run -n 1` takes 17.6 s with `NEO_CACHE_PERSISTENT=0` and 6.4 s with the cache. The SYCL runtime's own cache (`SYCL_CACHE_PERSISTENT=1`) adds nothing on top of it.

**AOT (optional).** To skip that first JIT, the kernels can be compiled ahead of time for Battlemage. This needs Intel's offline compiler `ocloc`: `sudo apt install intel-ocloc`, from the same PPA as the runtime.

```bash
RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21,spir64 cargo build --release -p rustico-cli --features sycl
```

`spir64` keeps a SPIR-V copy for any other Intel GPU (the UHD, other generations). `intel_gpu_bmg_g21` alone gives a binary that runs on Battlemage only. Without `ocloc`, the build with these targets fails (with a warning from `build.rs`), and the default build (JIT) is unaffected. Measured on the B60 (`docs/bench/2026-12-17-sycl-aot.md`): the first start without a driver cache drops from 16–18 s to 6.6 s, decode speed and output are unchanged, and each build of the SYCL library takes ~28 s more. AOT is therefore worth it for a release build that starts on machines with a cold driver cache, not during development.

## 6. oneMKL and the `compiler/latest` trap

Installing `intel-oneapi-mkl-devel` (needed only to build llama.cpp's SYCL backend) pulls in a newer *runtime* of the compiler (2026.3) without `icpx`, and moves `/opt/intel/oneapi/compiler/latest` to it. After `setvars.sh`, `icpx` is then no longer on `PATH`. `build.rs` now also looks in every `/opt/intel/oneapi/compiler/<version>/bin` and takes the newest that has `icpx`. It warns when oneAPI's environment is set but no compiler is found, because the build would otherwise silently fall back to the host stub. To keep compiler and runtime of the same version: `sudo apt install intel-oneapi-compiler-dpcpp-cpp` (upgrades the compiler to 2026.3). Done on the reference machine on 2026-12-17: rustico gives the same speed and the same golden results with icpx 2026.3 (`docs/bench/2026-12-17-llamacpp-b60.md`).
