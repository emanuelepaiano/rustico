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
# optional: AOT compilation for Battlemage instead of JIT from SPIR-V
RUSTICO_SYCL_TARGETS=intel_gpu_bmg_g21 cargo test -p rustico-sycl -- --nocapture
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

The whole model runs on the device (activations, KV cache and recurrent state included; only the embedding gather and the Engram hashing stay on the host). Use `--temp 0` to compare backends: `run` otherwise samples with a random seed. Speed after the first optimization round (`docs/bench/2026-12-16-sycl-vulkan-opt.md`): pp512 ≈ 468, tg ≈ 39.7 tok/s on the B60, against ≈ 267 / 29.5 on Vulkan. `RUSTICO_SYCL_PROFILE=1` prints the time per kernel (the queue is drained after every call: slower, but it shows where the device time goes). `rustico serve --sycl 0` and `rustico bench --sycl 0` work like the Vulkan ones; `docker/Dockerfile.intel` packages the Intel build (not built yet). The block kernels have no host stub (D-042): the golden tests and `run --sycl` need a real SYCL device, and without one the golden tests skip. Run the golden tests with `--test-threads=1` or leave them to their internal lock (two SYCL contexts at once abort).

## 4. Notes from the first run on the B60 (2026-12-16)

- **Resizable BAR and Above 4G Decoding must be on in the BIOS.** Without them the Level Zero runtime aborts (`Resizable BAR not detected` in `drm_neo.cpp`) and `sycl-ls` crashes, while Vulkan (Mesa) still works. Check: `lspci -vv -s <bus> | grep "Region 2"` must show a size close to the VRAM (32G), not 256M.
- Ubuntu's own `libze-intel-gpu1` (23.x) is too old for Battlemage: use the PPA `ppa:kobuk-team/intel-graphics` (`libze-intel-gpu1`, `libze1`, `intel-opencl-icd`).
- On Ubuntu 24.04 `icpx` picks GCC 14 even when only `libstdc++-13-dev` is installed ("C++ header location not resolved"): `build.rs` passes `--gcc-install-dir` for the newest GCC that has the headers (`RUSTICO_SYCL_GCC` overrides).
- The SYCL library is linked by `icpx` into `librsycl.so` (device code is finalized only by `icpx -fsycl` at link time); the binaries find it and `libsycl` through RUNPATH, no `LD_LIBRARY_PATH` needed in the build tree.
- `sycl-ls` lists the B60 twice (Level Zero and OpenCL); `rustico hw` shows the Level Zero ones first. Choosing the device by backend is not done yet.
