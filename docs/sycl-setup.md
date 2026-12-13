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

Today only the dense matrix-vector products run on SYCL; the rest of the model stays on the CPU, so speed will be low: the test is there to verify correctness (same output as CPU and Vulkan), not performance.
