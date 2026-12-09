#!/usr/bin/env bash
# Build dequant_ref against a llama.cpp build and regenerate tests/golden/dequant/.
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMACPP_SRC:-$(realpath ../../../llama.cpp)}
B=${LLAMACPP_BUILD:-$L/build-cuda}
gcc -O2 dequant_ref.c -o dequant_ref -I"$L/ggml/include" -L"$B/bin" -lggml-base -Wl,-rpath,"$B/bin"
./dequant_ref ../../tests/golden/dequant
