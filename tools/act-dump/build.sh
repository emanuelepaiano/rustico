#!/usr/bin/env bash
# Build act_dump against llama.cpp. Dumps go to $RUSTICO_ACT (default: ~/.cache/rustico/act),
# outside the repo: they are large and derived from the model weights.
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMACPP_SRC:-$(realpath ../../../llama.cpp)}
B=${LLAMACPP_BUILD:-$L/build-cuda}
g++ -O2 -std=c++17 -Wno-deprecated-declarations act_dump.cpp -o act_dump -I"$L/include" -I"$L/ggml/include" \
    -L"$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$B/bin"
