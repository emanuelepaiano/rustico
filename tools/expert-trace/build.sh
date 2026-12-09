#!/usr/bin/env bash
# Build expert_trace against a llama.cpp build (default ../../../llama.cpp/build-cuda).
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMACPP_SRC:-$(realpath ../../../llama.cpp)}
B=${LLAMACPP_BUILD:-$L/build-cuda}
g++ -O2 -std=c++17 -Wno-deprecated-declarations expert_trace.cpp -o expert_trace \
    -I"$L/include" -I"$L/ggml/include" -L"$B/bin" -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$B/bin"
echo "built $(pwd)/expert_trace"
