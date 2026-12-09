#!/usr/bin/env bash
# Build sampler_ref against llama.cpp and write the reference draws next to the p1 dump
# ($RUSTICO_ACT/p1/sampler.txt, default ~/.cache/rustico/act).
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMACPP_SRC:-$(realpath ../../../llama.cpp)}
B=${LLAMACPP_BUILD:-$L/build-cuda}
g++ -O2 -std=c++17 sampler_ref.cpp -o sampler_ref -I"$L/include" -I"$L/ggml/include" \
    -L"$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$B/bin"
A=${RUSTICO_ACT:-$HOME/.cache/rustico/act}
./sampler_ref "$A/p1/logits#0.bin" "$A/p1/sampler.txt"
