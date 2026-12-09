#!/usr/bin/env bash
# Build tokenize_ref against llama.cpp and regenerate tests/golden/tokenizer/.
# Needs the reference model: $RUSTICO_MODELS/Qwen4-35b-a3b/…-00001-of-00002.gguf (vocab only is read).
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMACPP_SRC:-$(realpath ../../../llama.cpp)}
B=${LLAMACPP_BUILD:-$L/build-cuda}
M=${RUSTICO_MODELS:?set RUSTICO_MODELS}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
G=../../tests/golden/tokenizer
g++ -O2 -std=c++17 tokenize_ref.cpp -o tokenize_ref -I"$L/include" -I"$L/ggml/include" \
    -L"$B/bin" -lllama -Wl,-rpath,"$B/bin"
python3 -I gen_corpus.py "$G/corpus.bin"
./tokenize_ref "$M" "$G/corpus.bin" "$G/expected.txt" "$G/attrs.txt" 2>&1 | tail -1
