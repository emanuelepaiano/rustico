#!/usr/bin/env bash
# Build logit_dump and write llama.cpp's logits for every prompt of tests/golden/logits/prompts,
# CPU and CUDA, to $RUSTICO_GOLDEN (default ~/.cache/rustico/golden): about 1 MB per token,
# derived from the model weights, so outside the repo.
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMACPP_SRC:-$(realpath ../../../llama.cpp)}
B=${LLAMACPP_BUILD:-$L/build-cuda}
g++ -O2 -std=c++17 -Wno-deprecated-declarations logit_dump.cpp -o logit_dump -I"$L/include" -I"$L/ggml/include" \
    -L"$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$B/bin"
M=${1:-$RUSTICO_MODELS/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
G=${RUSTICO_GOLDEN:-$HOME/.cache/rustico/golden}
for mode in cpu cuda; do
    mkdir -p "$G/$mode"
    for p in ../../tests/golden/logits/prompts/*.txt; do
        ./logit_dump "$M" "$p" "$G/$mode/$(basename "$p" .txt).bin" "$mode" 2> >(grep -E "tokens ->|error|failed" >&2)
    done
done
