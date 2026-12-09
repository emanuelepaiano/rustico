#!/usr/bin/env bash
# Build render_ref against llama.cpp and regenerate tests/golden/chat-template/.
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMACPP_SRC:-$(realpath ../../../llama.cpp)}
B=${LLAMACPP_BUILD:-$L/build-cuda}
G=../../tests/golden/chat-template
g++ -O1 -std=c++17 render_ref.cpp -o render_ref -I"$L/common" -I"$L/vendor" -I"$L/include" \
    -L"$B/bin" -lllama-common -Wl,-rpath,"$B/bin"
python3 -I gen_cases.py "$G/cases.jsonl"
./render_ref "$G/qwen4.jinja" "$G/cases.jsonl" "$G/expected.jsonl"
