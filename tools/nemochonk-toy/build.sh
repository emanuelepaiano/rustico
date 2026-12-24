#!/usr/bin/env bash
# Regenerate tests/golden/nemochonk/: build the toy models, run them through llama.cpp on the CPU
# and keep the dumped tensors. LLAMACPP_SRC/LLAMACPP_BUILD: llama.cpp 71cc0a444 or later.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LLAMACPP_SRC=${LLAMACPP_SRC:-$HOME/.cache/rustico/llama-ref}
export LLAMACPP_BUILD=${LLAMACPP_BUILD:-$LLAMACPP_SRC/build}
tools/act-dump/build.sh >/dev/null
tmp=$(mktemp -d)
trap 'rm -rf "${tmp:?}"' EXIT
RUSTICO_TOY_DIR=$tmp cargo test --release -q -p rustico-cpu --test golden_nemochonk -- --ignored write_toy_models
ids=ids:1,17,5,42,9,63,2,2,30,11,54,7,23,48,3,36,60,14,27,8,51,19,40,33
names=(attn_norm-{0,1,2,3} l_out-{0,1,2,3} ffn_moe_out-{2,3} result_norm)
for set in f32 mxfp4; do
    out=tests/golden/nemochonk/$set
    mkdir -p "$out"
    rm -f "${out:?}"/*.bin
    tools/act-dump/act_dump "$tmp/$set.gguf" "$out" "$ids" "${names[@]}" 2>"$tmp/$set.log" || { tail -20 "$tmp/$set.log"; exit 1; }
    rm -f "${out:?}/tokens.bin"
    echo "$set: $(ls "$out" | wc -l) tensors"
done
