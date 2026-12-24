#!/usr/bin/env bash
# Run the converted NemoChonk through llama.cpp on the CPU, then compare rustico's reference with it.
# Usage: real.sh <model.gguf> [prompt]. The dumps go to RUSTICO_NEMOCHONK_REF, outside the repo.
# The weights are read through mmap; repacking is off so llama.cpp makes no copy of them in RAM.
set -euo pipefail
model=$(realpath "$1")
prompt=${2:-"The capital of France is Paris. The capital of Italy is"}
cd "$(dirname "$0")/../.."
export LLAMACPP_SRC=${LLAMACPP_SRC:-$HOME/.cache/rustico/llama-ref}
export LLAMACPP_BUILD=${LLAMACPP_BUILD:-$LLAMACPP_SRC/build}
export RUSTICO_NEMOCHONK_REF=${RUSTICO_NEMOCHONK_REF:-$HOME/.cache/rustico/nemochonk-ref}
tools/act-dump/build.sh >/dev/null
mkdir -p "$RUSTICO_NEMOCHONK_REF"
names=(result_norm kqv_out-{3,7,12,17,22,27,32,36} ffn_moe_out-{3,4,5})
for i in $(seq 0 39); do names+=("attn_norm-$i" "l_out-$i"); done
ACT_DUMP_NO_REPACK=1 tools/act-dump/act_dump "$model" "$RUSTICO_NEMOCHONK_REF" "$prompt" "${names[@]}" \
    2>"$RUSTICO_NEMOCHONK_REF/llama.log" || { tail -20 "$RUSTICO_NEMOCHONK_REF/llama.log"; exit 1; }
RUSTICO_NEMOCHONK_GGUF=$model cargo test --release -q -p rustico-cpu --test golden_nemochonk -- \
    --ignored --nocapture released
