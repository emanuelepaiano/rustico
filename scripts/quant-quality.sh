#!/usr/bin/env bash
# Quality of the quants against UD-Q8_K_XL with llama-perplexity: base logits once, then KL
# divergence and perplexity of each quant on the same chunks. Writes to $RUSTICO_QUANT
# (default ~/.cache/rustico/quant; the base file is ~12.7 GB for 100 chunks).
# usage: scripts/quant-quality.sh <q8.gguf> <name>=<quant.gguf> ...
set -euo pipefail
L=${LLAMACPP_BUILD:-$(realpath "$(dirname "$0")/../../llama.cpp/build-cuda")}/bin
W=${RUSTICO_WIKITEXT:-$HOME/.cache/rustico/data/wikitext-2-raw/wiki.test.raw}
Q=${RUSTICO_QUANT:-$HOME/.cache/rustico/quant}
CHUNKS=${CHUNKS:-100}
# 6 GB VRAM: attention and the rest on the GPU, routed experts in RAM, 512-token micro-batches
ARGS=(-f "$W" -c 512 --chunks "$CHUNKS" -b 2048 -ub 512 -ngl 999 -ot exps=CPU -t 16)
mkdir -p "$Q"
BASE=$Q/base-q8kxl-512x$CHUNKS.kld
[ -f "$BASE" ] || "$L/llama-perplexity" -m "$1" "${ARGS[@]}" --kl-divergence-base "$BASE" > "$Q/base-q8kxl.log" 2>&1
shift
for q in "$@"; do
    n=${q%%=*}
    "$L/llama-perplexity" -m "${q#*=}" "${ARGS[@]}" --kl-divergence-base "$BASE" --kl-divergence > "$Q/kld-$n.log" 2>&1
    echo "== $n"
    grep -E "Mean PPL\(Q\)|Mean PPL\(base\)|PPL\(Q\)/PPL\(base\)|Mean    KLD|99.0%   KLD|Maximum KLD|RMS Δp|Same top p" "$Q/kld-$n.log"
done
