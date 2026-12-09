#!/usr/bin/env bash
# Baseline llama.cpp con protocollo termico (vedi docs/bench/baseline-llamacpp.md).
# Uso: scripts/bench-llamacpp.sh <model.gguf> [out_dir]
# Variabili: RUSTICO_LLAMACPP (default ../llama.cpp/build-cuda), COOLDOWN (s, default 180),
#            NCMOE (configurazioni alternate, default "99 31"), DEPTHS (default "0 4096 32768 65536").
set -euo pipefail
model=${1:?model path}
out=${2:-/tmp/rustico-bench-$(date +%Y%m%d-%H%M%S)}
bin=${RUSTICO_LLAMACPP:-$(dirname "$0")/../../llama.cpp/build-cuda}/bin/llama-bench
cooldown=${COOLDOWN:-180}
read -r -a ncmoe <<<"${NCMOE:-99 31}"
read -r -a depths <<<"${DEPTHS:-0 4096 32768 65536}"
mkdir -p "$out"

temp() { sensors | awk '/^Package id 0/ {print $4}'; }

{
    echo "# $(date -Is) $(system76-power profile 2>/dev/null | head -1)"
    echo "# model=$model cooldown=${cooldown}s"
} | tee "$out/log.txt"

for d in "${depths[@]}"; do
    # A B A B: each configuration twice, alternated.
    for rep in 1 2; do
        for n in "${ncmoe[@]}"; do
            sleep "$cooldown"
            t0=$(temp)
            if [[ $d == 0 ]]; then args=(-p 0 -n 128 -r 3); else args=(-p 512 -n 128 -d "$d" -r 1); fi
            res=$("$bin" -m "$model" -ngl 99 -ncmoe "$n" -fa on -ctk q8_0 -ctv q8_0 -t 8 \
                "${args[@]}" -o jsonl 2>"$out/err-d$d-n$n-$rep.txt" || echo '{"error":true}')
            t1=$(temp)
            while IFS= read -r line; do
                echo "{\"depth\":$d,\"ncmoe\":$n,\"rep\":$rep,\"temp_before\":\"$t0\",\"temp_after\":\"$t1\",\"res\":$line}" \
                    | tee -a "$out/results.jsonl"
            done <<<"$res"
        done
    done
done
echo "done: $out/results.jsonl"
