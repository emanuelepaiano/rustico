#!/usr/bin/env bash
# DFlash 2 drafter check: for each prompt, a greedy run without and with `--spec dflash2`; the
# token ids must be identical (AGENTS.md §6), and the drafter's acceptance is printed.
#
#   MODEL=… DRAFTER=… [N=48] [BACKEND="--cpu"] [OUT=dir] scripts/dflash_check.sh
#
# Output: $OUT/<k>-{base,spec}.log, a summary on stdout.
set -euo pipefail
: "${MODEL:?path of the target GGUF}"
: "${DRAFTER:?path of the dflash2 GGUF}"
N=${N:-48}
BACKEND=${BACKEND:---cpu}
OUT=${OUT:-$(mktemp -d)}
BIN=${BIN:-./target/release/rustico}
mkdir -p "$OUT"

prompts=(
  "Write a Python function is_prime(n) that returns True when n is a prime number, with a short docstring."
  "What is the sum of the integers from 1 to 100? Explain the steps."
  "Explain in a few sentences why the sky is blue."
  "Write the opening paragraph of a short story about a lighthouse keeper who finds a message in a bottle."
)

fail=0
for k in "${!prompts[@]}"; do
  p=${prompts[$k]}
  common=(run $BACKEND --model "$MODEL" --chat --reasoning off --temp 0 -n "$N" --ids -p "$p")
  "$BIN" "${common[@]}" >"$OUT/$k-base.out" 2>"$OUT/$k-base.log"
  "$BIN" "${common[@]}" --spec dflash2 --drafter "$DRAFTER" ${FORCE-"--spec-force"} \
    >"$OUT/$k-spec.out" 2>"$OUT/$k-spec.log"
  a=$(grep -o 'ids: .*' "$OUT/$k-base.log")
  b=$(grep -o 'ids: .*' "$OUT/$k-spec.log")
  if [[ "$a" == "$b" ]]; then same=identical; else same=DIFFERENT; fail=1; fi
  echo "== prompt $k: $same"
  grep -E '^\[0\] prompt|^speculation|^kept' "$OUT/$k-base.log" "$OUT/$k-spec.log" | sed 's/^/   /'
done
echo "logs in $OUT"
exit $fail
