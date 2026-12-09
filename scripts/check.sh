#!/usr/bin/env bash
# CI locale: formattazione, clippy e test. Uso: scripts/check.sh [--cpu]
#   --cpu   build senza la feature `cuda` (macchine senza driver NVIDIA)
set -euo pipefail
cd "$(dirname "$0")/.."

features=()
if [[ "${1:-}" == "--cpu" ]]; then
    features=(--no-default-features)
fi

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "cargo fmt --check"
cargo fmt --all -- --check

step "cargo clippy (-D warnings)"
cargo clippy --workspace --all-targets "${features[@]}" -- -D warnings

step "cargo test"
cargo test --workspace "${features[@]}"

if [[ -n "${RUSTICO_MODELS:-}" ]]; then
    step "golden/model tests (RUSTICO_MODELS=$RUSTICO_MODELS)"
    cargo test --workspace "${features[@]}" -- --ignored
fi

printf '\n\033[32mOK\033[0m\n'
