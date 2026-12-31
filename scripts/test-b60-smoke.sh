#!/usr/bin/env bash
# Local one-command regression & smoke suite for Intel Arc Pro B60 (SYCL).
set -euo pipefail

if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
  set +eu
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  set -eu
fi

echo "==> 1/5 Formatting check"
cargo fmt --all --check

echo "==> 2/5 Workspace clippy (SYCL)"
cargo clippy --workspace --all-targets --features sycl -- -D warnings

echo "==> 3/5 Unit & integration tests (server, deepseek41, nemochonk, cli multi-model)"
cargo test -p rustico-server -p rustico-deepseek41 -p rustico-nemochonk -p rustico-cli

echo "==> 4/5 Validate all docs/*.example.yaml"
for f in docs/*.example.yaml; do
  ./target/debug/rustico config check --no-files --config "$f" || cargo run -q -p rustico-cli -- config check --no-files --config "$f"
done

if [[ -f /home/lele/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-balanced.gguf ]]; then
  echo "==> 5/5 Real-file config check (B60 Studio)"
  cargo run -q -p rustico-cli -- config check --config docs/models-b60-studio.example.yaml
fi

echo "ALL CHECKS PASSED."
