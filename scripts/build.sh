#!/usr/bin/env bash
# Compila rustico: controlla i prerequisiti, sceglie da solo l'architettura della GPU e lancia cargo.
#
#   scripts/build.sh              # build completa (CUDA se c'è una GPU NVIDIA e nvcc)
#   scripts/build.sh --cpu        # solo CPU (nessun CUDA)
#   scripts/build.sh --nvrtc      # CUDA senza nvcc: kernel compilati all'avvio da NVRTC
#   scripts/build.sh --archs 86,89   # architetture CUDA esplicite (default: rilevate con nvidia-smi)
#   scripts/build.sh --check      # solo i controlli, non compila
#   scripts/build.sh --install    # dopo la build copia il binario in ~/.local/bin
#
# Variabili rispettate: CUDA_ARCHS, NVCC, CUDA_PATH, RUSTICO_NVRTC (come da AGENTS.md).
set -euo pipefail
cd "$(dirname "$0")/.."

mode=auto
archs="${CUDA_ARCHS:-}"
check_only=0
install=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) mode=cpu ;;
    --nvrtc) mode=nvrtc ;;
    --archs) archs="${2:?--archs vuole un valore}"; shift ;;
    --check) check_only=1 ;;
    --install) install=1 ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "opzione sconosciuta: $1 (vedi --help)" >&2; exit 2 ;;
  esac
  shift
done

ok()   { printf '  \033[32mok\033[0m     %s\n' "$*"; }
warn() { printf '  \033[33mavviso\033[0m %s\n' "$*"; }
fail() { printf '  \033[31mERRORE\033[0m %s\n' "$*" >&2; exit 1; }

echo "Controlli:"
command -v cargo >/dev/null || fail "cargo non trovato: installa Rust con https://rustup.rs"
ok "cargo $(cargo --version | cut -d' ' -f2), rustc $(rustc --version | cut -d' ' -f2) (serve Rust stabile con edition 2024)"
command -v cc >/dev/null || command -v gcc >/dev/null || fail "manca un compilatore C (sudo apt install build-essential)"
ok "compilatore C"

# nvcc: $NVCC, $CUDA_PATH/bin, $CUDA_HOME/bin, /usr/local/cuda/bin, PATH (come build.rs).
nvcc=""
for c in "${NVCC:-}" "${CUDA_PATH:+$CUDA_PATH/bin/nvcc}" "${CUDA_HOME:+$CUDA_HOME/bin/nvcc}" /usr/local/cuda/bin/nvcc "$(command -v nvcc || true)"; do
  if [ -n "$c" ] && [ -x "$c" ]; then nvcc="$c"; break; fi
done

gpu=""
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
fi

if [ "$mode" = auto ]; then
  if [ -n "$gpu" ] && [ -n "$nvcc" ]; then
    mode=cuda
  elif [ -n "$gpu" ]; then
    warn "GPU trovata ($gpu) ma nvcc no: uso NVRTC (kernel compilati all'avvio). Per nvcc installa il CUDA Toolkit."
    mode=nvrtc
  else
    warn "nessuna GPU NVIDIA rilevata (nvidia-smi): build solo CPU"
    mode=cpu
  fi
fi

case "$mode" in
  cuda)  ok "GPU: $gpu; nvcc: $nvcc ($("$nvcc" --version | tail -1))" ;;
  nvrtc)
    if [ -n "$gpu" ]; then ok "GPU: $gpu"; else warn "nessuna GPU rilevata: il binario CUDA non girerà qui"; fi
    ok "kernel compilati a runtime con NVRTC" ;;
  cpu)   ok "build solo CPU (--no-default-features): riferimento lento, utile per i test" ;;
esac

if [ "$mode" != cpu ] && [ -z "$archs" ]; then
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | tr -d '.' | paste -sd, - || true)"
  if [ -n "$cap" ]; then
    archs="$cap"
    ok "architettura CUDA rilevata: sm_$archs"
  else
    archs=86
    warn "architettura non rilevabile: uso sm_86 (CUDA_ARCHS=… per cambiarla)"
  fi
fi

if command -v free >/dev/null; then
  ram="$(free -g | awk '/^Mem:/{print $2}')"
  if [ "${ram:-0}" -ge 24 ]; then ok "RAM: ${ram} GiB"; else warn "RAM ${ram} GiB: per eseguire il modello ne servono almeno ~24-32 (la build non ne ha bisogno)"; fi
fi
if [ "$check_only" = 1 ]; then echo "Controlli finiti."; exit 0; fi

echo "Compilazione ($mode):"
case "$mode" in
  cuda)  CUDA_ARCHS="$archs" cargo build --release ;;
  nvrtc) RUSTICO_NVRTC=1 cargo build --release ;;
  cpu)   cargo build --release --no-default-features ;;
esac

bin=target/release/rustico
[ -x "$bin" ] || fail "la build è finita ma $bin non esiste"
ok "$("$bin" --version) → $PWD/$bin"
if [ "$install" = 1 ]; then
  mkdir -p "$HOME/.local/bin"
  install -m 755 "$bin" "$HOME/.local/bin/rustico"
  ok "installato in ~/.local/bin/rustico (controlla che sia nel PATH)"
fi
echo "Prossimo passo: $bin hw   e poi   $bin serve --model <file.gguf> --profile coding   (vedi docs/GUIDA.it.md)"
