#!/usr/bin/env bash
# Impacchetta una release: compila da un branch/tag di release e produce .deb, .tar.gz e/o .zip.
#
#   scripts/package-release.sh                          # branch corrente, variante cpu, deb+tar.gz
#   scripts/package-release.sh release/0.3.0            # un branch di release (o un tag, es. release-0.3.0)
#   scripts/package-release.sh release/0.3.0 --variant cpu,sycl --format deb,tar,zip
#   scripts/package-release.sh --binary target/sycl/release/rustico --variant sycl   # senza compilare
#
# Opzioni:
#   REF                  branch o tag git da compilare (default: HEAD). Si compila in un worktree
#                        temporaneo: la cartella di lavoro non viene toccata.
#   --variant LISTA      cpu | cuda | sycl, separati da virgola (default: cpu)
#   --format LISTA       deb | tar | zip, separati da virgola (default: deb,tar)
#   --out DIR            cartella di uscita (default: dist/)
#   --binary FILE        usa un binario già compilato invece di compilare (una sola variante)
#   --keep-worktree      non cancella il worktree temporaneo (debug)
#   -h, --help
#
# Uscita in DIR:
#   rustico[-VARIANTE]_VERSIONE_ARCH.deb            (pacchetto Debian; "rustico" per cpu)
#   rustico-VERSIONE-linux-ARCH-VARIANTE.tar.gz/.zip
#   SHA256SUMS
#
# La versione è quella di [workspace.package] nel Cargo.toml del REF. Le librerie condivise che non sono
# del sistema (oneAPI per sycl, i runtime CUDA) vengono copiate accanto al binario e trovate da un
# piccolo script di avvio (LD_LIBRARY_PATH): non serve patchelf. I driver (Level Zero/OpenCL di Intel,
# libcuda di NVIDIA) restano a carico del sistema, e sono dichiarati come Recommends nel .deb.
#
# cuda: architetture di default 75,80,86,89 (+PTX); cambiarle con CUDA_ARCHS. cudarc carica libcuda/libcublas/libnvrtc a runtime
# (dynamic-loading): nel pacchetto non finisce nessuna libreria NVIDIA, restano a carico del sistema.
# DEB_LIBC_MIN: versione minima di libc6 dichiarata nei .deb (default 2.35 = Ubuntu 22.04; con una build su Ubuntu 24.04 mettere 2.39).
# Variabili: CARGO_TARGET_DIR (default: target/package nel worktree), CUDA_ARCHS/NVCC (come AGENTS.md §3),
# SYCL_SETVARS (default /opt/intel/oneapi/setvars.sh).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
ref=HEAD
variants=cpu
formats=deb,tar
out="$root/dist"
binary=""
keep=0

while [ $# -gt 0 ]; do
  case "$1" in
    --variant) variants="${2:?--variant vuole un valore}"; shift ;;
    --format) formats="${2:?--format vuole un valore}"; shift ;;
    --out) out="$(realpath -m "${2:?--out vuole un valore}")"; shift ;;
    --binary) binary="$(realpath "${2:?--binary vuole un file}")"; shift ;;
    --keep-worktree) keep=1 ;;
    -h|--help) sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "opzione sconosciuta: $1 (vedi --help)" >&2; exit 2 ;;
    *) ref="$1" ;;
  esac
  shift
done

IFS=, read -ra VARIANTS <<<"$variants"
IFS=, read -ra FORMATS <<<"$formats"
for v in "${VARIANTS[@]}"; do
  case "$v" in cpu | cuda | sycl) ;; *) echo "variante sconosciuta: $v (cpu|cuda|sycl)" >&2; exit 2 ;; esac
done
for f in "${FORMATS[@]}"; do
  case "$f" in deb | tar | zip) ;; *) echo "formato sconosciuto: $f (deb|tar|zip)" >&2; exit 2 ;; esac
done
[ -z "$binary" ] || [ "${#VARIANTS[@]}" -eq 1 ] || { echo "--binary vale per una sola variante" >&2; exit 2; }
need() { command -v "$1" >/dev/null || { echo "manca il comando '$1'" >&2; exit 1; }; }
for f in "${FORMATS[@]}"; do
  case "$f" in deb) need dpkg-deb; need fakeroot ;; tar) need tar ;; zip) need zip ;; esac
done
need git; need sha256sum

git -C "$root" rev-parse --verify --quiet "$ref^{commit}" >/dev/null || { echo "ref non trovato: $ref" >&2; exit 1; }
commit="$(git -C "$root" rev-parse --short "$ref^{commit}")"

# Sorgenti del REF in un worktree pulito (con --binary servono solo i file di documentazione).
work="$(mktemp -d "${TMPDIR:-/tmp}/rustico-pkg.XXXXXX")"
src="$work/src"
cleanup() {
  git -C "$root" worktree remove --force "$src" >/dev/null 2>&1 || true
  [ "$keep" = 1 ] && echo "worktree conservato: $work" || rm -rf "$work"
}
trap cleanup EXIT
git -C "$root" worktree add --detach "$src" "$ref" >/dev/null 2>&1

version="$(sed -n '/^\[workspace.package\]/,/^\[/{s/^version *= *"\(.*\)"/\1/p}' "$src/Cargo.toml" | head -1)"
[ -n "$version" ] || { echo "versione non trovata in Cargo.toml" >&2; exit 1; }
arch_uname="$(uname -m)"
case "$arch_uname" in
  x86_64) deb_arch=amd64 ;;
  aarch64) deb_arch=arm64 ;;
  *) deb_arch="$arch_uname" ;;
esac
echo "== rustico $version ($ref @ $commit), $arch_uname, varianti: $variants, formati: $formats"
mkdir -p "$out"

# ---- compilazione ----
build() { # variante -> stampa il percorso del binario
  local v="$1" feats="zstd" tdir="${CARGO_TARGET_DIR:-$src/target/package}-$1"
  case "$v" in cuda) feats="zstd cuda" ;; sycl) feats="zstd sycl" ;; esac
  (
    cd "$src"
    if [ "$v" = sycl ]; then
      # shellcheck disable=SC1090
      [ -f "${SYCL_SETVARS:-/opt/intel/oneapi/setvars.sh}" ] || { echo "oneAPI non trovato (SYCL_SETVARS)" >&2; exit 1; }
      set +eu  # setvars.sh non regge -e/-u
      source "${SYCL_SETVARS:-/opt/intel/oneapi/setvars.sh}" >/dev/null 2>&1
      set -eu
      command -v icpx >/dev/null || { echo "icpx non trovato dopo setvars.sh" >&2; exit 1; }
    fi
    # Un pacchetto va su GPU diverse dalla mia: fatbin per Turing..Ada e PTX per le successive.
    [ "$v" != cuda ] || export CUDA_ARCHS="${CUDA_ARCHS:-75,80,86,89}"
    CARGO_TARGET_DIR="$tdir" cargo build --release --locked -p rustico-cli --no-default-features \
      --features "$feats" >&2
  )
  echo "$tdir/release/rustico"
}

# ---- librerie da portarsi dietro: tutto ciò che ldd trova fuori dal sistema ----
bundled_libs() { # binario -> elenco di file .so (percorsi reali)
  ldd "$1" 2>/dev/null | awk '/=> \// {print $3}' | while read -r lib; do
    case "$lib" in
      /lib/* | /lib64/* | /usr/lib/* | /usr/lib64/*) ;;                 # del sistema
      *) echo "$lib" ;;                                                 # oneAPI, build dir, CUDA...
    esac
  done
}

# Prepara la radice di installazione ($1) con prefisso /usr: binario, librerie, documenti.
stage_tree() { # radice variante binario
  local rt="$1" v="$2" bin="$3" libs
  install -d "$rt/usr/bin" "$rt/usr/share/doc/rustico"
  mapfile -t libs < <(bundled_libs "$bin" | sort -u)
  if [ "${#libs[@]}" -gt 0 ]; then
    install -d "$rt/usr/lib/rustico/lib"
    install -m 0755 "$bin" "$rt/usr/lib/rustico/rustico"
    for l in "${libs[@]}"; do install -m 0755 "$(readlink -f "$l")" "$rt/usr/lib/rustico/lib/$(basename "$l")"; done
    cat >"$rt/usr/bin/rustico" <<'EOF'
#!/bin/sh
# Avvio di rustico con le librerie incluse nel pacchetto (oneAPI / CUDA).
here="$(dirname "$(readlink -f "$0")")"
base="$here/../lib/rustico"
LD_LIBRARY_PATH="$base/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$base/rustico" "$@"
EOF
    chmod 0755 "$rt/usr/bin/rustico"
  else
    install -m 0755 "$bin" "$rt/usr/bin/rustico"
  fi
  for f in LICENSE THIRD_PARTY.md README.md README.it.md CHANGELOG.md CHANGELOG.it.md; do
    [ -f "$src/$f" ] && install -m 0644 "$src/$f" "$rt/usr/share/doc/rustico/$f"
  done
  for f in GUIDA.md GUIDA.it.md sycl-setup.md sycl-setup.it.md; do
    [ -f "$src/docs/$f" ] && install -m 0644 "$src/docs/$f" "$rt/usr/share/doc/rustico/$f"
  done
  [ "$v" = sycl ] || rm -f "$rt/usr/share/doc/rustico"/sycl-setup*.md
}

for v in "${VARIANTS[@]}"; do
  if [ -n "$binary" ]; then bin="$binary"; else bin="$(build "$v")"; fi
  [ -x "$bin" ] || { echo "binario assente: $bin" >&2; exit 1; }
  stage="$work/stage-$v"
  rm -rf "$stage"
  stage_tree "$stage" "$v" "$bin"
  strip --strip-unneeded "$stage/usr/bin/rustico" "$stage/usr/lib/rustico/rustico" 2>/dev/null || true
  size_kb="$(du -sk "$stage" | cut -f1)"

  # ---- tar.gz / zip: stessa disposizione sotto una cartella versione ----
  name="rustico-$version-linux-$arch_uname-$v"
  if printf '%s\n' "${FORMATS[@]}" | grep -qE '^(tar|zip)$'; then
    pk="$work/pk-$v/$name"
    rm -rf "$work/pk-$v"; mkdir -p "$pk"
    cp -a "$stage/usr/bin" "$pk/bin"
    if [ -d "$stage/usr/lib/rustico" ]; then cp -a "$stage/usr/lib/rustico" "$pk/lib"; fi
    cp -a "$stage/usr/share/doc/rustico" "$pk/doc"
    # con le librerie incluse l'avvio cerca "lib/rustico" accanto: nel tar il binario sta in lib/
    if [ -f "$pk/lib/rustico" ]; then
      cat >"$pk/bin/rustico" <<'EOF'
#!/bin/sh
here="$(dirname "$(readlink -f "$0")")"
base="$here/../lib"
LD_LIBRARY_PATH="$base/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$base/rustico" "$@"
EOF
      chmod 0755 "$pk/bin/rustico"
    fi
    printf 'rustico %s (%s, %s)\nRef: %s @ %s\n' "$version" "$v" "$arch_uname" "$ref" "$commit" >"$pk/VERSION"
  fi
  for f in "${FORMATS[@]}"; do
    case "$f" in
      tar)
        tar -C "$work/pk-$v" --owner=0 --group=0 --sort=name --mtime="@$(git -C "$root" log -1 --format=%ct "$ref")" \
          -czf "$out/$name.tar.gz" "$name"
        echo "   $out/$name.tar.gz" ;;
      zip)
        (cd "$work/pk-$v" && rm -f "$out/$name.zip" && zip -qr -X "$out/$name.zip" "$name")
        echo "   $out/$name.zip" ;;
      deb)
        pkg=rustico; [ "$v" = cpu ] || pkg="rustico-$v"
        dd="$work/deb-$v"
        rm -rf "$dd"; mkdir -p "$dd"; cp -a "$stage/." "$dd/"
        install -d "$dd/DEBIAN"
        case "$v" in
          cpu) desc="rustico, CPU only"; rec="" ;;
          cuda) desc="rustico with the NVIDIA CUDA backend"; rec="Recommends: nvidia-driver-570 | nvidia-driver, libcublas12 | nvidia-cuda-toolkit" ;;
          sycl) desc="rustico with the Intel SYCL backend (Arc / Xe2)"
                rec="Recommends: intel-opencl-icd | libze-intel-gpu1, libze1" ;;
        esac
        {
          echo "Package: $pkg"
          echo "Version: $version"
          echo "Section: science"
          echo "Priority: optional"
          echo "Architecture: $deb_arch"
          echo "Maintainer: rustico <noreply@localhost>"
          echo "Installed-Size: $size_kb"
          echo "Depends: libc6 (>= ${DEB_LIBC_MIN:-2.35}), libgcc-s1, libstdc++6"
          [ -z "$rec" ] || echo "$rec"
          others=""
          for o in rustico rustico-cuda rustico-sycl; do [ "$o" = "$pkg" ] || others="$others${others:+, }$o"; done
          echo "Conflicts: $others"
          echo "Replaces: $others"
          echo "Description: $desc"
          echo " LLM inference engine for Qwen-style MoE models in Rust (GGUF, OpenAI-compatible server)."
          echo " Variant: $v. Built from $ref ($commit)."
        } >"$dd/DEBIAN/control"
        cp "$src/LICENSE" "$dd/usr/share/doc/rustico/copyright"
        [ ! -f "$src/CHANGELOG.md" ] || gzip -9n -c "$src/CHANGELOG.md" >"$dd/usr/share/doc/rustico/changelog.gz"
        rm -f "$dd/usr/share/doc/rustico/CHANGELOG.md" "$dd/usr/share/doc/rustico/LICENSE"
        chmod -R go-w "$dd"; find "$dd" -type d -exec chmod 0755 {} +
        fakeroot dpkg-deb --root-owner-group -Zxz -b "$dd" "$out/${pkg}_${version}_${deb_arch}.deb" >/dev/null
        echo "   $out/${pkg}_${version}_${deb_arch}.deb" ;;
    esac
  done
done

(cd "$out" && sha256sum -- *.deb *.tar.gz *.zip 2>/dev/null >SHA256SUMS || true)
echo "== fatto: $(ls "$out" | wc -l) file in $out (SHA256SUMS incluso)"
