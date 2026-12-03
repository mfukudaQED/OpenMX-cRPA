#!/usr/bin/env bash
# Build the integrated CPU executable in a new isolated directory.
set -Eeuo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: bash scripts/build.sh OPENMX_SOURCE NEW_BUILD_ROOT" >&2
  exit 2
fi
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
UPSTREAM="$(cd -- "$1" && pwd -P)"
BUILD="$(realpath -m -- "$2")"
[[ -f "$UPSTREAM/makefile" && -f "$UPSTREAM/Band_DFT_Col_CWF.c" ]]
[[ ! -e "$BUILD" && ! -L "$BUILD" ]]
case "$BUILD/" in "$UPSTREAM/"*) echo "Build must be outside upstream source" >&2; exit 2;; esac
case "$UPSTREAM/" in "$BUILD/"*) echo "Upstream must be outside build" >&2; exit 2;; esac
: "${MKLROOT:?Activate the compatible Intel MKL environment first}"
command -v mpiicc mpiifort python3 make ldd
mkdir -- "$BUILD"
mkdir -p -- "$BUILD/tmp" "$BUILD/native/openmx-derived" "$BUILD/native/src" "$BUILD/native/include"
export TMPDIR="$BUILD/tmp" TMP="$BUILD/tmp" TEMP="$BUILD/tmp"
cp -- "$ROOT/native/openmx-derived/prepare_openmx.py" "$BUILD/native/openmx-derived/"
cp -- "$ROOT/native/src/"CRPA_*.c "$BUILD/native/src/"
cp -- "$ROOT/native/include/"CRPA_*.h "$BUILD/native/include/"
python3 -B "$BUILD/native/openmx-derived/prepare_openmx.py" "$UPSTREAM"
SOURCE="$BUILD/native/openmx-derived/source"
python3 -B "$ROOT/native/scripts/patch_openmx_covariant.py" "$SOURCE/Band_DFT_Col_CWF.c"
python3 -B "$ROOT/native/scripts/patch_openmx_covariant_makefile.py" "$SOURCE/makefile"
LIB="-L$MKLROOT/lib/intel64 -lmkl_scalapack_lp64 -lmkl_blacs_intelmpi_lp64 -qmkl=parallel -lifcore -lpthread -lm -ldl"
make -C "$SOURCE" -j1 "LIB=$LIB" openmx > "$BUILD/build.log" 2>&1 || { tail -n 80 "$BUILD/build.log"; exit 1; }
test -x "$SOURCE/openmx"
ldd "$SOURCE/openmx" > "$BUILD/ldd.log"
if grep -q 'not found' "$BUILD/ldd.log"; then
  cat "$BUILD/ldd.log" >&2
  exit 1
fi
echo "Build completed: $SOURCE/openmx"
