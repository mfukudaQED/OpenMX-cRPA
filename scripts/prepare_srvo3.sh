#!/usr/bin/env bash
# Prepare a new SrVO3 run directory from the shipped example.
set -Eeuo pipefail
if [[ $# != 3 || ( "$3" != light && "$3" != production ) ]]; then
  echo "Usage: bash scripts/prepare_srvo3.sh DFT_DATA19 NEW_RUN_DIR light|production" >&2
  exit 2
fi
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
DATA="$(cd -- "$1" && pwd -P)"
RUN="$(realpath -m -- "$2")"
MODE="$3"
[[ ! -e "$RUN" && ! -L "$RUN" ]]
for name in Sr10.0 V6.0 O5.0; do test -f "$DATA/PAO/$name.pao"; done
for name in Sr_PBE19 V_PBE19 O_PBE19; do test -f "$DATA/VPS/$name.vps"; done
mkdir -- "$RUN"
mkdir -p -- "$RUN/tmp" "$RUN/DFT_DATA19/PAO" "$RUN/DFT_DATA19/VPS"
for name in Sr10.0 V6.0 O5.0; do cp -- "$DATA/PAO/$name.pao" "$RUN/DFT_DATA19/PAO/"; done
for name in Sr_PBE19 V_PBE19 O_PBE19; do cp -- "$DATA/VPS/$name.vps" "$RUN/DFT_DATA19/VPS/"; done
cp -- "$ROOT/native/examples/SrVO3_t2g_reciprocal/"{SrVO3_t2g.dat,crpa.in} "$RUN/"
if [[ "$MODE" == light ]]; then
  sed -i -E 's/^(scf\.energycutoff[[:space:]]+).*/\1220.0/; s/^(scf\.Kgrid[[:space:]]+).*/\17 7 7/' "$RUN/SrVO3_t2g.dat"
  sed -i -E 's/^(CRPA\.Qgrid[[:space:]]+).*/\17 7 7/; s/^(CRPA\.Coulomb\.Cutoff\.Ry[[:space:]]+).*/\15.0/; s/^(CRPA\.Coulomb\.Fourier\.Grid[[:space:]]+).*/\124 8 16/; s/^(CRPA\.Coulomb\.Fourier\.Lmax[[:space:]]+).*/\14/; s/^(CRPA\.Qgroups[[:space:]]+).*/\11/' "$RUN/crpa.in"
fi
printf '\nCRPA.Symmetry covariant\n' >> "$RUN/crpa.in"
echo "Prepared $MODE input: $RUN"
