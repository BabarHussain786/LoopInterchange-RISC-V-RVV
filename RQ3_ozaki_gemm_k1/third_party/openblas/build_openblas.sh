#!/bin/bash
# Builds OpenBLAS 0.3.34 for RISC-V RVV with VLEN 256 (K1 and K3 X100 cores),
# or on a PC (x86) for the OzBLAS accuracy rows of exp02,
# from the source archive in source/, and installs it to a prefix.
# Usage: build_openblas.sh [prefix]          (default: $HOME/research/libraries/openblas)
# Takes about 30 to 60 minutes on the boards. No root rights needed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PREFIX="${1:-$HOME/research/libraries/openblas}"
if [ -f "$PREFIX/include/cblas.h" ] && ls "$PREFIX"/lib/libopenblas.so* >/dev/null 2>&1; then
    echo "OpenBLAS already installed in $PREFIX"; exit 0; fi
( cd "$HERE/source" && sha256sum -c SHA256SUMS )
B="$HOME/openblas_build_0.3.34"
rm -rf "$B"; mkdir -p "$B"
tar xzf "$HERE/source/OpenBLAS-0.3.34.tar.gz" -C "$B"
cd "$B/OpenBLAS-0.3.34"
if [ "$(uname -m)" = riscv64 ]; then
    make -j"$(nproc)" TARGET=RISCV64_ZVL256B > "$B/build.log" 2>&1 || { tail -20 "$B/build.log"; exit 1; }
else   # PC (revision 2026-12-07): only for the OzBLAS accuracy rows (exp02); BLAS only, CPU detected
    make -j"$(nproc)" NO_LAPACK=1 NOFORTRAN=1 NO_CBLAS=0 USE_OPENMP=1 > "$B/build.log" 2>&1 || { tail -20 "$B/build.log"; exit 1; }
fi
make PREFIX="$PREFIX" install >> "$B/build.log" 2>&1
ls "$PREFIX/lib" && echo "OpenBLAS installed in $PREFIX (log: $B/build.log)"
