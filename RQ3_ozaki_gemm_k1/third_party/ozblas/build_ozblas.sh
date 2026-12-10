#!/bin/bash
# Builds OzBLAS (Ozaki scheme I on the CPU; MIT licence) at commit a6f6198
# against OpenBLAS on a RISC-V board, from the source archive in source/.
# RISC-V changes (applied to the build copy only): no CUDA, no MPLAPACK, no
# quad precision, no sparse/CG parts, CPU_ARCH=ARM (long double for __float128),
# x86 intrinsics hidden (riscv_build_fix.py).
# Usage: build_ozblas.sh <OZBLAS_DIR> <OPENBLAS_DIR>
set -euo pipefail
DST="$1"; OB="$2"; HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$DST/testing/testing_ozblas_dgemm" ] && [ -x "$DST/testing/testing_ozblas_dsgemm" ]; then
    echo "OzBLAS already built in $DST"; exit 0; fi
[ -f "$OB/include/cblas.h" ] || { echo "OpenBLAS not found in $OB (third_party/openblas/build_openblas.sh)"; exit 1; }
( cd "$HERE/source" && sha256sum -c SHA256SUMS )
mkdir -p "$DST"
tar xzf "$HERE/source/ozblas-a6f6198.tar.gz" -C "$DST" --strip-components=1
cd "$DST"
echo "OzBLAS commit: a6f6198"
sed -i -e 's/^CPU_ARCH *=.*/CPU_ARCH = ARM/' -e 's/^LINKAGE *=.*/LINKAGE = dynamic/' \
  -e "s|^LIB_PATH.*|LIB_PATH = $OB/lib|" -e "s|^INC_PATH.*|INC_PATH = $OB/include|" \
  -e 's/^CUDA *=.*/CUDA = no/' -e 's/^MPLAPACK *=.*/MPLAPACK = no/' \
  -e 's/^PREC_Q_D *=.*/PREC_Q_D = no/' -e 's/^PREC_Q_S *=.*/PREC_Q_S = no/' \
  -e 's/^PREC_D_H *=.*/PREC_D_H = no/' -e 's/^PREC_S_H *=.*/PREC_S_H = no/' \
  -e 's/^CSRMV *=.*/CSRMV = no/' -e 's/^CG *=.*/CG = no/' make.inc
sed -i 's/-lquadmath//g' testing/Makefile src/cpu/Makefile
sed -i 's|^#define MKL_CSR|//#define MKL_CSR|' src/cpu/ozblas_blas_wrapper.cpp
python3 "$HERE/riscv_build_fix.py" .
make -j"$(nproc)" > build.log 2>&1 || { grep -m 10 error build.log; exit 1; }
ls testing/testing_ozblas_dgemm testing/testing_ozblas_dsgemm
