# OzBLAS (commit a6f6198)

Ozaki scheme I on the CPU, used as the prior-implementation baseline. Source:
github.com/mukunoki/ozblas. `build_ozblas.sh <dir> <openblas dir>` unpacks the archive and builds it
for RISC-V with these changes (build copy only): no CUDA, no MPLAPACK, no quad precision, no
sparse/CG parts, `CPU_ARCH=ARM` (maps `__float128` to `long double`), x86 intrinsics hidden
(`riscv_build_fix.py`). Test programs used: `testing_ozblas_dgemm` (FP64 slices) and
`testing_ozblas_dsgemm` (FP32 slices).
