# OpenBLAS 0.3.34

Native BLAS baseline. Built with `TARGET=RISCV64_ZVL256B` (RVV 1.0, VLEN 256) for the K1 and the K3
X100 cores. `build_openblas.sh [prefix]` checks the archive, builds and installs (default
`$HOME/research/libraries/openblas`). Source: github.com/OpenMathLib/OpenBLAS, tag v0.3.34 (commit e016600).

Note: the K3 run of 1 Dec 2026 used a development build (0.3.34.dev) installed in `$HOME/opt/openblas`.
