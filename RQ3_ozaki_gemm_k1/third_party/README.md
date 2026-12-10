# third_party: external libraries

| Folder | Library | Version | Licence | Use |
|---|---|---|---|---|
| `openblas/` | OpenBLAS | 0.3.34 (tag v0.3.34) | BSD-3-Clause (`LICENSE_OpenBLAS`) | native DGEMM and SGEMM baseline; BLAS for OzBLAS |
| `ozblas/` | OzBLAS | commit a6f6198 | MIT (`LICENSE_OzBLAS`) | Ozaki scheme I baseline |

Each folder holds the source archive (`source/`, with `SHA256SUMS`) and a build script for the
RISC-V boards. Nothing is installed system-wide; no root rights are needed.

```
bash third_party/openblas/build_openblas.sh $HOME/research/libraries/openblas
bash third_party/ozblas/build_ozblas.sh $HOME/research/libraries/ozblas $HOME/research/libraries/openblas
```
