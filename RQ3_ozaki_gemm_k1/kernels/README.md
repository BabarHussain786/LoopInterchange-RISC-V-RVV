# kernels: reused GEMM kernels (unchanged copies)

Copied byte for byte from the RVV/IME GEMM study. Every file is listed with its SHA-256 in the
folder's `CHECKSUMS.sha256`; `ozbench build` verifies them before every build
(`cd <folder> && sha256sum -c CHECKSUMS.sha256`).

| Folder | Content | Used by |
|---|---|---|
| `int8_gemm_rvv_ime/` | INT8 GEMM kernels: RVV (8x4, 8x8; LMUL and unroll variants), IME native kernels, OpenMP dispatch header, benchmark adapters | `src/int8_backends/` (Ozaki-II products) |
| `rvv_fp32_fp64_gemm/` | FP32 and FP64 RVV GEMM kernels (64 variants) and packing | `src/native_fp_baselines/` (native baseline) |

Never edit these files. Changes needed for an experiment are applied to the build copy only
(`benchmarks/patches/`).
