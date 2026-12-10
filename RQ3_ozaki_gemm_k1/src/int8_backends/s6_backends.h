/*
 * S6 (roadmap R5): the RQ2 INT8 kernels as back-ends of Ozaki Scheme II.
 *
 * The RQ2 code is used through the RQ2 benchmark adapters
 * (kernels/benchmarking/src/rvv_adapter.c and ime_adapter.c), which are
 * compiled unmodified, exactly as RQ2's benchmarking/build.py compiles them:
 * they split one INT8 GEMM into pack and execute, so packing and kernel time
 * are measured separately. Nothing under kernels/ is edited
 * (kernels/int8_gemm_rvv_ime/CHECKSUMS.sha256).
 *
 * Layout. RQ2 computes, column-major, C (M' x N') += A (M' x K, column-major)
 * x B (K x N', row-major). Scheme II calls, row-major, C (M x N) += A (M x K)
 * x B (K x N). With M' = N and N' = M the two agree:
 *   RQ2 A  (N x K, column-major) = Scheme II B (K x N, row-major)  - no copy
 *   RQ2 B  (K x M, row-major)    = transpose of Scheme II A        - one copy
 *   RQ2 C  (N x M, column-major, ld N) = Scheme II C (M x N, row-major, ldc N)
 * The transpose of A is part of the measured packing time ("layout").
 *
 * Packing: every residue plane is packed exactly once per INT8 product (the
 * products of different moduli use different residues), and A and B of one
 * product are packed once for the whole product, not per tile.
 *
 * No silent fallback: the IME back-end refuses to run (OZ2_EBACKEND in the
 * driver) unless the calling thread is on an IME core of a K1 (A60 profile,
 * VLEN 256), the same test RQ2's adapter uses. The RVV back-end requires
 * VLEN = 256 (the kernels are built for zvl256b).
 */
#ifndef S6_BACKENDS_H
#define S6_BACKENDS_H

#include "oz2.h"

typedef struct {
    double t_layout;   /* transpose of A (Scheme II -> RQ2 layout) */
    double t_alloc;    /* adapter workspace allocation (not in RQ2's timed scope) */
    double t_pack;     /* RQ2 adapter pack() */
    double t_kernel;   /* RQ2 kernel time (inside execute) */
    double t_output;   /* IME output scatter (inside execute) */
    double t_boundary; /* IME scalar edges (inside execute) */
    double t_execute;  /* whole execute() */
    long calls;
} s6_times;

/* Context of one back-end; one per thread (not thread-safe). */
typedef struct {
    int kind;          /* 0 RVV, 1 IME */
    s6_times times;
    int8_t *at;        /* transposed A */
    size_t at_cap;
    int32_t *ctmp;     /* only if ldc != N */
    size_t ctmp_cap;
    int last_error;    /* 0, or the reason of the last refusal (S6_E*) */
    int a_transposed;  /* 1: A arrives as A^T (K x M), already in the RQ2 layout;
                          no transpose copy is made (t_layout stays 0) */
} s6_ctx;

enum { S6_OK = 0, S6_EALPHA = -1, S6_EUNSUPPORTED = -2, S6_ENOMEM = -3, S6_EKERNEL = -4,
       S6_ESIZE = -5 };

/* oz2_igemm_fn implementations (ctx = s6_ctx *). */
int s6_igemm_rvv(long M, long N, long K, int32_t alpha, const int8_t *A, const int8_t *B,
                 int32_t *C, long ldc, void *ctx);
int s6_igemm_ime(long M, long N, long K, int32_t alpha, const int8_t *A, const int8_t *B,
                 int32_t *C, long ldc, void *ctx);

/* 1 if the back-end can run on the calling thread now. */
int s6_rvv_supported(void);
int s6_ime_supported(void);

/* Builds an oz2_backend; s6_ctx_free releases the buffers. s6_backend takes
 * A row-major (one transpose copy per product, as before); s6_backend_layout
 * with a_transposed = 1 takes A as A^T (the driver then writes the residues
 * of A transposed, once per GEMM). The INT32 results are the same. */
oz2_backend s6_backend(s6_ctx *ctx, int kind);
oz2_backend s6_backend_layout(s6_ctx *ctx, int kind, int a_transposed);
void s6_ctx_free(s6_ctx *ctx);

/* Names of the RQ2 kernels compiled into this binary (from the build). */
const char *s6_rvv_kernel_name(void);
const char *s6_ime_kernel_name(void);

#endif
