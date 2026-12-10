/*
 * S6 back-ends: see s6_backends.h. This file is the only new code between
 * Scheme II and the unmodified RQ2 adapters.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "s6_backends.h"

#include "bench.h"   /* kernels/benchmarking/src/bench.h */

#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef S6_RVV_KERNEL_NAME
#define S6_RVV_KERNEL_NAME "unknown"
#endif
#ifndef S6_IME_KERNEL_NAME
#define S6_IME_KERNEL_NAME "unknown"
#endif

/* The two helpers the RQ2 adapters need, with the semantics of RQ2's
 * benchmarking/src/bench.c (bench.c itself contains RQ2's main program). */
double bench_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

void *bench_alloc(size_t n, size_t size)
{
    if (size && n > SIZE_MAX / size)
        return NULL;
    return calloc(n ? n : 1, size);
}

const char *s6_rvv_kernel_name(void) { return S6_RVV_KERNEL_NAME; }
const char *s6_ime_kernel_name(void) { return S6_IME_KERNEL_NAME; }

int s6_rvv_supported(void) { return rvv_backend.supported(); }
int s6_ime_supported(void) { return ime_backend.supported(); }

static int run(s6_ctx *x, const BenchBackend *be, long M, long N, long K, int32_t alpha,
               const int8_t *A, const int8_t *B, int32_t *C, long ldc)
{
    if (alpha != 1)                 /* the RQ2 adapters compute C += A B */
        return x->last_error = S6_EALPHA;
    if (M < 1 || N < 1 || K < 1 || ldc < N)
        return x->last_error = S6_ESIZE;
    if (!be->supported())
        return x->last_error = S6_EUNSUPPORTED;
    if ((size_t)M > SIZE_MAX / (size_t)K || (size_t)M > SIZE_MAX / (size_t)N / sizeof(int32_t))
        return x->last_error = S6_ESIZE;

    /* layout: At = A^T (K x M, row-major); given directly if a_transposed */
    double t0 = bench_now();
    const int8_t *at = A;
    if (!x->a_transposed) {
        const size_t mk = (size_t)M * (size_t)K;
        if (x->at_cap < mk) {
            free(x->at);
            x->at = malloc(mk);
            x->at_cap = x->at ? mk : 0;
            if (!x->at)
                return x->last_error = S6_ENOMEM;
        }
        for (long i = 0; i < M; i++)
            for (long p = 0; p < K; p++)
                x->at[(size_t)p * M + i] = A[(size_t)i * K + p];
        at = x->at;
    }
    int32_t *c = C;
    const size_t mn = (size_t)M * (size_t)N;
    if (ldc != N) {                 /* RQ2 needs a dense column-major C */
        if (x->ctmp_cap < mn) {
            free(x->ctmp);
            x->ctmp = malloc(mn * sizeof(int32_t));
            x->ctmp_cap = x->ctmp ? mn : 0;
            if (!x->ctmp)
                return x->last_error = S6_ENOMEM;
        }
        c = x->ctmp;
        for (long i = 0; i < M; i++)
            memcpy(c + (size_t)i * N, C + (size_t)i * ldc, sizeof(int32_t) * (size_t)N);
    }
    double t1 = bench_now();
    x->times.t_layout += t1 - t0;

    /* RQ2 tile: M' = N, N' = M, whole matrix as one strip (n0 = 0) */
    BenchTile t;
    memset(&t, 0, sizeof t);
    t.m = N;
    t.n = M;
    t.k = K;
    t.full_n = M;
    t.n0 = 0;
    t.a = B;
    t.b = at;
    t.c = c;
    int rc = be->allocate(&t);
    double t2 = bench_now();
    x->times.t_alloc += t2 - t1;
    if (rc) {
        be->release(&t);
        return x->last_error = S6_ENOMEM;
    }
    rc = be->pack(&t);
    double t3 = bench_now();
    x->times.t_pack += t3 - t2;
    BenchPhases ph = {0, 0, 0, 0};
    if (rc == 0)
        rc = be->execute(&t, &ph, 1);
    double t4 = bench_now();
    be->release(&t);
    x->times.t_execute += t4 - t3;
    x->times.t_kernel += ph.kernel;
    x->times.t_output += ph.output;
    x->times.t_boundary += ph.boundary;
    x->times.calls++;
    if (rc != 0)
        return x->last_error = S6_EKERNEL;
    if (c != C)
        for (long i = 0; i < M; i++)
            memcpy(C + (size_t)i * ldc, c + (size_t)i * N, sizeof(int32_t) * (size_t)N);
    x->last_error = S6_OK;
    return 0;
}

int s6_igemm_rvv(long M, long N, long K, int32_t alpha, const int8_t *A, const int8_t *B,
                 int32_t *C, long ldc, void *ctx)
{
    return run((s6_ctx *)ctx, &rvv_backend, M, N, K, alpha, A, B, C, ldc);
}

int s6_igemm_ime(long M, long N, long K, int32_t alpha, const int8_t *A, const int8_t *B,
                 int32_t *C, long ldc, void *ctx)
{
    return run((s6_ctx *)ctx, &ime_backend, M, N, K, alpha, A, B, C, ldc);
}

oz2_backend s6_backend_layout(s6_ctx *ctx, int kind, int a_transposed)
{
    memset(ctx, 0, sizeof *ctx);
    ctx->kind = kind;
    ctx->a_transposed = a_transposed != 0;
    oz2_backend b;
    memset(&b, 0, sizeof b);
    b.name = kind == 0 ? "rq2_rvv" : "rq2_ime";
    b.fn = kind == 0 ? s6_igemm_rvv : s6_igemm_ime;
    b.ctx = ctx;
    b.batch = NULL;
    b.a_transposed = ctx->a_transposed;
    return b;
}

oz2_backend s6_backend(s6_ctx *ctx, int kind)
{
    return s6_backend_layout(ctx, kind, 0);
}

void s6_ctx_free(s6_ctx *ctx)
{
    free(ctx->at);
    free(ctx->ctmp);
    ctx->at = NULL;
    ctx->ctmp = NULL;
    ctx->at_cap = ctx->ctmp_cap = 0;
}
