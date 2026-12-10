/*
 * blas_time: timing of the native BLAS GEMM (OpenBLAS cblas_dgemm / cblas_sgemm),
 * C = A B, row-major, square sizes. For exp01 and exp08 (native baselines).
 * Threads come from OPENBLAS_NUM_THREADS (set by the experiment script; the
 * script also pins the process with taskset). Inputs: uniform in [-1, 1),
 * fixed seed. 16 entries are checked against a long-double dot product.
 * One CSV row per timed run; warm-up runs are not written.
 *
 * Usage: blas_time --prec d|s --sizes 256,512 [--warmup 3] [--reps 10]
 *                  --out file.csv [--tag text]
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cblas.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static uint64_t rng = 88172645463325252ull;
static double urand(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (double)(rng >> 11) * 0x1.0p-53 * 2.0 - 1.0;
}

int main(int argc, char **argv)
{
    const char *out = NULL, *tag = "";
    char sizes_s[256] = "256", prec = 'd';
    int warm = 3, reps = 10;
    for (int a = 1; a < argc; a++) {
        const char *o = argv[a], *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (x && !strcmp(o, "--prec")) { prec = x[0]; a++; }
        else if (x && !strcmp(o, "--sizes")) { snprintf(sizes_s, sizeof sizes_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--warmup")) { warm = atoi(x); a++; }
        else if (x && !strcmp(o, "--reps")) { reps = atoi(x); a++; }
        else if (x && !strcmp(o, "--out")) { out = x; a++; }
        else if (x && !strcmp(o, "--tag")) { tag = x; a++; }
        else { fprintf(stderr, "unknown option %s\n", o); return 2; }
    }
    if (prec != 'd' && prec != 's') { fprintf(stderr, "--prec d|s\n"); return 2; }
    FILE *f = out ? fopen(out, "w") : stdout;
    if (!f) { perror(out); return 2; }
    const char *thr = getenv("OPENBLAS_NUM_THREADS");
    fprintf(f, "library,prec,tag,threads,m,n,k,run,t_total_s,gflops,checked,status\n");
    int failures = 0;
    char *d = strdup(sizes_s);
    for (char *t = strtok(d, ","); t; t = strtok(NULL, ",")) {
        const int n = atoi(t);
        const size_t nn = (size_t)n * (size_t)n, es = prec == 'd' ? sizeof(double) : sizeof(float);
        void *A = malloc(nn * es), *B = malloc(nn * es), *C = malloc(nn * es);
        if (!A || !B || !C) { fprintf(stderr, "out of memory at n = %d\n", n); return 4; }
        for (size_t i = 0; i < nn; i++) {
            const double a = urand(), b = urand();
            if (prec == 'd') { ((double *)A)[i] = a; ((double *)B)[i] = b; }
            else { ((float *)A)[i] = (float)a; ((float *)B)[i] = (float)b; }
        }
        for (int r = -warm; r < reps; r++) {
            const double t0 = now();
            if (prec == 'd')
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A, n, B, n, 0.0, C, n);
            else
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
            const double dt = now() - t0;
            int bad = 0;
            uint64_t s = 99991ull + (uint64_t)n;
            for (int q = 0; q < 16; q++) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                const int i = (int)(s % (uint64_t)n), j = (int)((s >> 20) % (uint64_t)n);
                long double ref = 0, absr = 0;
                for (int p = 0; p < n; p++) {
                    const long double x = prec == 'd' ? ((double *)A)[(size_t)i * n + p] : ((float *)A)[(size_t)i * n + p];
                    const long double y = prec == 'd' ? ((double *)B)[(size_t)p * n + j] : ((float *)B)[(size_t)p * n + j];
                    ref += x * y; absr += fabsl(x * y);
                }
                const long double c = prec == 'd' ? ((double *)C)[(size_t)i * n + j] : ((float *)C)[(size_t)i * n + j];
                const long double u = prec == 'd' ? 0x1.0p-53L : 0x1.0p-24L;
                if (fabsl(c - ref) > 2.0L * (long double)n * u * absr + 1e-300L) bad = 1;   /* gamma_n bound */
            }
            if (r < 0) continue;
            failures += bad;
            fprintf(f, "openblas,%c,%s,%s,%d,%d,%d,%d,%.17g,%.17g,16,%s\n", prec, tag, thr ? thr : "", n, n, n, r,
                    dt, 2.0 * n * (double)n * n / dt / 1e9, bad ? "mismatch" : "ok");
            fflush(f);
        }
        free(A); free(B); free(C);
    }
    free(d);
    if (out) fclose(f);
    return failures ? 1 : 0;
}
