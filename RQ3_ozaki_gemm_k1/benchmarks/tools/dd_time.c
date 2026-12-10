/*
 * dd_time: timing of a double-double GEMM baseline for exp08 (revision 2026-12).
 * C = A B with FP64 inputs and a double-double (hi, lo) result, the arithmetic
 * of the QD library (Hida, Li, Bailey): each product exactly by TwoProd (one
 * FMA), accumulated by the accurate double-double addition (two TwoSum, QD
 * "ieee_add"). Plain loops (i, p, j), OpenMP over rows of C, no blocking for
 * the registers: a simple reference point, as MPLAPACK's Rgemm_dd is.
 * This is our implementation of that arithmetic, not MPLAPACK itself.
 *
 * Each entry is summed in the order p = 0, 1, ..., k-1, so the result does not
 * depend on the number of threads (checked by --verify).
 *
 * Inputs: uniform in [-1, 1), fixed seed (as blas_time). 16 entries of every
 * timed run are checked against a binary128 dot product (_Float128):
 * |hi + lo - c| <= 2 k 2^-104 sum |a b|. --verify N checks all N x N entries
 * once, for 1 and for the requested threads, and exits.
 *
 * Usage: dd_time --sizes 256,512 [--threads T] [--warmup 3] [--reps 10]
 *                --out file.csv [--tag text] | --verify N [--threads T]
 * Build: cc -std=c11 -O2 -ffp-contract=off -fopenmp dd_time.c -lm
 *        (-ffp-contract=off: the FMA is only where TwoProd asks for it)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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

/* C (hi, lo) = A B; A m x k, B k x n, C m x n, all row-major */
static void dd_gemm(int m, int n, int k, const double *A, const double *B, double *Ch, double *Cl, int threads)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#else
    (void)threads;
#endif
    for (int i = 0; i < m; i++) {
        double *h = Ch + (size_t)i * n, *l = Cl + (size_t)i * n;
        for (int j = 0; j < n; j++) h[j] = l[j] = 0.0;
        for (int p = 0; p < k; p++) {
            const double a = A[(size_t)i * k + p];
            const double *b = B + (size_t)p * n;
            for (int j = 0; j < n; j++) {
                /* TwoProd: a b = ph + pl exactly */
                const double ph = a * b[j];
                const double pl = fma(a, b[j], -ph);
                /* accurate dd addition (h, l) + (ph, pl): two TwoSum */
                const double s1 = h[j] + ph, v1 = s1 - h[j];
                const double e1 = (h[j] - (s1 - v1)) + (ph - v1);
                const double s2 = l[j] + pl, v2 = s2 - l[j];
                const double e2 = (l[j] - (s2 - v2)) + (pl - v2);
                double c = e1 + s2;
                double hh = s1 + c;
                double ll = c - (hh - s1);   /* FastTwoSum */
                c = ll + e2;
                h[j] = hh + c;
                l[j] = c - (h[j] - hh);      /* FastTwoSum */
            }
        }
    }
}

/* |hi + lo - c| <= 2 k 2^-104 sum|ab| against a binary128 dot product */
static int check_entry(int n, int k, const double *A, const double *B, const double *Ch, const double *Cl,
                       int i, int j)
{
    _Float128 ref = 0, absr = 0;
    for (int p = 0; p < k; p++) {
        const _Float128 x = (_Float128)A[(size_t)i * k + p] * (_Float128)B[(size_t)p * n + j];
        ref += x;
        absr += x < 0 ? -x : x;
    }
    _Float128 d = ((_Float128)Ch[(size_t)i * n + j] + (_Float128)Cl[(size_t)i * n + j]) - ref;
    if (d < 0) d = -d;
    const _Float128 bound = (_Float128)(2.0 * k) * (_Float128)0x1.0p-104 * absr;
    return d <= bound;
}

static int verify(int n, int threads)
{
    const size_t nn = (size_t)n * (size_t)n;
    double *A = malloc(nn * 8), *B = malloc(nn * 8);
    double *H1 = malloc(nn * 8), *L1 = malloc(nn * 8), *H2 = malloc(nn * 8), *L2 = malloc(nn * 8);
    if (!A || !B || !H1 || !L1 || !H2 || !L2) return 4;
    for (size_t i = 0; i < nn; i++) { A[i] = urand(); B[i] = urand(); }
    dd_gemm(n, n, n, A, B, H1, L1, 1);
    dd_gemm(n, n, n, A, B, H2, L2, threads);
    const int same = !memcmp(H1, H2, nn * 8) && !memcmp(L1, L2, nn * 8);
    long bad = 0, notdd = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            bad += !check_entry(n, n, A, B, H1, L1, i, j);
            const double h = H1[(size_t)i * n + j], l = L1[(size_t)i * n + j];
            notdd += h + l != h;   /* normalised: |lo| <= ulp(hi)/2 */
        }
    printf("%s dd_time verify n=%d: %ld of %zu entries outside 2k 2^-104 sum|ab|; %ld not normalised; "
           "threads %d bit-identical to 1: %s\n",
           bad || notdd || !same ? "FAIL" : "PASS", n, bad, nn, notdd, threads, same ? "yes" : "no");
    free(A); free(B); free(H1); free(L1); free(H2); free(L2);
    return bad || notdd || !same;
}

int main(int argc, char **argv)
{
    const char *out = NULL, *tag = "";
    char sizes_s[256] = "256";
    int warm = 3, reps = 10, threads = 1, vn = 0;
    for (int a = 1; a < argc; a++) {
        const char *o = argv[a], *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (x && !strcmp(o, "--sizes")) { snprintf(sizes_s, sizeof sizes_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--threads")) { threads = atoi(x); a++; }
        else if (x && !strcmp(o, "--warmup")) { warm = atoi(x); a++; }
        else if (x && !strcmp(o, "--reps")) { reps = atoi(x); a++; }
        else if (x && !strcmp(o, "--out")) { out = x; a++; }
        else if (x && !strcmp(o, "--tag")) { tag = x; a++; }
        else if (x && !strcmp(o, "--verify")) { vn = atoi(x); a++; }
        else { fprintf(stderr, "unknown option %s\n", o); return 2; }
    }
    if (threads < 1) threads = 1;
    if (vn > 0) return verify(vn, threads);
    FILE *f = out ? fopen(out, "w") : stdout;
    if (!f) { perror(out); return 2; }
    fprintf(f, "library,prec,tag,threads,m,n,k,run,t_total_s,gflops,checked,status\n");
    int failures = 0;
    char *d = strdup(sizes_s);
    for (char *t = strtok(d, ","); t; t = strtok(NULL, ",")) {
        const int n = atoi(t);
        const size_t nn = (size_t)n * (size_t)n;
        double *A = malloc(nn * 8), *B = malloc(nn * 8), *H = malloc(nn * 8), *L = malloc(nn * 8);
        if (!A || !B || !H || !L) { fprintf(stderr, "out of memory at n = %d\n", n); return 4; }
        rng = 88172645463325252ull;
        for (size_t i = 0; i < nn; i++) { A[i] = urand(); B[i] = urand(); }
        for (int r = -warm; r < reps; r++) {
            const double t0 = now();
            dd_gemm(n, n, n, A, B, H, L, threads);
            const double dt = now() - t0;
            int bad = 0;
            uint64_t s = 99991ull + (uint64_t)n;
            for (int q = 0; q < 16; q++) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                const int i = (int)(s % (uint64_t)n), j = (int)((s >> 20) % (uint64_t)n);
                if (!check_entry(n, n, A, B, H, L, i, j)) bad = 1;
            }
            if (r < 0) continue;
            failures += bad;
            /* gflops: 2 n^3 / t, the FP64-GEMM convention (not the dd flop count) */
            fprintf(f, "ddgemm_qd,dd,%s,%d,%d,%d,%d,%d,%.17g,%.17g,16,%s\n", tag, threads, n, n, n, r,
                    dt, 2.0 * n * (double)n * n / dt / 1e9, bad ? "mismatch" : "ok");
            fflush(f);
        }
        free(A); free(B); free(H); free(L);
    }
    free(d);
    if (out) fclose(f);
    return failures ? 1 : 0;
}
