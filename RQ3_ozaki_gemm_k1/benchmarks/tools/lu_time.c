/*
 * exp10 application (revision 2026-12-07): FP64 LU with partial pivoting whose
 * trailing update uses Ozaki-II, and the solve of A x = b.
 *
 * Right-looking blocked LU, row-major, block size --nb. Per block column:
 *   panel   unblocked LU with partial pivoting of the nb columns (whole rows swapped)
 *   trsm    U12 = L11^-1 A12 (unit lower triangular solve)
 *   update  A22 -= L21 U12, the only part that differs between the methods:
 *           --update oz2   L21 and U12 copied to contiguous blocks, P = L21 U12 with
 *                          Ozaki-II (oz2_gemm_stages, --moduli, any back-end and engine
 *                          mix of oz2_time), then A22 -= P
 *           --update blas  cblas_dgemm(-1, L21, U12, 1, A22) of OpenBLAS (built with
 *                          -DLU_WITH_CBLAS)
 *           --update loop  plain C, k-ascending dot products (small sizes, checks)
 * The panel, trsm and solve are the same plain FP64 code for every method; built with
 * -ffp-contract=off, so with --update oz2 the factors are the same bits on every
 * machine and in every engine mix (column digest).
 *
 * Input: A from the input classes (oz_generate, first matrix), x_true uniform in
 * [-1, 1) (seed), b = A x_true rounded from an exact (double-double) product.
 * Errors of the computed x: backward = ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf)
 * (residual in double-double), forward = ||x - x_true||_inf / ||x_true||_inf.
 *
 * One CSV row per run (warm-up runs not written). gflops = (2/3) n^3 / t_total.
 * Usage: lu_time [--update oz2|blas|loop] [--sizes 1024,2048] [--nb 256] [--moduli 15]
 *        [--class uniform] [--seed 1] [--warmup 3] [--reps 10] [--out f.csv]
 *        [--backend ref|rvv|ime|hetero] [--stages scalar|rvv|rvv_v1] [--cpu C] [--panel R]
 *        [hetero options of oz2_time: --ime-workers --rvv-workers --dynamic --ime-share
 *         --stage-threads --a-layout --ime-as-rvv]
 */
#define _GNU_SOURCE
#include "s9_select.h"
#include "inputs.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef LU_WITH_CBLAS
#include <cblas.h>
#endif

typedef struct {
    double t_panel, t_trsm, t_update, t_copy;
} lu_times;

/* the update methods: P += or A22 -= */
enum { UPD_OZ2, UPD_BLAS, UPD_LOOP };

static void swap_rows(double *A, int n, int i, int j)
{
    if (i == j) return;
    double *a = A + (size_t)i * n, *b = A + (size_t)j * n;
    for (int c = 0; c < n; c++) { const double t = a[c]; a[c] = b[c]; b[c] = t; }
}

/* returns 0, 1 if a pivot is zero, or an OZ2 error code (< 0) */
static int lu_factor(double *A, int n, int nb, int *ipiv, int upd, int nmod, const oz2_options *o,
                     const oz2_stages *stages, double *Lb, double *Ub, double *P, lu_times *t)
{
    for (int k0 = 0; k0 < n; k0 += nb) {
        const int kb = k0 + nb <= n ? nb : n - k0, k1 = k0 + kb, m2 = n - k1;
        double t0 = oz_now();
        for (int j = k0; j < k1; j++) {
            int p = j;
            double best = fabs(A[(size_t)j * n + j]);
            for (int i = j + 1; i < n; i++)
                if (fabs(A[(size_t)i * n + j]) > best) { best = fabs(A[(size_t)i * n + j]); p = i; }
            ipiv[j] = p;
            swap_rows(A, n, j, p);
            const double d = A[(size_t)j * n + j];
            if (d == 0.0) return 1;
            const double *rj = A + (size_t)j * n;
            for (int i = j + 1; i < n; i++) {
                double *ri = A + (size_t)i * n;
                const double l = ri[j] / d;
                ri[j] = l;
                for (int c = j + 1; c < k1; c++) ri[c] -= l * rj[c];
            }
        }
        double t1 = oz_now();
        t->t_panel += t1 - t0;
        if (m2 == 0) break;
        for (int j = k0; j < k1; j++) {           /* U12 = L11^-1 A12 */
            const double *rj = A + (size_t)j * n;
            for (int i = j + 1; i < k1; i++) {
                double *ri = A + (size_t)i * n;
                const double l = ri[j];
                for (int c = k1; c < n; c++) ri[c] -= l * rj[c];
            }
        }
        t0 = oz_now();
        t->t_trsm += t0 - t1;
        if (upd == UPD_BLAS) {
#ifdef LU_WITH_CBLAS
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m2, m2, kb, -1.0, A + (size_t)k1 * n + k0, n,
                        A + (size_t)k0 * n + k1, n, 1.0, A + (size_t)k1 * n + k1, n);
#else
            return OZ2_EINVAL;
#endif
            t->t_update += oz_now() - t0;
            continue;
        }
        for (int i = 0; i < m2; i++)
            memcpy(Lb + (size_t)i * kb, A + (size_t)(k1 + i) * n + k0, sizeof(double) * (size_t)kb);
        for (int p = 0; p < kb; p++)
            memcpy(Ub + (size_t)p * m2, A + (size_t)(k0 + p) * n + k1, sizeof(double) * (size_t)m2);
        t1 = oz_now();
        t->t_copy += t1 - t0;
        if (upd == UPD_OZ2) {
            oz2_stats st;
            const int rc = oz2_gemm_stages(m2, m2, kb, Lb, Ub, P, nmod, o, &st, NULL, NULL, stages);
            if (rc != OZ2_OK) return rc;
        } else {
            for (int i = 0; i < m2; i++)
                for (int j = 0; j < m2; j++) {
                    double s = 0;
                    for (int p = 0; p < kb; p++) s += Lb[(size_t)i * kb + p] * Ub[(size_t)p * m2 + j];
                    P[(size_t)i * m2 + j] = s;
                }
        }
        t0 = oz_now();
        t->t_update += t0 - t1;
        for (int i = 0; i < m2; i++) {
            double *ri = A + (size_t)(k1 + i) * n + k1;
            const double *pi = P + (size_t)i * m2;
            for (int j = 0; j < m2; j++) ri[j] -= pi[j];
        }
        t->t_copy += oz_now() - t0;
    }
    return 0;
}

static void lu_solve(const double *LU, int n, const int *ipiv, double *x)
{
    for (int j = 0; j < n; j++)
        if (ipiv[j] != j) { const double t = x[j]; x[j] = x[ipiv[j]]; x[ipiv[j]] = t; }
    for (int i = 0; i < n; i++) {
        double s = x[i];
        for (int p = 0; p < i; p++) s -= LU[(size_t)i * n + p] * x[p];
        x[i] = s;
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = x[i];
        for (int p = i + 1; p < n; p++) s -= LU[(size_t)i * n + p] * x[p];
        x[i] = s / LU[(size_t)i * n + i];
    }
}

/* double-double sum of a_i x_i - c: hi + lo (TwoProd with fma, TwoSum) */
static double dd_dot_minus(const double *a, const double *x, int n, double c)
{
    double hi = -c, lo = 0;
    for (int p = 0; p < n; p++) {
        const double ph = a[p] * x[p], pl = fma(a[p], x[p], -ph);
        const double s = hi + ph, bb = s - hi, e = (hi - (s - bb)) + (ph - bb);
        hi = s;
        lo += e + pl;
    }
    return hi + lo;
}

static uint64_t fnv(uint64_t h, const void *p, size_t len)
{
    const unsigned char *b = p;
    for (size_t i = 0; i < len; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static int parse_list(const char *s, long *out, int max)
{
    int n = 0;
    char *d = strdup(s);
    for (char *t = strtok(d, ","); t && n < max; t = strtok(NULL, ","))
        out[n++] = atol(t);
    free(d);
    return n;
}

int main(int argc, char **argv)
{
    const char *update = "oz2", *sizes_s = "256", *cls_s = "uniform", *out = NULL;
    const char *backend = "ref", *stages = "scalar";
    int nb = 256, nmod = 15, warm = 3, reps = 10, cpu = -1;
    long seed = 1, panel = 0;
    s9_hopt ho = S9_HOPT_DEFAULT;
    for (int a = 1; a < argc; a++) {
        const char *o = argv[a], *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (s9_parse_hopt(&ho, argc, argv, &a)) continue;
        if (x && !strcmp(o, "--update")) { update = x; a++; }
        else if (x && !strcmp(o, "--sizes")) { sizes_s = x; a++; }
        else if (x && !strcmp(o, "--nb")) { nb = atoi(x); a++; }
        else if (x && !strcmp(o, "--moduli")) { nmod = atoi(x); a++; }
        else if (x && !strcmp(o, "--class")) { cls_s = x; a++; }
        else if (x && !strcmp(o, "--seed")) { seed = atol(x); a++; }
        else if (x && !strcmp(o, "--warmup")) { warm = atoi(x); a++; }
        else if (x && !strcmp(o, "--reps")) { reps = atoi(x); a++; }
        else if (x && !strcmp(o, "--out")) { out = x; a++; }
        else if (x && !strcmp(o, "--backend")) { backend = x; a++; }
        else if (x && !strcmp(o, "--stages")) { stages = x; a++; }
        else if (x && !strcmp(o, "--cpu")) { cpu = atoi(x); a++; }
        else if (x && !strcmp(o, "--panel")) { panel = atol(x); a++; }
        else { fprintf(stderr, "unknown option %s (see the comment at the top of lu_time.c)\n", o); return 2; }
    }
    const int upd = !strcmp(update, "oz2") ? UPD_OZ2 : !strcmp(update, "blas") ? UPD_BLAS
                  : !strcmp(update, "loop") ? UPD_LOOP : -1;
    if (upd < 0) { fprintf(stderr, "--update oz2|blas|loop\n"); return 2; }
#ifndef LU_WITH_CBLAS
    if (upd == UPD_BLAS) { fprintf(stderr, "--update blas: built without OpenBLAS\n"); return 2; }
#endif
    const int cl = oz_class_from_name(cls_s);
    if (cl < 0 || nb < 1 || reps < 1 || warm < 0) { fprintf(stderr, "bad options\n"); return 2; }
    long sizes[32];
    const int ns = parse_list(sizes_s, sizes, 32);

    s9_sel sel;
    memset(&sel, 0, sizeof sel);
    sel.stages = &oz2_stages_scalar;
    if (upd == UPD_OZ2 && s9_select(&sel, backend, stages, cpu, &ho) != 0) return 3;
    const int sthreads = upd == UPD_OZ2 ? s9_stage_threads(&sel, &ho) : 1;

    FILE *f = out ? fopen(out, "w") : stdout;
    if (!f) { perror(out); return 1; }
    fprintf(f, "update,backend,stages,ime_workers,rvv_workers,schedule,stage_threads,class,seed,n,nb,moduli,run,"
               "t_total_s,t_panel_s,t_trsm_s,t_update_s,t_copy_s,t_solve_s,gflops,backward_error,forward_error,"
               "digest,status\n");
    int fails = 0;
    for (int si = 0; si < ns; si++) {
        const int n = (int)sizes[si];
        const size_t nn = (size_t)n * n;
        double *A0 = oz_alloc(nn, 8), *Bd = oz_alloc(nn, 8), *A = oz_alloc(nn, 8);
        double *Lb = oz_alloc((size_t)n * nb, 8), *Ub = oz_alloc((size_t)n * nb, 8), *P = oz_alloc(nn, 8);
        double *xt = oz_alloc((size_t)n, 8), *b = oz_alloc((size_t)n, 8), *x = oz_alloc((size_t)n, 8);
        int *ipiv = malloc(sizeof(int) * (size_t)n);
        if (!A0 || !Bd || !A || !Lb || !Ub || !P || !xt || !b || !x || !ipiv ||
            oz_generate((oz_class)cl, oz_class_default_param((oz_class)cl), (uint64_t)seed, n, n, n, A0, Bd)) {
            fprintf(stderr, "cannot prepare n=%d\n", n);
            return 1;
        }
        oz_rng rng;
        oz_rng_seed(&rng, (uint64_t)seed * 7919u + 17u);
        for (int i = 0; i < n; i++) xt[i] = oz_rng_uniform_pm1(&rng);
        double anorm = 0, bnorm = 0, xtn = 0;
        for (int i = 0; i < n; i++) {
            b[i] = dd_dot_minus(A0 + (size_t)i * n, xt, n, 0.0);
            double s = 0;
            for (int p = 0; p < n; p++) s += fabs(A0[(size_t)i * n + p]);
            if (s > anorm) anorm = s;
            if (fabs(b[i]) > bnorm) bnorm = fabs(b[i]);
            if (fabs(xt[i]) > xtn) xtn = fabs(xt[i]);
        }
        for (int r = -warm; r < reps; r++) {
            memcpy(A, A0, sizeof(double) * nn);
            lu_times t = {0, 0, 0, 0};
            oz2_options o = {&sel.be, 0, 0, panel, sthreads, NULL, sthreads > 1 ? s9_pin_stage_thread : NULL, &sel};
            if (upd != UPD_OZ2) o.backend = NULL;
            const double t0 = oz_now();
            const int rc = lu_factor(A, n, nb, ipiv, upd, nmod, &o, sel.stages, Lb, Ub, P, &t);
            const double tf = oz_now() - t0;
            memcpy(x, b, sizeof(double) * (size_t)n);
            const double ts0 = oz_now();
            if (rc == 0) lu_solve(A, n, ipiv, x);
            const double tsolve = oz_now() - ts0;
            if (r < 0) continue;
            double res = 0, xn = 0, fe = 0;
            for (int i = 0; i < n && rc == 0; i++) {
                const double ri = fabs(dd_dot_minus(A0 + (size_t)i * n, x, n, b[i]));
                if (ri > res) res = ri;
                if (fabs(x[i]) > xn) xn = fabs(x[i]);
                if (fabs(x[i] - xt[i]) > fe) fe = fabs(x[i] - xt[i]);
            }
            uint64_t h = fnv(1469598103934665603ULL, A, sizeof(double) * nn);
            h = fnv(h, ipiv, sizeof(int) * (size_t)n);
            const char *status = rc == 0 ? "ok" : rc == 1 ? "singular" : "error";
            fails += rc != 0;
            const int het = upd == UPD_OZ2 && sel.kind == 2;
            fprintf(f, "%s,%s,%s,%d,%d,%s,%d,%s,%ld,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.6g,%.6e,%.6e,%016llx,%s\n",
                    update, upd == UPD_OZ2 ? backend : "", upd == UPD_OZ2 ? stages : "",
                    het ? ho.n_ime : 0, het ? ho.n_rvv : 0, het ? (ho.dynamic ? "dynamic" : "static") : "",
                    sthreads, cls_s, seed, n, nb, upd == UPD_OZ2 ? nmod : 0, r, tf, t.t_panel, t.t_trsm, t.t_update,
                    t.t_copy, tsolve, (2.0 / 3.0) * (double)n * n * n / tf / 1e9,
                    rc == 0 ? res / (anorm * xn + bnorm) : NAN, rc == 0 ? fe / xtn : NAN,
                    (unsigned long long)h, status);
            fflush(f);
        }
        oz_free(A0); oz_free(Bd); oz_free(A); oz_free(Lb); oz_free(Ub); oz_free(P);
        oz_free(xt); oz_free(b); oz_free(x); free(ipiv);
    }
    if (upd == UPD_OZ2) s9_release(&sel);
    if (f != stdout) fclose(f);
    return fails ? 1 : 0;
}
