/*
 * S5 (roadmap R4): sweep of the native RQ2 RVV FP32 and FP64 GEMM kernels
 * over tile (8x4, 8x8), LMUL, unroll and packing, with correctness checks.
 *
 * The kernels and RQ2's packing (openmp_kernel_dispatch.h) are compiled
 * unmodified from kernels/. Layout as in RQ2: A column-major (M x K),
 * B row-major (K x N), C column-major (M x N), C += A B. As in RQ2's OpenMP
 * module, C is split into column strips of width tile_n; each strip is packed
 * and multiplied by one thread (static schedule).
 *
 * Packing (tuning dimension):
 *   rq2   every strip packs A and its part of B (RQ2's call_packed_rvv_tile_kernel)
 *   once  A is packed once for all strips, each strip packs its part of B
 *
 * Modes:
 *   --check  correctness of every selected variant:
 *            C1 integer inputs: the result is exact, so it must equal the
 *               INT64 result bit for bit (both packings, 1 and T threads)
 *            C2 random real inputs: |C - c| <= gamma_{K+1}(u) (|C0| + |A||B|)
 *               against a double-double reference (the worst-case bound of
 *               any summation order, FMA or not)
 *            C3 the two packings and any thread count give the same bits
 *   --time   timing; one CSV row per timed run, written immediately:
 *            --warmup W (default 2) and --reps R (default 7), as roadmap P3
 * Every variant runs in its own child process, so a crashing kernel is
 * reported (FAIL / status "crashed") and the sweep goes on.
 *
 * Usage: s5_sweep --check|--time [--prec fp32|fp64|all] [--filter TEXT]
 *        [--sizes 256,512] [--threads T] [--tile-n 64] [--packing rq2|once|both]
 *        [--warmup 2] [--reps 7] [--out runs.csv] [--meta env.jsonl] [--resume]
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "harness.h"
#include "s5_variants.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* packing units (s5_pack.c) */
int s5_pack_d4(long, long, long, long, long, double *, double *, double *, double *, double *);
int s5_pack_d8(long, long, long, long, long, double *, double *, double *, double *, double *);
int s5_pack_s4(long, long, long, long, long, float *, float *, float *, float *, float *);
int s5_pack_s8(long, long, long, long, long, float *, float *, float *, float *, float *);
void s5_packA_d4(long, long, const double *, double *);
void s5_packA_d8(long, long, const double *, double *);
void s5_packA_s4(long, long, const float *, float *);
void s5_packA_s8(long, long, const float *, float *);
void s5_packB_d4(long, long, long, long, const double *, double *);
void s5_packB_d8(long, long, long, long, const double *, double *);
void s5_packB_s4(long, long, long, long, const float *, float *);
void s5_packB_s8(long, long, long, long, const float *, float *);

static int max_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* -------------------------------------------------------- one GEMM */
typedef struct {
    long M, N, K, tile_n;
    int once, threads;
    void *Ap_shared;            /* once */
    void **Ap, **Bp;            /* per thread */
} s5_work;

static int work_alloc(s5_work *w, int fp64, long M, long N, long K, long tile_n, int once,
                      int threads)
{
    const size_t es = fp64 ? sizeof(double) : sizeof(float);
    memset(w, 0, sizeof *w);
    w->M = M; w->N = N; w->K = K; w->tile_n = tile_n; w->once = once; w->threads = threads;
    w->Ap = calloc((size_t)threads, sizeof(void *));
    w->Bp = calloc((size_t)threads, sizeof(void *));
    if (!w->Ap || !w->Bp)
        return -1;
    if (once && !(w->Ap_shared = oz_alloc((size_t)(M * K), es)))
        return -1;
    for (int t = 0; t < threads; t++) {
        if (!once && !(w->Ap[t] = oz_alloc((size_t)(M * K), es)))
            return -1;
        if (!(w->Bp[t] = oz_alloc((size_t)(tile_n * K), es)))
            return -1;
    }
    return 0;
}

static void work_free(s5_work *w)
{
    if (w->Ap)
        for (int t = 0; t < w->threads; t++) oz_free(w->Ap[t]);
    if (w->Bp)
        for (int t = 0; t < w->threads; t++) oz_free(w->Bp[t]);
    free(w->Ap);
    free(w->Bp);
    oz_free(w->Ap_shared);
    memset(w, 0, sizeof *w);
}

/* C += A B; returns 0 or the first non-zero kernel status. Times: wall,
 * packing and kernel summed over threads. */
#define S5_GEMM(T, P, KT)                                                                     \
    static int gemm_##P(const s5_variant *v, s5_work *w, T *A, T *B, T *C, double *t_pack,     \
                        double *t_kernel)                                                     \
    {                                                                                         \
        const long M = w->M, N = w->N, K = w->K, tn = w->tile_n;                              \
        const long strips = (N + tn - 1) / tn;                                                \
        const KT fn = (KT)v->fn;                                                              \
        double tp = 0, tk = 0;                                                                \
        int rc = 0;                                                                           \
        if (w->once) {                                                                        \
            const double s = oz_now();                                                       \
            if (v->nr == 4) s5_packA_##P##4(M, K, A, (T *)w->Ap_shared);                      \
            else s5_packA_##P##8(M, K, A, (T *)w->Ap_shared);                                 \
            tp += oz_now() - s;                                                              \
        }                                                                                     \
        _Pragma("omp parallel for schedule(static) num_threads(w->threads) reduction(+:tp,tk) reduction(|:rc)") \
        for (long st = 0; st < strips; st++) {                                                \
            int tid = 0;                                                                      \
            S5_TID(tid);                                                                      \
            const long n0 = st * tn, ns = (N - n0 < tn) ? N - n0 : tn;                        \
            T *Ap = w->once ? (T *)w->Ap_shared : (T *)w->Ap[tid];                            \
            T *Bp = (T *)w->Bp[tid];                                                          \
            const double s0 = oz_now();                                                      \
            if (w->once) {                                                                    \
                if (v->nr == 4) s5_packB_##P##4(ns, K, n0, N, B, Bp);                         \
                else s5_packB_##P##8(ns, K, n0, N, B, Bp);                                    \
            } else {                                                                          \
                if (v->nr == 4) rc |= s5_pack_##P##4(M, ns, K, n0, N, A, B, C, Ap, Bp);       \
                else rc |= s5_pack_##P##8(M, ns, K, n0, N, A, B, C, Ap, Bp);                  \
            }                                                                                 \
            const double s1 = oz_now();                                                      \
            rc |= fn(M, ns, K, (T)1, Ap, Bp, C + n0 * M, M);                                  \
            const double s2 = oz_now();                                                      \
            tp += s1 - s0;                                                                    \
            tk += s2 - s1;                                                                    \
        }                                                                                     \
        *t_pack = tp;                                                                         \
        *t_kernel = tk;                                                                       \
        return rc;                                                                            \
    }
#ifdef _OPENMP
#define S5_TID(t) (t) = omp_get_thread_num()
#else
#define S5_TID(t) (void)(t)
#endif
S5_GEMM(double, d, s5_dkernel)
S5_GEMM(float, s, s5_skernel)

static int gemm(const s5_variant *v, s5_work *w, void *A, void *B, void *C, double *tp, double *tk)
{
    return v->fp64 ? gemm_d(v, w, A, B, C, tp, tk) : gemm_s(v, w, A, B, C, tp, tk);
}

/* ----------------------------------------------------------- checks */
static uint64_t rs = 0x9b97f4a7c15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double urand(void) { return (double)(rnd() >> 11) * 0x1p-52 - 1.0; }   /* [-1, 1) */

/* double-double accumulation: s + c ~ sum, error far below 2^-100 |a||b| */
static void dd_add_prod(double *s, double *c, double a, double b)
{
    const double p = a * b, pe = fma(a, b, -p);
    const double t = *s + p, z = t - *s, te = (*s - (t - z)) + (p - z);
    *s = t;
    *c += te + pe;
}

static double gamma_k(long k, double u) { return (double)k * u / (1.0 - (double)k * u); }

typedef struct { long checked, failed; } tally;

/* one shape: C1 + C2 + C3 for a variant */
static void check_shape(const s5_variant *v, long M, long N, long K, long tn, int tmax, tally *ty)
{
    const size_t es = v->fp64 ? 8 : 4;
    void *A = oz_alloc((size_t)(M * K), es), *B = oz_alloc((size_t)(K * N), es);
    void *C0 = oz_alloc((size_t)(M * N), es), *C = oz_alloc((size_t)(M * N), es);
    void *Cfirst = oz_alloc((size_t)(M * N), es);
    for (int real = 0; real < 2; real++) {
        /* inputs */
        for (long e = 0; e < M * K; e++) {
            const double x = real ? urand() : (double)((long)(rnd() % 17) - 8);
            if (v->fp64) ((double *)A)[e] = x; else ((float *)A)[e] = (float)x;
        }
        for (long e = 0; e < K * N; e++) {
            const double x = real ? urand() : (double)((long)(rnd() % 17) - 8);
            if (v->fp64) ((double *)B)[e] = x; else ((float *)B)[e] = (float)x;
        }
        for (long e = 0; e < M * N; e++) {
            const double x = real ? urand() : (double)((long)(rnd() % 201) - 100);
            if (v->fp64) ((double *)C0)[e] = x; else ((float *)C0)[e] = (float)x;
        }
#define AV(e) (v->fp64 ? ((double *)A)[e] : (double)((float *)A)[e])
#define BV(e) (v->fp64 ? ((double *)B)[e] : (double)((float *)B)[e])
#define CV(p, e) (v->fp64 ? ((double *)(p))[e] : (double)((float *)(p))[e])
        int first = 1, same_ok = 1;
        long bad = 0;
        static const int thr[2] = {1, 0};
        for (int once = 0; once < 2; once++)
            for (int ti = 0; ti < 2; ti++) {
                const int T = thr[ti] ? thr[ti] : tmax;
                if (ti == 1 && T == 1)
                    continue;
                s5_work w;
                memcpy(C, C0, (size_t)(M * N) * es);
                double tp, tk;
                int rc = work_alloc(&w, v->fp64, M, N, K, tn, once, T);
                if (rc == 0)
                    rc = gemm(v, &w, A, B, C, &tp, &tk);
                work_free(&w);
                if (rc) {
                    bad++;
                    continue;
                }
                for (long j = 0; j < N; j++)
                    for (long i = 0; i < M; i++) {
                        const long e = j * M + i;
                        double s = CV(C0, e), cc = 0, abs = fabs(CV(C0, e));
                        if (!real) {
                            int64_t exact = (int64_t)CV(C0, e);
                            for (long p = 0; p < K; p++)
                                exact += (int64_t)AV(p * M + i) * (int64_t)BV(p * N + j);
                            bad += CV(C, e) != (double)exact;            /* C1 */
                        } else {
                            for (long p = 0; p < K; p++) {
                                dd_add_prod(&s, &cc, AV(p * M + i), BV(p * N + j));
                                abs += fabs(AV(p * M + i) * BV(p * N + j));
                            }
                            const double u = v->fp64 ? 0x1p-53 : 0x1p-24;
                            const double err = fabs((CV(C, e) - s) - cc);
                            bad += !(err <= gamma_k(K + 1, u) * abs * (1 + 0x1p-40) + 0x1p-1000); /* C2 */
                        }
                    }
                if (first) {
                    memcpy(Cfirst, C, (size_t)(M * N) * es);
                    first = 0;
                } else {
                    same_ok &= memcmp(Cfirst, C, (size_t)(M * N) * es) == 0;   /* C3 */
                }
                ty->checked++;
            }
        ty->failed += bad != 0 || !same_ok;
    }
    oz_free(A); oz_free(B); oz_free(C0); oz_free(C); oz_free(Cfirst);
}

/* ------------------------------------------------------------- main */
static int want(const s5_variant *v, const char *prec, const char *filter)
{
    if (!strcmp(prec, "fp32") && v->fp64) return 0;
    if (!strcmp(prec, "fp64") && !v->fp64) return 0;
    return !filter || strstr(v->name, filter) != NULL;
}

int main(int argc, char **argv)
{
    int check = 0, time_mode = 0, threads = max_threads(), warm = 2, reps = 7, resume = 0;
    long tile_n = 64;
    const char *prec = "all", *filter = NULL, *packing = "both", *out = NULL, *meta = NULL;
    char sizes_s[256] = "256,512";
    for (int a = 1; a < argc; a++) {
        const char *o = argv[a], *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (!strcmp(o, "--check")) check = 1;
        else if (!strcmp(o, "--time")) time_mode = 1;
        else if (!strcmp(o, "--resume")) resume = 1;
        else if (x && !strcmp(o, "--prec")) { prec = x; a++; }
        else if (x && !strcmp(o, "--filter")) { filter = x; a++; }
        else if (x && !strcmp(o, "--sizes")) { snprintf(sizes_s, sizeof sizes_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--threads")) { threads = atoi(x); a++; }
        else if (x && !strcmp(o, "--tile-n")) { tile_n = atol(x); a++; }
        else if (x && !strcmp(o, "--packing")) { packing = x; a++; }
        else if (x && !strcmp(o, "--warmup")) { warm = atoi(x); a++; }
        else if (x && !strcmp(o, "--reps")) { reps = atoi(x); a++; }
        else if (x && !strcmp(o, "--out")) { out = x; a++; }
        else if (x && !strcmp(o, "--meta")) { meta = x; a++; }
        else { fprintf(stderr, "unknown option %s\n", o); return 2; }
    }
    if ((!check && !time_mode) || threads < 1 || tile_n < 8 || tile_n % 8 || warm < 0 || reps < 1 ||
        (strcmp(packing, "rq2") && strcmp(packing, "once") && strcmp(packing, "both")) ||
        (strcmp(prec, "fp32") && strcmp(prec, "fp64") && strcmp(prec, "all"))) {
        fprintf(stderr, "usage: see the comment at the top of s5_sweep.c (tile_n: multiple of 8, as RQ2)\n");
        return 2;
    }
    int fails = 0;
    if (check) {
        static const long shapes[][3] = {{1, 1, 1}, {3, 5, 7}, {8, 4, 8}, {8, 8, 16}, {9, 13, 33},
                                         {17, 31, 64}, {64, 64, 65}, {7, 100, 3}, {100, 9, 129}};
        static const long tns[] = {8, 16, 64};
        for (int i = 0; i < s5_num_variants; i++) {
            const s5_variant *v = &s5_variants[i];
            if (!want(v, prec, filter))
                continue;
            fflush(stdout);
            const pid_t pid = fork();
            if (pid == 0) {
                tally ty = {0, 0};
                for (int s = 0; s < 9; s++)
                    for (int t = 0; t < 3; t++)
                        check_shape(v, shapes[s][0], shapes[s][1], shapes[s][2], tns[t], threads, &ty);
                printf("%s %-44s %ld runs (exact integers, gamma bound, packings and threads identical)\n",
                       ty.failed ? "FAIL" : "PASS", v->name, ty.checked);
                fflush(stdout);
                _exit(ty.failed ? 1 : 0);
            }
            int status = 0;
            if (pid < 0 || waitpid(pid, &status, 0) < 0) {
                printf("FAIL %-44s could not run (fork)\n", v->name);
                fails++;
            } else if (WIFSIGNALED(status)) {
                printf("FAIL %-44s crashed (signal %d)\n", v->name, WTERMSIG(status));
                fails++;
            } else {
                fails += WEXITSTATUS(status) != 0;
            }
        }
        printf("%s: %d variant(s) failed\n", fails ? "FAIL" : "PASS", fails);
    }
    if (time_mode) {
        FILE *f = stdout;
        int have_header = 0;
        if (out) {
            have_header = resume && (f = fopen(out, "r")) && fgetc(f) != EOF;
            if (f && f != stdout) fclose(f);
            f = fopen(out, resume ? "a" : "w");
            if (!f) { perror(out); return 1; }
        }
        if (meta) {
            FILE *mf = fopen(meta, "a");
            if (mf) { oz_write_environment(mf, "s5_sweep", ""); fclose(mf); }
        }
        static const char *const cols[] = {"precision", "kernel", "tile", "lmul", "unroll", "packing",
                                           "threads", "tile_n", "m", "n", "k", "run", "t_total_s",
                                           "t_pack_sum_s", "t_kernel_sum_s", "gflops_total", "status"};
        oz_csv c;
        if (have_header) { c.f = f; c.ncols = 17; c.col = 0; c.errors = 0; }
        else oz_csv_begin(&c, f, cols, 17);
        char *sv = strdup(sizes_s);
        for (char *tok = strtok(sv, ","); tok; tok = strtok(NULL, ",")) {
            const long n = atol(tok);
            if (n < 1) continue;
            for (int i = 0; i < s5_num_variants; i++) {
                const s5_variant *v = &s5_variants[i];
                if (!want(v, prec, filter))
                    continue;
                for (int once = 0; once < 2; once++) {
                    if ((once && !strcmp(packing, "rq2")) || (!once && !strcmp(packing, "once")))
                        continue;
                    fflush(f);
                    const pid_t pid = fork();
                    if (pid != 0) {
                        int status = 0;
                        if (pid < 0 || waitpid(pid, &status, 0) < 0 || WIFSIGNALED(status) ||
                            WEXITSTATUS(status) != 0) {
                            fails++;
                            if (pid > 0 && WIFSIGNALED(status)) {   /* one row for the crash */
                                oz_csv_str(&c, v->fp64 ? "fp64" : "fp32"); oz_csv_str(&c, v->name);
                                oz_csv_str(&c, v->nr == 4 ? "8x4" : "8x8"); oz_csv_str(&c, v->lmul);
                                oz_csv_int(&c, v->unroll); oz_csv_str(&c, once ? "once" : "rq2");
                                oz_csv_int(&c, threads); oz_csv_int(&c, tile_n);
                                oz_csv_int(&c, n); oz_csv_int(&c, n); oz_csv_int(&c, n);
                                oz_csv_int(&c, -1); oz_csv_double(&c, NAN); oz_csv_double(&c, NAN);
                                oz_csv_double(&c, NAN); oz_csv_double(&c, NAN);
                                oz_csv_str(&c, "crashed");
                                oz_csv_end_row(&c);
                                fflush(f);
                            }
                        }
                        continue;
                    }
                    const size_t es = v->fp64 ? 8 : 4;
                    void *A = oz_alloc((size_t)(n * n), es), *B = oz_alloc((size_t)(n * n), es);
                    void *C = oz_alloc((size_t)(n * n), es);
                    s5_work w;
                    int rc = (!A || !B || !C) ? -1 : work_alloc(&w, v->fp64, n, n, n, tile_n, once, threads);
                    if (rc == 0) {
                        for (long e = 0; e < n * n; e++) {
                            if (v->fp64) { ((double *)A)[e] = urand(); ((double *)B)[e] = urand(); }
                            else { ((float *)A)[e] = (float)urand(); ((float *)B)[e] = (float)urand(); }
                        }
                        memset(C, 0, (size_t)(n * n) * es);
                        for (int r = -warm; r < reps && rc == 0; r++) {
                            double tp, tk;
                            const double t0 = oz_now();
                            rc = gemm(v, &w, A, B, C, &tp, &tk);
                            const double tt = oz_now() - t0;
                            if (r < 0) continue;
                            oz_csv_str(&c, v->fp64 ? "fp64" : "fp32");
                            oz_csv_str(&c, v->name);
                            oz_csv_str(&c, v->nr == 4 ? "8x4" : "8x8");
                            oz_csv_str(&c, v->lmul);
                            oz_csv_int(&c, v->unroll);
                            oz_csv_str(&c, once ? "once" : "rq2");
                            oz_csv_int(&c, threads);
                            oz_csv_int(&c, tile_n);
                            oz_csv_int(&c, n); oz_csv_int(&c, n); oz_csv_int(&c, n);
                            oz_csv_int(&c, r);
                            oz_csv_double(&c, tt);
                            oz_csv_double(&c, tp);
                            oz_csv_double(&c, tk);
                            oz_csv_double(&c, 2.0 * (double)n * (double)n * (double)n / tt * 1e-9);
                            oz_csv_str(&c, rc ? "kernel_error" : "ok");
                            oz_csv_end_row(&c);
                            fflush(f);
                        }
                        work_free(&w);
                    }
                    oz_free(A); oz_free(B); oz_free(C);
                    fflush(f);
                    _exit(rc ? 1 : 0);
                }
            }
        }
        free(sv);
        if (f != stdout) fclose(f);
    }
    return fails ? 1 : 0;
}
