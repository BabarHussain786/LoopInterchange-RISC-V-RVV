/*
 * Ozaki Scheme II driver: shifts, conversion, residues, INT8 products, CRT.
 * See oz2.h for the mapping to Algorithm 1 of the paper.
 *
 * Threads (oz2_options.threads > 1): the four O(n^2) stages run with OpenMP
 * over disjoint rows (residues of A and B, CRT), columns (shifts of B) or
 * element ranges (reduction). Every element is computed by exactly the same
 * operations as in the serial code, so the result has the same bits for
 * every number of threads. The INT8 products are run by the back-end.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "oz2.h"

#include <fenv.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Upward rounding in oz2_shifts is safe because the file is compiled with
 * -frounding-math (GCC ignores #pragma STDC FENV_ACCESS). The rounding mode
 * belongs to each thread, so every thread sets and restores its own. */

const int32_t oz2_moduli[OZ2_MAX_MODULI] = {
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
    223, 217, 211, 199, 197, 193, 191, 181, 179, 173,
    /* the 20 primes below 173 coprime to all moduli above */
    167, 163, 157, 151, 149, 139, 137, 131, 127, 113,
    109, 107, 103, 101, 97, 89, 83, 79, 73, 71};

double oz2_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
#define now oz2_now

const char *oz2_event_name(int kind)
{
    static const char *const names[OZ2_EV_KINDS] = {"shift", "convert_b", "convert_a", "products",
                                                     "reduce", "reconstruct"};
    return kind >= 0 && kind < OZ2_EV_KINDS ? names[kind] : "unknown";
}

static void ev_add(oz2_trace *tr, int kind, long panel, long block, double t0, double t1)
{
    if (!tr)
        return;
    if (tr->len < tr->cap && tr->ev) {
        oz2_event *e = &tr->ev[tr->len++];
        e->kind = kind;
        e->panel = (int)panel;
        e->block = block;
        e->t0 = t0;
        e->t1 = t1;
    } else {
        tr->dropped++;
    }
}

/* ------------------------------------------------------------ shifts */
/* Largest integer s with v * 2^(2s) <= Q (v > 0, Q > 0, both finite):
 * exact, with comparisons of exactly scaled values only. */
int32_t oz2_largest_shift(double v, double Q)
{
    int32_t s = (ilogb(Q) - ilogb(v)) / 2 - 1;
    while (ldexp(v, 2 * (s + 1)) <= Q)
        s++;
    while (ldexp(v, 2 * s) > Q)
        s--;
    return s;
}

/* Upper bound of the squared 2-norm of x[0], x[inc], ..., scaled by 2^-e0
 * (e0 = exponent of the largest |x|), and e0. Upward rounding throughout
 * (|x| first, so every rounding moves up). Returns 0 for a zero vector. */
static double scaled_norm2_up(const double *x, long len, long inc, int *e0)
{
    double amax = 0;
    for (long p = 0; p < len; p++) {
        const double a = fabs(x[p * inc]);
        if (a > amax)
            amax = a;
    }
    if (amax == 0)
        return 0;
    *e0 = ilogb(amax);
    double s = 0;
    for (long p = 0; p < len; p++) {
        const double a = ldexp(fabs(x[p * inc]), -*e0);   /* rounded up if subnormal */
        s += a * a;                                        /* rounded up */
    }
    return s;
}

static void shifts_range_scalar(int rows, int cols, const double *X, int rowwise, int nmod,
                                int32_t *shift, int first, int last)
{
    const double Q = oz2_bound(nmod);
    const int old = fegetround();
    fesetround(FE_UPWARD);
    const long len = rowwise ? cols : rows;
    const long inc = rowwise ? 1 : cols;
    for (int i = first; i < last; i++) {
        const double *x = rowwise ? X + (size_t)i * cols : X + i;
        int e0 = 0;
        const double v = scaled_norm2_up(x, len, inc, &e0);
        /* 2^(2s') v <= Q with v >= ||x 2^-e0||^2, so s = s' - e0 gives
         * 2^(2s) ||x||^2 <= Q */
        shift[i] = v == 0 ? 0 : oz2_largest_shift(v, Q) - e0;
    }
    fesetround(old);
}

void oz2_shifts(int rows, int cols, const double *X, int rowwise, int nmod, int32_t *shift)
{
    shifts_range_scalar(rows, cols, X, rowwise, nmod, shift, 0, rowwise ? rows : cols);
}

/* ---------------------------------------------------------- residues */
static inline int32_t sym_mod_i64(int64_t v, int32_t m)
{
    int64_t r = v % m;            /* in (-m, m) */
    if (r < 0)
        r += m;                   /* [0, m) */
    if (2 * r >= m)
        r -= m;                   /* [-m/2, m/2): r = v - m floor(v/m + 1/2) */
    return (int32_t)r;
}

/* 2^e mod m, e >= 0 */
static int32_t pow2_mod(int e, int32_t m)
{
    int64_t r = 1 % m, b = 2 % m;
    while (e > 0) {
        if (e & 1)
            r = (r * b) % m;
        b = (b * b) % m;
        e >>= 1;
    }
    return (int32_t)r;
}

int32_t oz2_residue(double x, int32_t s, int32_t m)
{
    const double t = trunc(ldexp(x, s));    /* exact: |2^s x| < 2^1023 */
    if (fabs(t) < 0x1p63)
        return sym_mod_i64((int64_t)t, m);
    /* t = M 2^e with an integer |M| < 2^53 and e >= 11 */
    int E;
    const double f = frexp(fabs(t), &E);    /* |t| = f 2^E, f in [0.5, 1) */
    const int64_t M = (int64_t)ldexp(f, 53);
    const int e = E - 53;
    int64_t r = ((M % m) * pow2_mod(e, m)) % m;
    if (t < 0)
        r = -r;
    return sym_mod_i64(r, m);
}

/* ------------------------------------------------------- INT8 GEMM ref */
int oz2_igemm_ref(long M, long N, long K, int32_t alpha, const int8_t *A, const int8_t *B,
                  int32_t *C, long ldc, void *ctx)
{
    (void)ctx;
    for (long i = 0; i < M; i++)
        for (long j = 0; j < N; j++) {
            int32_t s = 0;
            for (long p = 0; p < K; p++)
                s += (int32_t)A[i * K + p] * (int32_t)B[p * N + j];
            C[i * ldc + j] += alpha * s;
        }
    return 0;
}

const oz2_backend oz2_backend_ref = {"c_reference", oz2_igemm_ref, NULL, NULL, 0};

/* ---------------------------------------------------- scalar stages */
static void residues_scalar(const double *X, int rows, int cols, const int32_t *shift, int per_row,
                            int nmod, int8_t *out, size_t plane)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            const size_t e = (size_t)i * cols + j;
            const int32_t s = per_row ? shift[i] : shift[j];
            for (int t = 0; t < nmod; t++)
                out[(size_t)t * plane + e] = (int8_t)oz2_residue(X[e], s, oz2_moduli[t]);
        }
}

/* transposed output: element (i, j) to out[t*plane + j*ld_out + i] (per-row shifts) */
static void residues_t_scalar(const double *X, int rows, int cols, const int32_t *shift, int nmod,
                              int8_t *out, size_t plane, int ld_out)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            const double x = X[(size_t)i * cols + j];
            for (int t = 0; t < nmod; t++)
                out[(size_t)t * plane + (size_t)j * ld_out + i] = (int8_t)oz2_residue(x, shift[i], oz2_moduli[t]);
        }
}

static void reduce_scalar(int32_t *acc, const int32_t *prod, size_t len, int32_t m)
{
    for (size_t e = 0; e < len; e++) {
        int32_t r = (acc[e] + prod[e] % m) % m;   /* both terms in (-m, m) */
        if (r < 0)
            r += m;
        acc[e] = r;                               /* [0, m) */
    }
}

static void crt_row_scalar(const int32_t *res, size_t plane, int nmod, int n, int32_t si,
                           const int32_t *sB, double *out)
{
    int32_t c[OZ2_MAX_MODULI];
    for (int j = 0; j < n; j++) {
        for (int t = 0; t < nmod; t++)
            c[t] = res[(size_t)t * plane + j];
        out[j] = oz2_crt_to_double(c, nmod, -(si + sB[j]));
    }
}

static void crt_row_dd_scalar(const int32_t *res, size_t plane, int nmod, int n, int32_t si,
                              const int32_t *sB, double *hi, double *lo)
{
    int32_t c[OZ2_MAX_MODULI];
    uint32_t mag[OZ2_WORDS];
    for (int j = 0; j < n; j++) {
        for (int t = 0; t < nmod; t++)
            c[t] = res[(size_t)t * plane + j];
        const int sign = oz2_crt_exact(c, nmod, mag);
        if (sign == 0) {
            hi[j] = 0.0;
            lo[j] = 0.0;
        } else {
            oz2_mw_to_dd(mag, sign, -(si + sB[j]), &hi[j], &lo[j]);
        }
    }
}

const oz2_stages oz2_stages_scalar = {"scalar", oz2_shifts, residues_scalar, reduce_scalar,
                                      crt_row_scalar, shifts_range_scalar, residues_t_scalar,
                                      crt_row_dd_scalar};

/* ----------------------------------------------------- threaded stages */
typedef struct {
    int T;                                   /* threads (1 = serial) */
    void (*init)(int, void *);
    void *arg;
} pool;

static inline void pool_enter(const pool *P)
{
#ifdef _OPENMP
    if (P->init)
        P->init(omp_get_thread_num(), P->arg);
#else
    if (P->init)
        P->init(0, P->arg);
#endif
}

/* shifts of all lanes (rows if rowwise, else columns) */
static void run_shifts(const pool *P, const oz2_stages *sg, int rows, int cols, const double *X,
                       int rowwise, int nmod, int32_t *shift)
{
    const int count = rowwise ? rows : cols;
    if (P->T <= 1 || !sg->shifts_range || count < 2) {
        sg->shifts(rows, cols, X, rowwise, nmod, shift);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(P->T)
    {
        pool_enter(P);
        const int nt = omp_get_num_threads(), id = omp_get_thread_num();
        const int first = (int)((long)count * id / nt), last = (int)((long)count * (id + 1) / nt);
        if (first < last)
            sg->shifts_range(rows, cols, X, rowwise, nmod, shift, first, last);
    }
#else
    sg->shifts(rows, cols, X, rowwise, nmod, shift);
#endif
}

/* residues of rows [0, rows) of X, row-major planes (out + i*cols) */
static void run_residues(const pool *P, const oz2_stages *sg, const double *X, int rows, int cols,
                         const int32_t *shift, int per_row, int nmod, int8_t *out, size_t plane)
{
    if (P->T <= 1 || rows < 2) {
        sg->residues(X, rows, cols, shift, per_row, nmod, out, plane);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(P->T)
    {
        pool_enter(P);
        const int nt = omp_get_num_threads(), id = omp_get_thread_num();
        const int r0 = (int)((long)rows * id / nt), r1 = (int)((long)rows * (id + 1) / nt);
        if (r0 < r1)
            sg->residues(X + (size_t)r0 * cols, r1 - r0, cols, per_row ? shift + r0 : shift, per_row, nmod,
                         out + (size_t)r0 * cols, plane);
    }
#else
    sg->residues(X, rows, cols, shift, per_row, nmod, out, plane);
#endif
}

/* residues of A rows written transposed: plane t is cols x rows (At) */
static void residues_t_generic(const oz2_stages *sg, const double *X, int rows, int cols,
                               const int32_t *shift, int nmod, int8_t *out, size_t plane, int ld_out)
{
    if (sg->residues_t) {
        sg->residues_t(X, rows, cols, shift, nmod, out, plane, ld_out);
        return;
    }
    /* a stage set without a transposed writer: residues of one row, then scatter */
    int8_t *tmp = malloc((size_t)nmod * (size_t)cols);
    if (!tmp) {   /* fall back to the scalar transposed writer (same values) */
        oz2_stages_scalar.residues_t(X, rows, cols, shift, nmod, out, plane, ld_out);
        return;
    }
    for (int i = 0; i < rows; i++) {
        sg->residues(X + (size_t)i * cols, 1, cols, shift + i, 1, nmod, tmp, (size_t)cols);
        for (int t = 0; t < nmod; t++)
            for (int j = 0; j < cols; j++)
                out[(size_t)t * plane + (size_t)j * ld_out + i] = tmp[(size_t)t * cols + j];
    }
    free(tmp);
}

static void run_residues_t(const pool *P, const oz2_stages *sg, const double *X, int rows, int cols,
                           const int32_t *shift, int nmod, int8_t *out, size_t plane)
{
    if (P->T <= 1 || rows < 2) {
        residues_t_generic(sg, X, rows, cols, shift, nmod, out, plane, rows);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(P->T)
    {
        pool_enter(P);
        const int nt = omp_get_num_threads(), id = omp_get_thread_num();
        const int r0 = (int)((long)rows * id / nt), r1 = (int)((long)rows * (id + 1) / nt);
        if (r0 < r1)
            residues_t_generic(sg, X + (size_t)r0 * cols, r1 - r0, cols, shift + r0, nmod, out + r0, plane, rows);
    }
#else
    residues_t_generic(sg, X, rows, cols, shift, nmod, out, plane, rows);
#endif
}

#define RED_CHUNK 16384
/* acc_t = (acc_t + prod_t) mod m_t for t < nt planes of len elements */
static void run_reduce(const pool *P, const oz2_stages *sg, int32_t *const *acc, int32_t *const *prod,
                       const int32_t *mods, int nt, size_t len)
{
    const size_t chunks = (len + RED_CHUNK - 1) / RED_CHUNK;
    const long tasks = (long)nt * (long)chunks;
    if (P->T <= 1 || tasks < 2) {
        for (int t = 0; t < nt; t++)
            sg->reduce(acc[t], prod[t], len, mods[t]);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(P->T)
    {
        pool_enter(P);
#pragma omp for schedule(static)
        for (long q = 0; q < tasks; q++) {
            const int t = (int)(q / (long)chunks);
            const size_t e0 = (size_t)(q % (long)chunks) * RED_CHUNK;
            const size_t l = len - e0 < RED_CHUNK ? len - e0 : RED_CHUNK;
            sg->reduce(acc[t] + e0, prod[t] + e0, l, mods[t]);
        }
    }
#else
    for (int t = 0; t < nt; t++)
        sg->reduce(acc[t], prod[t], len, mods[t]);
#endif
}

/* CRT of the rows [0, pm) of one panel */
static void run_crt(const pool *P, const oz2_stages *sg, const int32_t *Cr, size_t pcp, int nmod, int n,
                    long pm, const int32_t *sA, const int32_t *sB, double *C, double *Clo)
{
#ifdef _OPENMP
#pragma omp parallel num_threads(P->T) if (P->T > 1 && pm > 1)
    {
        if (P->T > 1 && pm > 1)
            pool_enter(P);
#pragma omp for schedule(static)
#endif
        for (long i = 0; i < pm; i++) {
            if (Clo)
                sg->crt_row_dd(Cr + (size_t)i * n, pcp, nmod, n, sA[i], sB, C + (size_t)i * n,
                               Clo + (size_t)i * n);
            else
                sg->crt_row(Cr + (size_t)i * n, pcp, nmod, n, sA[i], sB, C + (size_t)i * n);
        }
#ifdef _OPENMP
    }
#endif
}

/* ------------------------------------------------------------- driver */
int oz2_gemm(int m, int n, int k, const double *A, const double *B, double *C, int nmod,
             const oz2_options *opt, oz2_stats *st)
{
    return oz2_gemm_stages(m, n, k, A, B, C, nmod, opt, st, NULL, NULL, NULL);
}

int oz2_gemm_shifts(int m, int n, int k, const double *A, const double *B, double *C, int nmod,
                    const oz2_options *opt, oz2_stats *st, const int32_t *shiftA,
                    const int32_t *shiftB)
{
    return oz2_gemm_stages(m, n, k, A, B, C, nmod, opt, st, shiftA, shiftB, NULL);
}

static int gemm_core(int m, int n, int k, const double *A, const double *B, double *C, double *Clo,
                     int nmod, const oz2_options *opt, oz2_stats *st, const int32_t *shiftA,
                     const int32_t *shiftB, const oz2_stages *stages)
{
    oz2_stats local;
    if (!st)
        st = &local;
    memset(st, 0, sizeof *st);
    const oz2_stages *sg = stages ? stages : &oz2_stages_scalar;
    const oz2_backend *be = (opt && opt->backend) ? opt->backend : &oz2_backend_ref;
    const long kb = (opt && opt->kblock) ? opt->kblock : OZ2_KMAX_INT32;
    const int check = opt ? opt->check_int64 : 0;
    const long panel_opt = opt ? opt->row_panel : 0;
    oz2_trace *tr = opt ? opt->trace : NULL;
    const pool P = {opt && opt->threads > 1 ? opt->threads : 1, opt ? opt->thread_init : NULL,
                    opt ? opt->thread_arg : NULL};
    const int at = be->a_transposed != 0;   /* A planes as A^T (K x rows of the panel) */
    if (m < 1 || n < 1 || k < 1 || !A || !B || !C || nmod < OZ2_MIN_MODULI ||
        nmod > OZ2_MAX_MODULI || kb < 1 || kb > OZ2_KMAX_INT32 || panel_opt < 0)
        return OZ2_EINVAL;
    if (Clo && !sg->crt_row_dd)
        sg = &oz2_stages_scalar;   /* stage set without a double-double CRT: scalar (same bits) */
    for (size_t t = 0; t < (size_t)m * k; t++)
        if (!isfinite(A[t]))
            return OZ2_ENONFINITE;
    for (size_t t = 0; t < (size_t)k * n; t++)
        if (!isfinite(B[t]))
            return OZ2_ENONFINITE;
    oz2_init();
    const double t0 = now();

    const long pmax = (panel_opt == 0 || panel_opt > m) ? m : panel_opt;   /* rows per panel */
    const long kbe = kb < k ? kb : k;                                       /* block length */
    const size_t pb = (size_t)k * n, pa = (size_t)pmax * k, pc = (size_t)pmax * n;
    int32_t *sA = malloc(sizeof(int32_t) * (size_t)m);
    int32_t *sB = malloc(sizeof(int32_t) * (size_t)n);
    int8_t *Br = malloc((size_t)nmod * pb);                       /* all B planes */
    int8_t *Ar = malloc((size_t)nmod * pa);                       /* A planes of one panel */
    int32_t *Cr = malloc(sizeof(int32_t) * (size_t)nmod * pc);   /* c''_t of one panel */
    int32_t *Cb = malloc(sizeof(int32_t) * pc);                  /* one block product */
    /* row-major A blocks need a contiguous copy; transposed blocks are contiguous */
    int8_t *Ablk = (kbe < k && !at) ? malloc((size_t)pmax * (size_t)kbe) : NULL;
    /* batched back-end: one product buffer and one A block per modulus */
    const int nb = be->batch ? nmod : 0;
    int32_t *Cbb = nb ? malloc(sizeof(int32_t) * (size_t)nb * pc) : NULL;
    int8_t *Ablkb = (nb && kbe < k && !at) ? malloc((size_t)nb * (size_t)pmax * (size_t)kbe) : NULL;
    st->work_bytes = sizeof(int32_t) * (size_t)(m + n) + (size_t)nmod * (pb + pa) +
                     sizeof(int32_t) * (size_t)(nmod + 1) * pc + (Ablk ? (size_t)pmax * kbe : 0) +
                     sizeof(int32_t) * (size_t)nb * pc + (Ablkb ? (size_t)nb * pmax * kbe : 0);
    if (!sA || !sB || !Br || !Ar || !Cr || !Cb || (kbe < k && !at && !Ablk) || (nb && !Cbb) ||
        (nb && kbe < k && !at && !Ablkb)) {
        free(sA); free(sB); free(Br); free(Ar); free(Cr); free(Cb); free(Ablk); free(Cbb); free(Ablkb);
        return OZ2_ENOMEM;
    }
    int rc = OZ2_OK;

    /* line 1: shifts (or the given ones) */
    if (shiftA)
        memcpy(sA, shiftA, sizeof(int32_t) * (size_t)m);
    else
        run_shifts(&P, sg, m, k, A, 1, nmod, sA);
    if (shiftB)
        memcpy(sB, shiftB, sizeof(int32_t) * (size_t)n);
    else
        run_shifts(&P, sg, k, n, B, 0, nmod, sB);
    st->t_shift = now() - t0;
    ev_add(tr, OZ2_EV_SHIFT, 0, 0, t0, t0 + st->t_shift);

    /* lines 2-5 for B: one INT8 plane per modulus */
    double ts = now();
    run_residues(&P, sg, B, k, n, sB, 0, nmod, Br, pb);
    st->t_convert += now() - ts;
    ev_add(tr, OZ2_EV_CONVERT_B, 0, 0, ts, ts + st->t_convert);

    int32_t mods[OZ2_MAX_MODULI];
    for (int t = 0; t < nmod; t++)
        mods[t] = oz2_moduli[t];

    for (long i0 = 0; i0 < m && rc == OZ2_OK; i0 += pmax) {
        const long pm = (m - i0 < pmax) ? m - i0 : pmax;
        const size_t pap = (size_t)pm * k, pcp = (size_t)pm * n;   /* this panel's planes */
        const long panel = st->panels;
        st->panels++;
        /* lines 2-5 for the rows i0..i0+pm-1 of A */
        ts = now();
        if (at)
            run_residues_t(&P, sg, A + (size_t)i0 * k, (int)pm, k, sA + i0, nmod, Ar, pap);
        else
            run_residues(&P, sg, A + (size_t)i0 * k, (int)pm, k, sA + i0, 1, nmod, Ar, pap);
        {
            const double te = now();
            st->t_convert += te - ts;
            ev_add(tr, OZ2_EV_CONVERT_A, panel, 0, ts, te);
        }
        /* element (i, p) of the A block that starts at column p0 */
#define AEL(blk, i, p, kk) (at ? (blk)[(size_t)(p) * (size_t)pm + (size_t)(i)] : (blk)[(size_t)(i) * (size_t)(kk) + (size_t)(p)])

        /* lines 6-7, batched back-end: all moduli of one K block at once */
        if (be->batch) {
            for (int t = 0; t < nmod; t++)
                memset(Cr + (size_t)t * pcp, 0, sizeof(int32_t) * pcp);
            for (long p0 = 0; p0 < k && rc == OZ2_OK; p0 += kbe) {
                const long kk = (k - p0 < kbe) ? k - p0 : kbe;
                const int8_t *ap[OZ2_MAX_MODULI], *bp[OZ2_MAX_MODULI];
                int32_t *cp[OZ2_MAX_MODULI], *acc[OZ2_MAX_MODULI];
                for (int t = 0; t < nmod; t++) {
                    const int8_t *a_t = Ar + (size_t)t * pap;
                    if (at) {
                        ap[t] = a_t + (size_t)p0 * (size_t)pm;   /* rows p0.. of A_t^T */
                    } else {
                        ap[t] = a_t;
                        if (kk != k) {   /* contiguous pm x kk block of A_t */
                            int8_t *dst = Ablkb + (size_t)t * (size_t)pm * (size_t)kbe;
                            for (long i = 0; i < pm; i++)
                                memcpy(dst + (size_t)i * kk, a_t + (size_t)i * k + p0, (size_t)kk);
                            ap[t] = dst;
                        }
                    }
                    bp[t] = Br + (size_t)t * pb + (size_t)p0 * n;
                    cp[t] = Cbb + (size_t)t * pcp;
                    acc[t] = Cr + (size_t)t * pcp;
                }
                ts = now();
                const int brc = be->batch(nmod, pm, n, kk, ap, bp, cp, be->ctx);
                {
                    const double te = now();
                    st->t_products += te - ts;
                    ev_add(tr, OZ2_EV_PRODUCTS, panel, p0, ts, te);
                }
                if (brc != 0) {
                    rc = OZ2_EBACKEND;
                    break;
                }
                st->int8_products += nmod;
                if (check) {
                    ts = now();
                    for (int t = 0; t < nmod; t++)
                        for (long i = 0; i < pm; i++)
                            for (int j = 0; j < n; j++) {
                                int64_t s = 0;
                                for (long p = 0; p < kk; p++)
                                    s += (int64_t)AEL(ap[t], i, p, kk) * bp[t][(size_t)p * n + j];
                                if (s != (int64_t)cp[t][(size_t)i * n + j])
                                    st->int64_mismatches++;
                            }
                    st->t_check += now() - ts;
                }
                ts = now();
                run_reduce(&P, sg, acc, cp, mods, nmod, pcp);
                {
                    const double te = now();
                    st->t_reduce += te - ts;
                    ev_add(tr, OZ2_EV_REDUCE, panel, p0, ts, te);
                }
            }
        }

        /* lines 6-7: one INT8 product per modulus (K blocks), reduced mod m_t */
        for (int t = 0; t < nmod && rc == OZ2_OK && !be->batch; t++) {
            const int32_t mt = oz2_moduli[t];
            const int8_t *a_t = Ar + (size_t)t * pap, *bt = Br + (size_t)t * pb;
            int32_t *ct = Cr + (size_t)t * pcp;
            memset(ct, 0, sizeof(int32_t) * pcp);
            for (long p0 = 0; p0 < k && rc == OZ2_OK; p0 += kbe) {
                const long kk = (k - p0 < kbe) ? k - p0 : kbe;
                const int8_t *ablk = a_t;
                if (at) {
                    ablk = a_t + (size_t)p0 * (size_t)pm;
                } else if (kk != k) {   /* contiguous pm x kk block of A_t */
                    for (long i = 0; i < pm; i++)
                        memcpy(Ablk + (size_t)i * kk, a_t + (size_t)i * k + p0, (size_t)kk);
                    ablk = Ablk;
                }
                memset(Cb, 0, sizeof(int32_t) * pcp);
                ts = now();
                const int brc = be->fn(pm, n, kk, 1, ablk, bt + (size_t)p0 * n, Cb, n, be->ctx);
                {
                    const double te = now();
                    st->t_products += te - ts;
                    ev_add(tr, OZ2_EV_PRODUCTS, panel, p0, ts, te);
                }
                if (brc != 0) {
                    rc = OZ2_EBACKEND;
                    break;
                }
                st->int8_products++;
                if (check) {
                    ts = now();
                    for (long i = 0; i < pm; i++)
                        for (int j = 0; j < n; j++) {
                            int64_t s = 0;
                            for (long p = 0; p < kk; p++)
                                s += (int64_t)AEL(ablk, i, p, kk) * bt[(size_t)(p0 + p) * n + j];
                            if (s != (int64_t)Cb[(size_t)i * n + j])
                                st->int64_mismatches++;
                        }
                    st->t_check += now() - ts;
                }
                ts = now();
                {
                    int32_t *acc1[1] = {ct}, *prod1[1] = {Cb};
                    run_reduce(&P, sg, acc1, prod1, &mt, 1, pcp);
                }
                {
                    const double te = now();
                    st->t_reduce += te - ts;
                    ev_add(tr, OZ2_EV_REDUCE, panel, p0, ts, te);
                }
            }
        }
#undef AEL
        if (rc == OZ2_OK && check && st->int64_mismatches)
            rc = OZ2_EINT64;

        /* lines 8-10: exact CRT and scaling back, rows in parallel */
        if (rc == OZ2_OK) {
            ts = now();
            run_crt(&P, sg, Cr, pcp, nmod, n, pm, sA + i0, sB, C + (size_t)i0 * n,
                    Clo ? Clo + (size_t)i0 * n : NULL);
            const double te = now();
            st->t_reconstruct += te - ts;
            ev_add(tr, OZ2_EV_RECONSTRUCT, panel, 0, ts, te);
        }
    }
    st->t_total = now() - t0;
    free(sA); free(sB); free(Br); free(Ar); free(Cr); free(Cb); free(Ablk); free(Cbb); free(Ablkb);
    return rc;
}

int oz2_gemm_stages(int m, int n, int k, const double *A, const double *B, double *C, int nmod,
                    const oz2_options *opt, oz2_stats *st, const int32_t *shiftA,
                    const int32_t *shiftB, const oz2_stages *stages)
{
    return gemm_core(m, n, k, A, B, C, NULL, nmod, opt, st, shiftA, shiftB, stages);
}

int oz2_gemm_dd(int m, int n, int k, const double *A, const double *B, double *C_hi, double *C_lo,
                int nmod, const oz2_options *opt, oz2_stats *st, const oz2_stages *stages)
{
    if (!C_lo)
        return OZ2_EINVAL;
    return gemm_core(m, n, k, A, B, C_hi, C_lo, nmod, opt, st, NULL, NULL, stages);
}
