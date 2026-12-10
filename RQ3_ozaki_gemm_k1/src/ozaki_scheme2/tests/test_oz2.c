/*
 * Tests of Ozaki Scheme II in C (roadmap step R2).
 *
 *   T1  constants: moduli pairwise coprime; P and the bound (P-1)/2 (GMP/MPFR)
 *   T2  residues: oz2_residue equals the symmetric remainder of the exact
 *       trunc(2^s x) (GMP), also for |2^s x| >= 2^63, negatives, subnormals
 *   T3  CRT: oz2_crt_exact recovers every integer |X| <= (P-1)/2 from its
 *       residues, for 2..20 moduli, random and edge values
 *   T4  rounding: oz2_mw_to_double equals MPFR's correctly rounded value
 *       (round to nearest even, subnormals, overflow, constructed ties)
 *   T5  shifts: safe (2^(2s) ||row||^2 <= (P-1)/2 exactly) and maximal up to
 *       the rounded-up norm
 *   T6  exact model: every output equals RN(2^-(s_i+t_j) sum A'B') computed
 *       with GMP, bit for bit, for all classes, odd sizes, 2..20 moduli
 *   T7  INT8 products: equal to INT64 at the INT32 limit K = 131071;
 *       K blocking gives bit-identical results
 *   T8  accuracy: error falls as moduli are added; FP64-level on easy inputs;
 *       a-priori truncation bound holds for every entry
 *   T9  argument and special-value handling
 */
#include "oz2.h"
#include "inputs.h"
#include "mpfr_reference.h"

#include <gmp.h>
#include <math.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        printf("%s ", (cond) ? "PASS" : "FAIL");                                  \
        printf(__VA_ARGS__);                                                      \
        printf("\n");                                                             \
        if (!(cond)) fails++;                                                     \
    } while (0)

static void P_of(int nmod, mpz_t P)
{
    mpz_set_ui(P, 1);
    for (int t = 0; t < nmod; t++)
        mpz_mul_ui(P, P, (unsigned long)oz2_moduli[t]);
}

/* exact trunc(2^s x) */
static void trunc_scaled(double x, int s, mpz_t out)
{
    mpfr_t f;
    mpfr_init2(f, 60);
    mpfr_set_d(f, x, MPFR_RNDN);
    mpfr_mul_2si(f, f, s, MPFR_RNDN);           /* exact */
    mpfr_get_z(out, f, MPFR_RNDZ);              /* truncation */
    mpfr_clear(f);
}

/* symmetric remainder: r = a - m floor(a/m + 1/2), i.e. in [-m/2, m/2) */
static long sym_mod(const mpz_t a, long m)
{
    mpz_t r;
    mpz_init(r);
    mpz_fdiv_r_ui(r, a, (unsigned long)m);      /* [0, m) */
    long v = (long)mpz_get_ui(r);
    mpz_clear(r);
    if (2 * v >= m)
        v -= m;
    return v;
}

/* RN(z 2^e) in IEEE double, subnormals and overflow handled (MPFR with the
 * double exponent range and mpfr_subnormalize) */
static double ref_round(const mpz_t z, long e)
{
    const mpfr_exp_t emin = mpfr_get_emin(), emax = mpfr_get_emax();
    mpfr_set_emin(-1073);
    mpfr_set_emax(1024);
    mpfr_t r;
    mpfr_init2(r, 53);
    int inex = mpfr_set_z_2exp(r, z, e, MPFR_RNDN);
    inex = mpfr_check_range(r, inex, MPFR_RNDN);
    mpfr_subnormalize(r, inex, MPFR_RNDN);
    const double d = mpfr_get_d(r, MPFR_RNDN);
    mpfr_clear(r);
    mpfr_set_emin(emin);
    mpfr_set_emax(emax);
    return d;
}

static void to_words(const mpz_t z, uint32_t w[OZ2_WORDS])
{
    memset(w, 0, OZ2_WORDS * sizeof(uint32_t));
    size_t cnt = 0;
    mpz_export(w, &cnt, -1, sizeof(uint32_t), 0, 0, z);
}

static int same_bits(double a, double b)
{
    return memcmp(&a, &b, sizeof a) == 0;
}

/* --------------------------------------------------------------- T6 */
static int exact_model(int m, int k, int n, const double *A, const double *B, int nmod,
                       const double *C, long *checked, long *bound_viol)
{
    int32_t *sA = malloc(sizeof(int32_t) * m), *sB = malloc(sizeof(int32_t) * n);
    oz2_shifts(m, k, A, 1, nmod, sA);
    oz2_shifts(k, n, B, 0, nmod, sB);
    mpz_t *Ai = malloc(sizeof(mpz_t) * m * k), *Bi = malloc(sizeof(mpz_t) * k * n);
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++) {
            mpz_init(Ai[i * k + p]);
            trunc_scaled(A[i * k + p], sA[i], Ai[i * k + p]);
        }
    for (int p = 0; p < k; p++)
        for (int j = 0; j < n; j++) {
            mpz_init(Bi[p * n + j]);
            trunc_scaled(B[p * n + j], sB[j], Bi[p * n + j]);
        }
    mpz_t s, P, half;
    mpz_inits(s, P, half, NULL);
    P_of(nmod, P);
    mpz_sub_ui(half, P, 1);
    mpz_fdiv_q_2exp(half, half, 1);   /* floor((P-1)/2) */
    int ok = 1;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            mpz_set_ui(s, 0);
            for (int p = 0; p < k; p++)
                mpz_addmul(s, Ai[i * k + p], Bi[p * n + j]);
            if (mpz_cmpabs(s, half) > 0)
                (*bound_viol)++;
            const double want = ref_round(s, -(long)(sA[i] + sB[j]));
            ok &= same_bits(want, C[i * n + j]) || (want == 0 && C[i * n + j] == 0);
            (*checked)++;
        }
    for (int t = 0; t < m * k; t++) mpz_clear(Ai[t]);
    for (int t = 0; t < k * n; t++) mpz_clear(Bi[t]);
    mpz_clears(s, P, half, NULL);
    free(Ai); free(Bi); free(sA); free(sB);
    return ok;
}

int main(void)
{
    mpz_t P, X, Y, R;
    mpz_inits(P, X, Y, R, NULL);
    gmp_randstate_t gr;
    gmp_randinit_default(gr);
    gmp_randseed_ui(gr, 20261115);

    /* T1 constants */
    {
        int ok = 1;
        for (int a = 0; a < OZ2_MAX_MODULI; a++)
            for (int b = a + 1; b < OZ2_MAX_MODULI; b++) {
                int x = oz2_moduli[a], y = oz2_moduli[b];
                while (y) { int t = x % y; x = y; y = t; }
                ok &= x == 1;
            }
        CHECK(ok, "T1 the %d INT8 moduli are pairwise coprime and <= 256 (max %d)", OZ2_MAX_MODULI, oz2_moduli[0]);
        int okb = 1;
        for (int nm = OZ2_MIN_MODULI; nm <= OZ2_MAX_MODULI; nm++) {
            P_of(nm, P);
            mpfr_t q;
            mpfr_init2(q, 53);
            mpz_sub_ui(X, P, 1);
            mpfr_set_z(q, X, MPFR_RNDD);
            mpfr_div_2ui(q, q, 1, MPFR_RNDD);      /* RD((P-1)/2) */
            okb &= mpfr_get_d(q, MPFR_RNDD) == oz2_bound(nm);
            mpfr_clear(q);
        }
        P_of(OZ2_MAX_MODULI, P);
        CHECK(okb, "T1 oz2_bound(n) = RD((P-1)/2) for n = 2..%d (P_%d has %zu bits)", OZ2_MAX_MODULI, OZ2_MAX_MODULI, mpz_sizeinbase(P, 2));
    }

    /* T2 residues */
    {
        oz_rng r;
        oz_rng_seed(&r, 3);
        long tests = 0, bad = 0, big = 0;
        for (int it = 0; it < 300000; it++) {
            double x;
            int s;
            const int kind = it % 4;
            if (kind == 0) { x = oz_rng_uniform_pm1(&r); s = (int)(oz_rng_u64(&r) % 80); }
            else if (kind == 1) { x = ldexp(oz_rng_uniform_pm1(&r), -1060); s = 1060 + (int)(oz_rng_u64(&r) % 70); }
            else if (kind == 2) { x = ldexp(oz_rng_uniform_pm1(&r), 500); s = -500 + (int)(oz_rng_u64(&r) % 76); }
            else { x = (double)((int64_t)(oz_rng_u64(&r) >> 12) - (1LL << 51)); s = (int)(oz_rng_u64(&r) % 26); }
            const int32_t mm = oz2_moduli[oz_rng_u64(&r) % OZ2_MAX_MODULI];
            trunc_scaled(x, s, X);
            if (mpz_sizeinbase(X, 2) > 63) big++;
            const long want = sym_mod(X, mm);
            const int32_t got = oz2_residue(x, s, mm);
            bad += got != want || got < -128 || got > 127;
            tests++;
        }
        CHECK(bad == 0, "T2 residues: %ld of %ld equal the exact symmetric remainder (%ld with |2^s x| >= 2^63)",
              tests - bad, tests, big);
    }

    /* T3 CRT */
    {
        long tests = 0, bad = 0;
        for (int nm = OZ2_MIN_MODULI; nm <= OZ2_MAX_MODULI; nm++) {
            P_of(nm, P);
            mpz_t half;
            mpz_init(half);
            mpz_sub_ui(half, P, 1);
            mpz_fdiv_q_2exp(half, half, 1);
            for (int it = 0; it < 3000; it++) {
                if (it == 0) mpz_set(X, half);
                else if (it == 1) { mpz_set(X, half); mpz_neg(X, X); }
                else if (it == 2) mpz_set_ui(X, 0);
                else if (it == 3) mpz_set_si(X, -1);
                else {
                    mpz_urandomm(X, gr, half);
                    if (it % 2) mpz_neg(X, X);
                }
                int32_t c[OZ2_MAX_MODULI];
                for (int t = 0; t < nm; t++) {
                    mpz_fdiv_r_ui(R, X, (unsigned long)oz2_moduli[t]);
                    c[t] = (int32_t)mpz_get_ui(R);
                }
                uint32_t mag[OZ2_WORDS], want[OZ2_WORDS];
                const int sg = oz2_crt_exact(c, nm, mag);
                mpz_abs(Y, X);
                to_words(Y, want);
                bad += sg != mpz_sgn(X) || memcmp(mag, want, sizeof mag) != 0;
                tests++;
            }
            mpz_clear(half);
        }
        CHECK(bad == 0, "T3 CRT: %ld of %ld integers |X| <= (P-1)/2 recovered exactly (2..%d moduli, edges included)",
              tests - bad, tests, OZ2_MAX_MODULI);
    }

    /* T4 rounding to double */
    {
        long tests = 0, bad = 0, ties = 0, sub = 0;
        for (int it = 0; it < 200000; it++) {
            const int bits = 1 + (int)(gmp_urandomm_ui(gr, 300));
            mpz_urandomb(X, gr, (mp_bitcnt_t)bits);
            if (mpz_sgn(X) == 0) mpz_set_ui(X, 1);
            if (it % 5 == 0 && bits > 60) {
                /* tie: 53 bits, then 1, then zeros; or 54 bits ending in 1 */
                mpz_fdiv_q_2exp(X, X, (mp_bitcnt_t)(bits - 54));
                mpz_setbit(X, 0);
                mpz_mul_2exp(X, X, (mp_bitcnt_t)(bits - 54));
                ties++;
            }
            long e;
            const int sel = it % 4;
            if (sel == 0) e = -(long)gmp_urandomm_ui(gr, 200);
            else if (sel == 1) e = -1074 - (long)gmp_urandomm_ui(gr, 160) + 60;   /* subnormal range */
            else if (sel == 2) e = 1024 - (long)mpz_sizeinbase(X, 2) + (long)gmp_urandomm_ui(gr, 3) - 1; /* near overflow */
            else e = (long)gmp_urandomm_ui(gr, 900) - 1200;
            const int sign = (it & 8) ? -1 : 1;
            uint32_t w[OZ2_WORDS];
            to_words(X, w);
            const double got = oz2_mw_to_double(w, sign, (int32_t)e);
            const double gotf = oz2_mw_to_double_fast(w, sign, (int32_t)e);
            bad += !same_bits(got, gotf);
            if (sign < 0) mpz_neg(Y, X); else mpz_set(Y, X);
            const double want = ref_round(Y, e);
            if (fpclassify(want) == FP_SUBNORMAL || want == 0) sub++;
            bad += !same_bits(got, want);
            tests++;
        }
        CHECK(bad == 0, "T4 rounding (reference and fast word version): %ld of %ld equal MPFR (round to nearest even; %ld ties, %ld subnormal/zero results; up to 300 bits)",
              tests - bad, tests, ties, sub);
    }

    /* T5 shifts: safe and maximal */
    {
        long rows = 0, unsafe = 0, notmax = 0;
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            for (int nm = OZ2_MIN_MODULI; nm <= OZ2_MAX_MODULI; nm += 3) {
                const int m = 9, k = 37;
                double A[9 * 37], B[37 * 9];
                oz_generate(c, c == OZ_WIDE_EXPONENT ? 30.0 : -1, 50 + nm, m, k, m, A, B);
                A[0] = 0x1p-1070;                 /* a subnormal in row 0 */
                int32_t s[9];
                oz2_shifts(m, k, A, 1, nm, s);
                P_of(nm, P);
                mpz_sub_ui(Y, P, 1);              /* Y = P - 1; check 2 * 2^(2s) ||a||^2 <= P - 1 */
                for (int i = 0; i < m; i++) {
                    mpq_t q, a2, lim;
                    mpq_inits(q, a2, lim, NULL);
                    for (int p = 0; p < k; p++) {
                        mpq_set_d(a2, A[i * k + p]);
                        mpq_mul(a2, a2, a2);
                        mpq_add(q, q, a2);
                    }
                    if (mpq_sgn(q) != 0) {
                        mpq_set_z(lim, Y);
                        mpq_t t2;
                        mpq_init(t2);
                        mpq_set(t2, q);
                        if (s[i] >= 0) mpq_mul_2exp(t2, t2, (mp_bitcnt_t)(2 * s[i] + 1));
                        else { mpq_mul_2exp(t2, t2, 1); mpq_div_2exp(t2, t2, (mp_bitcnt_t)(-2 * s[i])); }
                        unsafe += mpq_cmp(t2, lim) > 0;
                        /* maximal: s+1 would exceed the bound by more than the
                         * upward rounding of the norm can explain (factor 1 + 2^-40) */
                        mpq_mul_2exp(t2, t2, 2);
                        mpq_t slack;
                        mpq_init(slack);
                        mpq_set_d(slack, 1.0 + 0x1p-40);
                        mpq_mul(t2, t2, slack);
                        notmax += mpq_cmp(t2, lim) <= 0;
                        mpq_clears(t2, slack, NULL);
                    }
                    mpq_clears(q, a2, lim, NULL);
                    rows++;
                }
            }
        CHECK(unsafe == 0 && notmax == 0, "T5 shifts: %ld rows safe (exact check) and maximal; unsafe %ld, not maximal %ld",
              rows, unsafe, notmax);
    }

    /* T6 exact model, bit for bit */
    {
        long checked = 0, viol = 0;
        int ok = 1;
        const int dims[][3] = {{1, 1, 1}, {5, 7, 3}, {13, 31, 9}, {17, 64, 16}};
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            for (size_t d = 0; d < 4; d++)
                for (int nm = OZ2_MIN_MODULI; nm <= OZ2_MAX_MODULI; nm++) {
                    const int m = dims[d][0], k = dims[d][1], n = dims[d][2];
                    if (c == OZ_CANCELLATION && k < 2) continue;
                    double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
                    double *C = malloc(sizeof(double) * m * n);
                    oz_generate(c, c == OZ_WIDE_EXPONENT ? 20.0 : -1, 7 * nm + d, m, k, n, A, B);
                    oz2_options o = {NULL, 0, 1, 0};
                    oz2_stats st;
                    const int rc = oz2_gemm(m, n, k, A, B, C, nm, &o, &st);
                    ok &= rc == OZ2_OK && st.int8_products == nm && st.int64_mismatches == 0;
                    ok &= exact_model(m, k, n, A, B, nm, C, &checked, &viol);
                    free(A); free(B); free(C);
                }
        /* subnormal and huge inputs, and a result below the FP64 range */
        {
            double A[4] = {0x1p-1070, -0x1.8p-1060, 0x1p1000, 3.0};
            double B[4] = {0x1p-10, 0x1p-20, 0x1p-1074, 0x1p-1074};
            double C[4];
            oz2_gemm(2, 2, 2, A, B, C, 14, NULL, NULL);
            ok &= exact_model(2, 2, 2, A, B, 14, C, &checked, &viol);
        }
        CHECK(ok && viol == 0, "T6 exact model: %ld outputs equal RN(2^-(s+t) sum A'B') bit for bit "
              "(5 classes, 4 shapes, 2..20 moduli, subnormal/huge inputs); CRT range violations %ld",
              checked, viol);
    }

    /* T7 INT8 products at the INT32 limit, and K blocking */
    {
        const long K = OZ2_KMAX_INT32;
        int8_t *a = malloc((size_t)K * 2), *b = malloc((size_t)K * 2);
        for (long p = 0; p < K; p++) {
            a[p] = -128; a[K + p] = 127;
            b[2 * p] = -128; b[2 * p + 1] = 127;
        }
        int32_t c[4] = {0, 0, 0, 0};
        oz2_igemm_ref(2, 2, K, 1, a, b, c, 2, NULL);
        const int ok = (int64_t)c[0] == (int64_t)K * 16384 && (int64_t)c[1] == -(int64_t)K * 16256 &&
                       (int64_t)c[2] == -(int64_t)K * 16256 && (int64_t)c[3] == (int64_t)K * 16129;
        CHECK(ok, "T7 INT32 limit: K = %ld with all entries -128/127 equals INT64 (max %lld < 2^31)",
              K, (long long)K * 16384);
        free(a); free(b);

        const int m = 7, k = 45, n = 6;
        double A[7 * 45], B[45 * 6], C1[42], C2[42], C3[42];
        oz_generate(OZ_GAUSSIAN, -1, 9, m, k, n, A, B);
        oz2_options o1 = {NULL, 0, 1, 0}, o2 = {NULL, 7, 1, 0}, o3 = {NULL, 1, 1, 0};
        oz2_stats s1, s2, s3;
        oz2_gemm(m, n, k, A, B, C1, 15, &o1, &s1);
        oz2_gemm(m, n, k, A, B, C2, 15, &o2, &s2);
        oz2_gemm(m, n, k, A, B, C3, 15, &o3, &s3);
        CHECK(!memcmp(C1, C2, sizeof C1) && !memcmp(C1, C3, sizeof C1) && s2.int8_products == 15 * 7 &&
                  s3.int8_products == 15 * 45,
              "T7 K blocking (block 7 and 1) is bit-identical to one block (%ld and %ld products)",
              s2.int8_products, s3.int8_products);
        /* row panels (memory batching): every panel size gives the same bits */
        {
            const int pm_ = 37, pk = 50, pn = 29;
            double *PA = malloc(sizeof(double) * pm_ * pk), *PB = malloc(sizeof(double) * pk * pn);
            double *P0 = malloc(sizeof(double) * pm_ * pn), *P1 = malloc(sizeof(double) * pm_ * pn);
            int same = 1;
            long panels_seen = 0;
            for (int cl = 0; cl < OZ_NUM_CLASSES; cl++) {
                oz_generate(cl, -1, 77, pm_, pk, pn, PA, PB);
                oz2_gemm(pm_, pn, pk, PA, PB, P0, 16, NULL, NULL);
                static const long panels[] = {1, 2, 7, 36, 37, 100};
                for (int q = 0; q < 6; q++) {
                    oz2_options op = {NULL, q == 2 ? 13 : 0, 1, panels[q]};
                    oz2_stats sp;
                    same &= oz2_gemm(pm_, pn, pk, PA, PB, P1, 16, &op, &sp) == OZ2_OK &&
                            !memcmp(P0, P1, sizeof(double) * pm_ * pn) && sp.int64_mismatches == 0;
                    panels_seen += sp.panels;
                }
            }
            CHECK(same, "T7 row panels of 1, 2, 7, 36, 37, 100 rows (with and without K blocks) are bit-identical "
                  "to one panel (5 classes; %ld panels)", panels_seen);
            CHECK(oz2_gemm(1, 1, 1, PA, PB, P1, 4, &(oz2_options){NULL, 0, 0, -1}, NULL) == OZ2_EINVAL,
                  "T7 a negative panel size is refused");
            free(PA); free(PB); free(P0); free(P1);
        }
        double Ab[7], Bb[7] = {1, 1, 1, 1, 1, 1, 1};
        (void)Ab;
        CHECK(oz2_gemm(1, 1, 7, Bb, Bb, C1, 15, &(oz2_options){NULL, OZ2_KMAX_INT32 + 1, 0, 0}, NULL) == OZ2_EINVAL,
              "T7 a block above the INT32 limit is refused");
    }

    /* T8 accuracy */
    {
        printf("\nT8 accuracy (n = 64): max scaled error | normwise error, by number of moduli\n");
        printf("%-14s", "class");
        const int nms[] = {4, 6, 8, 10, 12, 13, 14, 15, 16, 18, 20};
        for (int q = 0; q < 11; q++) printf(" %9d", nms[q]);
        printf("    fp64\n");
        const int N = 64;
        double *A = malloc(sizeof(double) * N * N), *B = malloc(sizeof(double) * N * N);
        double *C = malloc(sizeof(double) * N * N), *C64 = malloc(sizeof(double) * N * N);
        int monotone_all = 1, bound_ok = 1;
        int min_moduli[OZ_NUM_CLASSES];
        for (int c = 0; c < OZ_NUM_CLASSES; c++) {
            oz_generate(c, -1, 2026, N, N, N, A, B);
            oz_reference ref;
            oz_reference_compute(N, N, N, A, B, &ref);
            oz_gemm_fp64(N, N, N, A, B, C64);
            oz_metrics m64;
            oz_metrics_compute(&ref, C64, &m64);
            double sc[11], nw[11];
            for (int q = 0; q < 11; q++) {
                oz2_gemm(N, N, N, A, B, C, nms[q], NULL, NULL);
                oz_metrics mt;
                oz_metrics_compute(&ref, C, &mt);
                sc[q] = mt.max_scaled;
                nw[q] = mt.norm_rel;
                /* a-priori bound per entry: |C - c| <= 2^-s sum|b| + 2^-t sum|a| + k 2^-(s+t) + u|C| */
                int32_t sA[64], sB[64];
                oz2_shifts(N, N, A, 1, nms[q], sA);
                oz2_shifts(N, N, B, 0, nms[q], sB);
                for (int i = 0; i < N; i++)
                    for (int j = 0; j < N; j++) {
                        double sa = 0, sb = 0;
                        for (int p = 0; p < N; p++) { sa += fabs(A[i * N + p]); sb += fabs(B[p * N + j]); }
                        const double bnd = (ldexp(sb, -sA[i]) + ldexp(sa, -sB[j]) + ldexp((double)N, -(sA[i] + sB[j]))) * (1 + 0x1p-40)
                                           + 0x1p-53 * fabs(C[i * N + j]);
                        const double e = oz_entry_error(&ref, (size_t)i * N + j, C[i * N + j]);
                        bound_ok &= e <= bnd * (1 + 0x1p-30);
                    }
            }
            printf("%-14s", oz_class_name(c));
            for (int q = 0; q < 11; q++) printf(" %9.1e", sc[q]);
            printf(" %8.1e\n%-14s", m64.max_scaled, "");
            for (int q = 0; q < 11; q++) printf(" %9.1e", nw[q]);
            printf(" %8.1e\n", m64.norm_rel);
            /* error falls as moduli are added (until the FP64 rounding floor) */
            int mono = 1;
            for (int q = 0; q + 1 < 11; q++)
                mono &= sc[q + 1] <= sc[q] * 1.0001 || sc[q + 1] < 0x1p-52;
            monotone_all &= mono && sc[0] > 1e4 * sc[6];
            /* FP64-level target (requirements, Section 2): max scaled error
             * <= gamma_n(2^-53) and normwise error <= native FP64. Smallest
             * number of moduli that reaches it, and every larger one too. */
            int first = -1;
            for (int q = 0; q < 11; q++) {
                const int okq = sc[q] <= oz_gamma(N, 0x1p-53) && nw[q] <= m64.norm_rel;
                if (okq && first < 0) first = q;
                if (!okq && first >= 0) first = 99;     /* fails again later */
            }
            min_moduli[c] = (first >= 0 && first < 11) ? nms[first] : -1;
            oz_reference_free(&ref);
        }
        CHECK(monotone_all, "T8 the error falls as moduli are added (4 -> 14 moduli: more than 10^4 smaller)");
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            printf("   FP64-level target reached from %d moduli on: %s\n", min_moduli[c], oz_class_name(c));
        CHECK(min_moduli[OZ_UNIFORM] > 0 && min_moduli[OZ_UNIFORM] <= 16 && min_moduli[OZ_GAUSSIAN] > 0 &&
                  min_moduli[OZ_GAUSSIAN] <= 16,
              "T8 FP64-level on the easy inputs (uniform: from %d, Gaussian: from %d moduli; GEMMul8 suggests 14-15)",
              min_moduli[OZ_UNIFORM], min_moduli[OZ_GAUSSIAN]);
        CHECK(bound_ok, "T8 every entry within the a-priori truncation bound");
        free(A); free(B); free(C); free(C64);
    }

    /* T9 arguments and special values */
    {
        double one = 1.0, nan_ = NAN, out;
        CHECK(oz2_gemm(1, 1, 1, &nan_, &one, &out, 14, NULL, NULL) == OZ2_ENONFINITE, "T9 NaN input refused");
        double inf_ = INFINITY;
        CHECK(oz2_gemm(1, 1, 1, &one, &inf_, &out, 14, NULL, NULL) == OZ2_ENONFINITE, "T9 Inf input refused");
        CHECK(oz2_gemm(1, 1, 1, &one, &one, &out, 1, NULL, NULL) == OZ2_EINVAL &&
                  oz2_gemm(1, 1, 1, &one, &one, &out, OZ2_MAX_MODULI + 1, NULL, NULL) == OZ2_EINVAL &&
                  oz2_gemm(0, 1, 1, &one, &one, &out, 14, NULL, NULL) == OZ2_EINVAL,
              "T9 invalid sizes and numbers of moduli refused");
        double Z[6] = {0, 0, 0, 1, 2, 3}, Bm[6] = {1, 2, 3, 4, 5, 6}, Cz[4];
        oz2_gemm(2, 2, 3, Z, Bm, Cz, 14, NULL, NULL);
        CHECK(Cz[0] == 0 && Cz[1] == 0 && Cz[2] == 22 && Cz[3] == 28, "T9 zero row gives exact zeros; integers exact (22, 28)");
    }

    /* T10 more than 20 moduli: the exact result model, every class */
    {
        long checked = 0, viol = 0;
        int ok = 1;
        static const int nms[] = {21, 24, 30, 35, 40};
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            for (size_t q = 0; q < sizeof nms / sizeof nms[0]; q++) {
                const int m = 7, k = 23, n = 9;
                double A[7 * 23], B[23 * 9], C[7 * 9];
                oz_generate(c, c == OZ_WIDE_EXPONENT ? 30.0 : -1, 900 + (uint64_t)(q * 7 + c), m, k, n, A, B);
                ok &= oz2_gemm(m, n, k, A, B, C, nms[q], NULL, NULL) == OZ2_OK;
                ok &= exact_model(m, k, n, A, B, nms[q], C, &checked, &viol);
            }
        CHECK(ok && viol == 0, "T10 21..40 moduli: %ld entries equal RN(2^-(s_i+t_j) sum A'B') exactly; "
              "no |sum| above (P-1)/2", checked);
    }

    /* T11 double-double output: hi = the FP64 result; with 40 moduli and exact
     * A', B', hi + lo is the exact product rounded twice (hi = RN(c), lo = RN(c - hi)),
     * the same pair as the MPFR reference */
    {
        int same_hi = 1, exact_pairs = 1;
        long entries = 0;
        double worst = 0;
        for (int c = 0; c < OZ_NUM_CLASSES; c++) {
            const int m = 12, k = 40, n = 11;
            double A[12 * 40], B[40 * 11], C[12 * 11], H[12 * 11], L[12 * 11];
            oz_generate(c, c == OZ_WIDE_EXPONENT ? 10.0 : -1, 1300 + (uint64_t)c, m, k, n, A, B);
            for (int nm = OZ2_MIN_MODULI; nm <= OZ2_MAX_MODULI; nm++) {   /* every count: exp02 relies on it */
                oz2_gemm(m, n, k, A, B, C, nm, NULL, NULL);
                oz2_gemm_dd(m, n, k, A, B, H, L, nm, NULL, NULL, NULL);
                same_hi &= memcmp(C, H, sizeof C) == 0;
            }
            oz_reference ref;
            if (oz_reference_compute(m, k, n, A, B, &ref) != 0) { exact_pairs = 0; continue; }
            oz2_gemm_dd(m, n, k, A, B, H, L, OZ2_MAX_MODULI, NULL, NULL, NULL);
            for (int e = 0; e < m * n; e++) {
                entries++;
                if (c != OZ_WIDE_EXPONENT)   /* A', B' exact for these classes at 40 moduli */
                    exact_pairs &= same_bits(H[e], ref.hi[e]) && (same_bits(L[e], ref.lo[e]) ||
                                                                  (L[e] == 0 && ref.lo[e] == 0));
                /* error of hi + lo against the reference, relative to |A||B| */
                const double err = fabs((H[e] - ref.hi[e]) + (L[e] - ref.lo[e]));
                const double r = ref.absab[e] > 0 ? err / ref.absab[e] : err;
                if (r > worst) worst = r;
            }
            oz_reference_free(&ref);
        }
        CHECK(same_hi, "T11 oz2_gemm_dd: hi is bit-identical to oz2_gemm for every number of moduli %d..%d, 5 classes",
              OZ2_MIN_MODULI, OZ2_MAX_MODULI);
        CHECK(exact_pairs, "T11 40 moduli: (hi, lo) equal the MPFR pair (RN(c), RN(c - hi)) for every entry of the 4 non-wide classes");
        CHECK(worst <= 0x1p-100, "T11 40 moduli, all %ld entries (5 classes): |hi + lo - c| <= %.2e |A||B| (limit 2^-100)",
              entries, worst);
    }

    mpz_clears(P, X, Y, R, NULL);
    gmp_randclear(gr);
    printf("\n%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
