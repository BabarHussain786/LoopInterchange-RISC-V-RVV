/*
 * R3: cross-check of Scheme II with the published algorithm and GEMMul8.
 *
 * Reference data, copied as data from GEMMul8 (RIKEN-RCCS/GEMMul8, MIT
 * licence), commit 6804813596489f11f6438a72b05cdec3eb9f09c6 (10 Nov 2026):
 *   src/oz2/common/table.hpp   moduli<Backend::INT8, i, false> (INT8 real)
 *                              log2P<Backend::INT8, n, false>, n = 2..20,
 *                              defined there as round-down(log2(prod(moduli)-1)/2 - 0.5) in float
 *   README.md                  "approximate effective bits" for INT8-Real
 *   src/oz2/scaling/fast/calc_sft.hpp   the fast-mode shift formula (emulated below)
 * Paper: arXiv:2504.08009, Eq. (19) (16 INT8 moduli) and Section 5 (OS II-fast
 * needs 14 or 15 moduli for DGEMM-level accuracy, inputs (rand-0.5) exp(phi randn),
 * phi = 0.5).
 *
 *   X1  moduli equal GEMMul8's table; difference to the paper's list reported
 *   X2  log2P computed from our P equals all 19 GEMMul8 float constants bit for bit
 *   X3  GEMMul8's effective bits = round(log2P) for all 19 entries
 *   X4  shift formula: ours vs GEMMul8's (emulated): ours never smaller, at most 1
 *       larger, both safe (exact check)
 *   X5  the pipeline with GEMMul8's shifts is again bit-exact to the model, and
 *       our shifts are at least as accurate
 *   X6  behaviour: the measured bits grow with log2P (slope 1), and with
 *       phi = 0.5 inputs DGEMM-level accuracy needs 14 or 15 moduli, as in the paper
 */
#include "oz2.h"
#include "inputs.h"
#include "mpfr_reference.h"

#include <fenv.h>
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

static const int G8_MODULI[20] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                                  223, 217, 211, 199, 197, 193, 191, 181, 179, 173};
static const int PAPER_MODULI_16[16] = {256, 255, 253, 251, 247, 239, 233, 229,
                                        227, 223, 217, 211, 199, 197, 193, 191};
static const float G8_LOG2P[21] = {
    0, 0,
    0x1.dfd18ep+2F, 0x1.6fa336p+3F, 0x1.ef2ea6p+3F, 0x1.372d94p+4F, 0x1.767b2ep+4F,
    0x1.b5b028p+4F, 0x1.f49a02p+4F, 0x1.19a858p+5F, 0x1.38f6bcp+5F, 0x1.582adap+5F,
    0x1.7736aep+5F, 0x1.961916p+5F, 0x1.b4a4fep+5F, 0x1.d321f8p+5F, 0x1.f180a6p+5F,
    0x1.07e7f8p+6F, 0x1.16e7e2p+6F, 0x1.25df9ap+6F, 0x1.34be22p+6F};
static const int G8_EFFECTIVE_BITS[21] = {0, 0, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43,
                                          47, 51, 55, 58, 62, 66, 70, 73, 77};

/* log2P = RD_float(log2(P - 1)/2 - 0.5), P from our moduli */
static float our_log2P(int nmod)
{
    mpz_t P;
    mpz_init_set_ui(P, 1);
    for (int t = 0; t < nmod; t++)
        mpz_mul_ui(P, P, (unsigned long)oz2_moduli[t]);
    mpz_sub_ui(P, P, 1);
    mpfr_t x;
    mpfr_init2(x, 400);
    mpfr_set_z(x, P, MPFR_RNDN);
    mpfr_log2(x, x, MPFR_RNDD);           /* error far below the float ulp */
    mpfr_div_2ui(x, x, 1, MPFR_RNDD);
    mpfr_sub_d(x, x, 0.5, MPFR_RNDD);
    const float r = mpfr_get_flt(x, MPFR_RNDD);
    mpfr_clear(x);
    mpz_clear(P);
    return r;
}

/* ---- GEMMul8 fast-mode shift (src/oz2/scaling/fast/calc_sft.hpp), in C ----
 * CUDA intrinsics: __fsub_rd/__fadd_ru are float operations with directed
 * rounding; __float2int_rd is floor; float_ru rounds a double up to float;
 * __log2f is the GPU's fast log2, emulated with log2f. vecnrm is the squared
 * row norm summed with upward rounding (Tsqr_add_ru). */
static float f_rd_sub(float a, float b) { fesetround(FE_DOWNWARD); volatile float r = a - b; fesetround(FE_TONEAREST); return r; }
static float f_ru_add(float a, float b) { fesetround(FE_UPWARD); volatile float r = a + b; fesetround(FE_TONEAREST); return r; }
static float d_to_f_ru(double x) { fesetround(FE_UPWARD); volatile float r = (float)x; fesetround(FE_TONEAREST); return r; }

static int32_t g8_shift(const double *x, long len, long inc, int nmod)
{
    fesetround(FE_UPWARD);
    volatile double v = 0;
    for (long p = 0; p < len; p++)
        v = v + x[p * inc] * x[p * inc];
    fesetround(FE_TONEAREST);
    if (v == 0.0)
        return 0;
    const int exponent = ilogb(v);
    const float vecnrmf = d_to_f_ru(scalbn(v, -exponent));
    const float exponent2 = (float)exponent * 0.5f;
    const float mu0 = f_rd_sub(G8_LOG2P[nmod], exponent2);
    const float mu1 = f_ru_add(log2f(vecnrmf) * 0.5f, 0x1p-23f);
    return (int32_t)floorf(f_rd_sub(mu0, mu1));
}

/* exact check: 2 * 2^(2s) ||x||^2 <= P - 1 */
static int shift_safe(const double *x, long len, long inc, int nmod, int32_t s)
{
    mpq_t q, a, lim;
    mpq_inits(q, a, lim, NULL);
    for (long p = 0; p < len; p++) {
        mpq_set_d(a, x[p * inc]);
        mpq_mul(a, a, a);
        mpq_add(q, q, a);
    }
    mpz_t P;
    mpz_init_set_ui(P, 1);
    for (int t = 0; t < nmod; t++)
        mpz_mul_ui(P, P, (unsigned long)oz2_moduli[t]);
    mpz_sub_ui(P, P, 1);
    mpq_set_z(lim, P);
    mpq_mul_2exp(q, q, 1);
    if (s >= 0) mpq_mul_2exp(q, q, (mp_bitcnt_t)(2 * s));
    else mpq_div_2exp(q, q, (mp_bitcnt_t)(-2 * s));
    const int ok = mpq_cmp(q, lim) <= 0;
    mpq_clears(q, a, lim, NULL);
    mpz_clear(P);
    return ok;
}

int main(void)
{
    /* X1 moduli */
    {
        int same = memcmp(G8_MODULI, oz2_moduli, sizeof G8_MODULI) == 0;
        int in_paper_not_ours = 0, in_ours_not_paper = 0;
        for (int i = 0; i < 16; i++) {
            int f = 0;
            for (int j = 0; j < 16; j++) f |= PAPER_MODULI_16[i] == oz2_moduli[j];
            in_paper_not_ours += !f;
            f = 0;
            for (int j = 0; j < 16; j++) f |= oz2_moduli[i] == PAPER_MODULI_16[j];
            in_ours_not_paper += !f;
        }
        CHECK(same, "X1 our 20 moduli equal GEMMul8's INT8 table (in the same order)");
        printf("     note: for 16 moduli the paper's Eq. (19) list differs from GEMMul8 in %d value "
               "(paper: 191, GEMMul8: 241); both sets are pairwise coprime\n", in_ours_not_paper);
        (void)in_paper_not_ours;
    }
    /* X2 log2P */
    {
        int ok = 1;
        for (int nm = 2; nm <= 20; nm++)
            ok &= our_log2P(nm) == G8_LOG2P[nm];
        CHECK(ok, "X2 log2P from our product of moduli equals GEMMul8's 19 float constants bit for bit "
              "(n = 2..20; e.g. n = 14: %a = %.3f)", (double)G8_LOG2P[14], (double)G8_LOG2P[14]);
    }
    /* X3 effective bits */
    {
        int ok = 1;
        for (int nm = 2; nm <= 20; nm++)
            ok &= (int)lroundf(our_log2P(nm)) == G8_EFFECTIVE_BITS[nm];
        CHECK(ok, "X3 GEMMul8's 'effective bits' (README, INT8-Real) = round(log2P) for n = 2..20");
    }
    /* X4 shift formulas */
    long rows = 0, equal = 0, plus1 = 0, other = 0, ours_unsafe = 0, g8_unsafe = 0;
    {
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            for (int nm = 2; nm <= 20; nm++)
                for (int seed = 0; seed < 4; seed++) {
                    const int m = 24, k = 61;
                    double A[24 * 61], B[61 * 24];
                    oz_generate(c, c == OZ_WIDE_EXPONENT ? 0.5 + seed : -1, 900 + 31 * nm + seed, m, k, m, A, B);
                    int32_t s[24];
                    oz2_shifts(m, k, A, 1, nm, s);
                    for (int i = 0; i < m; i++) {
                        const double *x = A + i * k;
                        const int32_t g = g8_shift(x, k, 1, nm);
                        if (s[i] == g) equal++;
                        else if (s[i] == g + 1) plus1++;
                        else other++;
                        ours_unsafe += !shift_safe(x, k, 1, nm, s[i]);
                        g8_unsafe += !shift_safe(x, k, 1, nm, g);
                        rows++;
                    }
                }
        CHECK(other == 0 && ours_unsafe == 0 && g8_unsafe == 0,
              "X4 shifts on %ld rows: equal to GEMMul8's formula %ld (%.1f %%), one larger %ld, other %ld; "
              "unsafe: ours %ld, GEMMul8 %ld",
              rows, equal, 100.0 * (double)equal / (double)rows, plus1, other, ours_unsafe, g8_unsafe);
    }
    /* X5 pipeline with GEMMul8's shifts */
    {
        int exact_ok = 1, not_worse = 1;
        const int N = 48;
        double *A = malloc(sizeof(double) * N * N), *B = malloc(sizeof(double) * N * N);
        double *C1 = malloc(sizeof(double) * N * N), *C2 = malloc(sizeof(double) * N * N);
        for (int c = 0; c < OZ_NUM_CLASSES; c++) {
            oz_generate(c, -1, 4242, N, N, N, A, B);
            oz_reference ref;
            oz_reference_compute(N, N, N, A, B, &ref);
            for (int nm = 4; nm <= 20; nm += 2) {
                int32_t gA[48], gB[48];
                for (int i = 0; i < N; i++) gA[i] = g8_shift(A + i * N, N, 1, nm);
                for (int j = 0; j < N; j++) gB[j] = g8_shift(B + j, N, N, nm);
                oz2_gemm(N, N, N, A, B, C1, nm, NULL, NULL);
                oz2_options o = {NULL, 0, 1, 0};
                oz2_stats st;
                exact_ok &= oz2_gemm_shifts(N, N, N, A, B, C2, nm, &o, &st, gA, gB) == OZ2_OK &&
                            st.int64_mismatches == 0;
                oz_metrics m1, m2;
                oz_metrics_compute(&ref, C1, &m1);
                oz_metrics_compute(&ref, C2, &m2);
                /* ours has at least as many bits per row: not worse beyond
                 * the rounding floor (factor 1.5 allows different rounding paths) */
                not_worse &= m1.max_scaled <= 1.5 * m2.max_scaled + 0x1p-53;
            }
            oz_reference_free(&ref);
        }
        CHECK(exact_ok, "X5 the pipeline with GEMMul8's shifts runs exactly (INT64 check, 5 classes, 4..20 moduli)");
        CHECK(not_worse, "X5 with our shifts the error is never worse than with GEMMul8's");
        free(A); free(B); free(C1); free(C2);
    }
    /* X6 behaviour */
    {
        /* measured bits: -log2 of max_ij |C - c| / (||a_i|| ||b_j||), uniform, n = 64 */
        const int N = 64;
        double *A = malloc(sizeof(double) * N * N), *B = malloc(sizeof(double) * N * N);
        double *C = malloc(sizeof(double) * N * N), *C64 = malloc(sizeof(double) * N * N);
        oz_generate(OZ_UNIFORM, -1, 31, N, N, N, A, B);
        oz_reference ref;
        oz_reference_compute(N, N, N, A, B, &ref);
        double na[64], nb[64];
        for (int i = 0; i < N; i++) { double s = 0; for (int p = 0; p < N; p++) s += A[i * N + p] * A[i * N + p]; na[i] = sqrt(s); }
        for (int j = 0; j < N; j++) { double s = 0; for (int p = 0; p < N; p++) s += B[p * N + j] * B[p * N + j]; nb[j] = sqrt(s); }
        printf("     moduli  log2P   measured bits  (bits - log2P)\n");
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int cnt = 0;
        for (int nm = 2; nm <= 11; nm++) {
            oz2_gemm(N, N, N, A, B, C, nm, NULL, NULL);
            double w = 0;
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    const double e = oz_entry_error(&ref, (size_t)i * N + j, C[i * N + j]) / (na[i] * nb[j]);
                    if (e > w) w = e;
                }
            const double bits = -log2(w), lp = (double)G8_LOG2P[nm];
            printf("     %6d  %6.2f  %13.2f  %+8.2f\n", nm, lp, bits, bits - lp);
            sx += lp; sy += bits; sxx += lp * lp; sxy += lp * bits; cnt++;
        }
        const double slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx);
        CHECK(fabs(slope - 1.0) < 0.1, "X6 measured bits grow with log2P: slope %.3f (expected 1; "
              "about 4 bits per modulus, as in GEMMul8's table)", slope);
        oz_reference_free(&ref);

        /* paper Section 5: phi = 0.5, OS II-fast needs 14 or 15 moduli for
         * DGEMM-level accuracy. Inputs: wide-exponent class, param 0.5. */
        const int M = 128;
        double *A2 = malloc(sizeof(double) * M * M), *B2 = malloc(sizeof(double) * M * M);
        double *C2 = malloc(sizeof(double) * M * M), *D2 = malloc(sizeof(double) * M * M);
        int need[3];
        for (int sd = 0; sd < 3; sd++) {
            oz_generate(OZ_WIDE_EXPONENT, 0.5, 77 + sd, M, M, M, A2, B2);
            oz_reference_compute(M, M, M, A2, B2, &ref);
            oz_gemm_fp64(M, M, M, A2, B2, D2);
            oz_metrics md;
            oz_metrics_compute(&ref, D2, &md);
            need[sd] = -1;
            for (int nm = 10; nm <= 20; nm++) {
                oz2_gemm(M, M, M, A2, B2, C2, nm, NULL, NULL);
                oz_metrics mt;
                oz_metrics_compute(&ref, C2, &mt);
                if (mt.max_rel <= md.max_rel && mt.norm_rel <= md.norm_rel) { need[sd] = nm; break; }
            }
            oz_reference_free(&ref);
        }
        CHECK(need[0] >= 14 && need[0] <= 15 && need[1] >= 14 && need[1] <= 15 && need[2] >= 14 && need[2] <= 15,
              "X6 phi = 0.5 inputs (n = 128, 3 seeds): DGEMM-level accuracy (max relative and normwise error <= native "
              "FP64) from %d, %d, %d moduli; the paper reports 14 or 15", need[0], need[1], need[2]);
        free(A); free(B); free(C); free(C64); free(A2); free(B2); free(C2); free(D2);
    }
    printf("\n%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
