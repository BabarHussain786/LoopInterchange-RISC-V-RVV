/* Tests of the S2 reference and metrics, and the R1 check of native FP64/FP32
 * errors on all five input classes. */
#include "mpfr_reference.h"
#include "../input_generators/inputs.h"

#include <gmp.h>
#include <math.h>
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

/* Independent exact check with GMP rationals: returns 1 if hi == RN(c) and
 * lo == RN(c - hi) for the exact rational c = sum a*b. Uses that mpq -> double
 * via mpq_get_d truncates; RN is decided by comparing with the neighbours. */
static double rn_of_mpq(const mpq_t q)
{
    /* candidate by truncation, then pick the nearest of it and its neighbours */
    double t = mpq_get_d(q);
    double best = t;
    mpq_t d, e, cand;
    mpq_inits(d, e, cand, NULL);
    mpq_set_d(cand, t);
    mpq_sub(d, q, cand);
    mpq_abs(d, d);
    const double nb[2] = {nextafter(t, INFINITY), nextafter(t, -INFINITY)};
    for (int i = 0; i < 2; i++) {
        if (!isfinite(nb[i])) continue;
        mpq_set_d(cand, nb[i]);
        mpq_sub(e, q, cand);
        mpq_abs(e, e);
        const int c = mpq_cmp(e, d);
        /* tie: even mantissa */
        uint64_t bits;
        memcpy(&bits, &nb[i], sizeof bits);
        if (c < 0 || (c == 0 && (bits & 1) == 0)) {
            best = nb[i];
            mpq_set(d, e);
        }
    }
    mpq_clears(d, e, cand, NULL);
    return best;
}

static int gmp_check(int m, int k, int n, const double *A, const double *B, const oz_reference *ref)
{
    int ok = 1;
    mpq_t s, a, b, t;
    mpq_inits(s, a, b, t, NULL);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            mpq_set_ui(s, 0, 1);
            for (int p = 0; p < k; p++) {
                mpq_set_d(a, A[i * k + p]);
                mpq_set_d(b, B[p * n + j]);
                mpq_mul(t, a, b);
                mpq_add(s, s, t);
            }
            const size_t idx = (size_t)i * n + j;
            const double hi = rn_of_mpq(s);
            mpq_set_d(t, hi);
            mpq_sub(t, s, t);
            const double lo = rn_of_mpq(t);
            ok &= hi == ref->hi[idx] && lo == ref->lo[idx] &&
                  (mpq_sgn(s) == 0) == (ref->zero[idx] != 0);
        }
    mpq_clears(s, a, b, t, NULL);
    return ok;
}

int main(void)
{
    oz_reference ref;

    /* 1. known answers: integer matrices (exact in FP64) */
    {
        const double A[] = {1, 2, 3, 4, 5, 6};          /* 2 x 3 */
        const double B[] = {7, 8, 9, 10, 11, 12};       /* 3 x 2 */
        oz_reference_compute(2, 3, 2, A, B, &ref);
        CHECK(ref.hi[0] == 58 && ref.hi[1] == 64 && ref.hi[2] == 139 && ref.hi[3] == 154 &&
                  ref.lo[0] == 0 && !ref.zero[0],
              "known answer: integer 2x3 * 3x2");
        oz_reference_free(&ref);
    }
    /* 2. cancellation that FP64 gets wrong: 1e16 + 1 - 1e16 = 1 */
    {
        const double A[] = {1e16, 1, -1e16};
        const double B[] = {1, 1, 1};
        double C;
        oz_reference_compute(1, 3, 1, A, B, &ref);
        oz_gemm_fp64(1, 3, 1, A, B, &C);
        CHECK(ref.hi[0] == 1.0 && ref.lo[0] == 0.0 && C == 0.0,
              "cancellation: exact 1 (FP64 gives %g)", C);
        oz_reference_free(&ref);
    }
    /* 3. result below the FP64 range is not reported as zero */
    {
        const double A[] = {0x1p-600}, B[] = {0x1p-600};
        oz_reference_compute(1, 1, 1, A, B, &ref);
        CHECK(ref.hi[0] == 0.0 && !ref.zero[0], "2^-1200: rounds to 0 in FP64 but is not an exact zero");
        oz_reference_free(&ref);
    }
    /* 4. hi + lo against GMP rationals, every class, wide exponents included */
    for (int c = 0; c < OZ_NUM_CLASSES; c++) {
        const int m = 6, k = 40, n = 5;
        double A[6 * 40], B[40 * 5];
        oz_generate(c, c == OZ_WIDE_EXPONENT ? 8.0 : -1, 77, m, k, n, A, B);
        oz_reference_compute(m, k, n, A, B, &ref);
        CHECK(gmp_check(m, k, n, A, B, &ref), "%s: hi, lo and zero flags equal the exact GMP rational result",
              oz_class_name(c));
        CHECK(ref.zero[(m - 1) * n + n - 1] && ref.zero[(m - 1) * n + n - 2],
              "%s: the two designed exact zeros are found", oz_class_name(c));
        oz_reference_free(&ref);
    }
    /* 5. metrics on constructed errors */
    {
        const double A[] = {1, 0, 0, 1};            /* identity 2 x 2 */
        const double B[] = {1, 2, 3, 4};
        oz_reference_compute(2, 2, 2, A, B, &ref);
        double C[4] = {1, 2 * (1 + 0x1p-40), 3, 4};
        oz_metrics mt;
        oz_metrics_compute(&ref, C, &mt);
        CHECK(mt.max_rel == 0x1p-40 && mt.max_scaled == 0x1p-40 && mt.nonzero_entries == 4,
              "metrics: one entry off by 2^-40 relative");
        const double nr = 2 * 0x1p-40 / sqrt(1 + 4 + 9 + 16);
        CHECK(fabs(mt.norm_rel - nr) <= 1e-15 * nr, "metrics: normwise error %.6e (expected %.6e)", mt.norm_rel, nr);
        C[3] = NAN;
        oz_metrics_compute(&ref, C, &mt);
        CHECK(mt.nonfinite == 1 && isinf(mt.max_scaled), "metrics: NaN result is reported");
        oz_reference_free(&ref);
        const double Ain[] = {1, NAN};
        CHECK(oz_reference_compute(1, 2, 1, Ain, B, &ref) == -1, "non-finite input refused");
    }

    /* 6. R1 check: native FP64 and FP32 errors on all five classes.
     *    Proven bounds (no FMA, any summation order, no underflow/overflow):
     *      FP64: |C - c| <= gamma_k(2^-53) (|A||B|)
     *      FP32: |C - c| <= gamma_{k+2}(2^-24) (|A||B|) (inputs rounded to FP32)
     *    Typical errors are about sqrt(k) u. */
    printf("\nnative errors (max scaled error; bound ratio <= 1 required)\n");
    printf("%-14s %5s %12s %12s %10s %12s %12s %10s\n", "class", "n", "fp64 scaled", "fp64 normw",
           "fp64/bound", "fp32 scaled", "fp32 normw", "fp32/bound");
    const int sizes[] = {16, 64, 128};
    for (int c = 0; c < OZ_NUM_CLASSES; c++)
        for (int s = 0; s < 3; s++) {
            const int n = sizes[s];
            double *A = malloc(sizeof(double) * n * n), *B = malloc(sizeof(double) * n * n);
            double *C64 = malloc(sizeof(double) * n * n), *C32 = malloc(sizeof(double) * n * n);
            oz_generate(c, -1, 1000 + s, n, n, n, A, B);
            oz_reference_compute(n, n, n, A, B, &ref);
            oz_gemm_fp64(n, n, n, A, B, C64);
            oz_gemm_fp32(n, n, n, A, B, C32);
            oz_metrics m64, m32;
            oz_metrics_compute(&ref, C64, &m64);
            oz_metrics_compute(&ref, C32, &m32);
            const double r64 = oz_max_scaled_ratio(&ref, C64, oz_gamma(n, 0x1p-53));
            const double r32 = oz_max_scaled_ratio(&ref, C32, oz_gamma(n + 2, 0x1p-24));
            printf("%-14s %5d %12.3e %12.3e %10.3f %12.3e %12.3e %10.3f\n", oz_class_name(c), n,
                   m64.max_scaled, m64.norm_rel, r64, m32.max_scaled, m32.norm_rel, r32);
            CHECK(r64 <= 1.0 && r32 <= 1.0 && m64.max_scaled_zero == 0.0 && m32.max_scaled_zero == 0.0,
                  "%s n=%d: native FP64 and FP32 within their bounds; exact zeros computed exactly",
                  oz_class_name(c), n);
            /* order of magnitude: FP64 error between 2^-60 and gamma_n */
            CHECK(m64.max_scaled > 0x1p-62 && m64.max_scaled < sqrt((double)n) * 0x1p-50,
                  "%s n=%d: FP64 scaled error %.2e is of the expected order (about sqrt(n) u = %.2e)",
                  oz_class_name(c), n, m64.max_scaled, sqrt((double)n) * 0x1p-53);
            oz_reference_free(&ref);
            free(A); free(B); free(C64); free(C32);
        }
    printf("\n%s: %d failure(s)  [%s]\n", fails ? "FAIL" : "PASS", fails, oz_reference_versions());
    return fails ? 1 : 0;
}
