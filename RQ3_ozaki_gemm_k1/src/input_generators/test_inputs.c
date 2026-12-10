/* Tests of the S1 input generators (host; uses MPFR for the log check). */
#include "inputs.h"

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

/* distance in ulps between x and the exact value (MPFR, 200 bits) */
static double ulp_error(double x, mpfr_t exact)
{
    mpfr_t d;
    mpfr_init2(d, 200);
    mpfr_sub_d(d, exact, x, MPFR_RNDN);
    const double err = fabs(mpfr_get_d(d, MPFR_RNDN));
    mpfr_clear(d);
    const double ref = fabs(mpfr_get_d(exact, MPFR_RNDN));
    return err / (nextafter(ref, INFINITY) - ref);
}

int main(void)
{
    /* 1. oz_det_log against MPFR's correctly rounded log */
    {
        mpfr_t x, l;
        mpfr_inits2(200, x, l, (mpfr_ptr)0);
        oz_rng r;
        oz_rng_seed(&r, 7);
        double worst = 0;
        for (int i = 0; i < 200000; i++) {
            /* random positive doubles over the whole exponent range, plus [0,1) */
            double v;
            if (i % 2) {
                v = ldexp(1.0 + 0.5 * (oz_rng_uniform_pm1(&r) + 1.0) / 2.0,
                          (int)(oz_rng_u64(&r) % 2000) - 1000);
            } else {
                v = 0.5 * (oz_rng_uniform_pm1(&r) + 1.0);
                if (v == 0) continue;
            }
            if (fabs(v - 1.0) < 1e-3) continue;   /* log(x) near 0: relative ulp not meaningful */
            mpfr_set_d(x, v, MPFR_RNDN);
            mpfr_log(l, x, MPFR_RNDN);
            const double e = ulp_error(oz_det_log(v), l);
            if (e > worst) worst = e;
        }
        mpfr_clears(x, l, (mpfr_ptr)0);
        CHECK(worst <= 3.0, "oz_det_log: max error %.3f ulp over 200000 values (limit 3)", worst);
        CHECK(oz_det_log(1.0) == 0.0 && isinf(oz_det_log(0.0)) && isnan(oz_det_log(-1.0)),
              "oz_det_log special values");
    }

    /* 2. determinism: same seed -> same bits, other seed -> other bits */
    for (int c = 0; c < OZ_NUM_CLASSES; c++) {
        const int m = 16, k = 32, n = 8;
        double A1[16 * 32], B1[32 * 8], A2[16 * 32], B2[32 * 8], A3[16 * 32], B3[32 * 8];
        oz_generate(c, -1, 42, m, k, n, A1, B1);
        oz_generate(c, -1, 42, m, k, n, A2, B2);
        oz_generate(c, -1, 43, m, k, n, A3, B3);
        CHECK(!memcmp(A1, A2, sizeof A1) && !memcmp(B1, B2, sizeof B1) &&
                  (memcmp(A1, A3, sizeof A1) || memcmp(B1, B3, sizeof B1)),
              "%s: same seed gives the same bits, another seed other bits", oz_class_name(c));
    }

    /* 3. statistics of the generators (large samples) */
    {
        oz_rng r;
        oz_rng_seed(&r, 99);
        const int N = 2000000;
        double su = 0, mn = 1, mx = -1, sg = 0, sg2 = 0;
        for (int i = 0; i < N; i++) {
            const double u = oz_rng_uniform_pm1(&r);
            su += u;
            if (u < mn) mn = u;
            if (u > mx) mx = u;
            const double g = oz_rng_gaussian(&r);
            sg += g;
            sg2 += g * g;
        }
        CHECK(mn >= -1.0 && mx < 1.0 && fabs(su / N) < 5.0 / sqrt(3.0 * N),
              "uniform in [-1,1): min %.6f max %.6f mean %.2e", mn, mx, su / N);
        const double mean = sg / N, var = sg2 / N - mean * mean;
        /* 5 standard errors: mean 1/sqrt(N); variance sqrt(2/N) */
        CHECK(fabs(mean) < 5.0 / sqrt(N) && fabs(var - 1.0) < 5.0 * sqrt(2.0 / N),
              "gaussian: mean %.2e, variance %.6f", mean, var);
    }
    {
        const int m = 400, k = 500, n = 1;
        double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
        oz_generate(OZ_OUTLIERS, -1, 5, m, k, n, A, B);
        long big = 0, tot = 0;
        for (int i = 0; i < m - 1; i++)       /* the last row has the zero pattern */
            for (int p = 0; p < k; p++, tot++)
                big += fabs(A[i * k + p]) > 1.0;
        /* expected about 1 % (a scaled entry stays > 1 unless |u| < 2^-20) */
        const double frac = (double)big / (double)tot, sd = sqrt(0.01 * 0.99 / (double)tot);
        CHECK(fabs(frac - 0.01) < 5 * sd, "outliers: fraction %.5f (expected 0.01)", frac);
        oz_generate(OZ_WIDE_EXPONENT, 1.0, 5, m, k, n, A, B);
        double se = 0, se2 = 0;
        for (int t = 0; t < (m - 1) * k; t++) {
            int e;
            frexp(A[t], &e);
            se += e;
            se2 += (double)e * e;
        }
        const double cnt = (double)(m - 1) * k;
        const double sdev = sqrt(se2 / cnt - (se / cnt) * (se / cnt));
        /* exponent = round(1.4427 g) + exponent of u (u uniform: sd about 1.4) */
        CHECK(sdev > 1.6 && sdev < 2.4, "wide exponent (param 1): exponent sd %.3f (expected about 2)", sdev);
        free(A);
        free(B);
    }

    /* 4. exact-zero pattern and cancellation structure */
    for (int c = 0; c < OZ_NUM_CLASSES; c++) {
        const int m = 5, k = 7, n = 4;
        double A[5 * 7], B[7 * 4];
        oz_generate(c, -1, 11, m, k, n, A, B);
        int ok = 1;
        for (int jj = n - 2; jj < n; jj++) {
            for (int p = 0; p + 1 < k; p += 2)
                ok &= A[(m - 1) * k + p + 1] == -A[(m - 1) * k + p] &&
                      B[(p + 1) * n + jj] == B[p * n + jj];
        }
        ok &= A[(m - 1) * k + k - 1] == 0.0;
        CHECK(ok, "%s: last row of A and last two columns of B have the exact-zero pattern",
              oz_class_name(c));
    }
    {
        const int m = 8, k = 64, n = 8;
        double A[8 * 64], B[64 * 8];
        oz_generate(OZ_CANCELLATION, 20, 3, m, k, n, A, B);
        double worst = 0;
        for (int i = 0; i < m - 1; i++)
            for (int j = 0; j < n - 2; j++) {
                long double c = 0, ab = 0;
                for (int p = 0; p < k; p++) {
                    c += (long double)A[i * k + p] * B[p * n + j];
                    ab += fabsl((long double)A[i * k + p] * B[p * n + j]);
                }
                const double r = (double)(fabsl(c) / ab);
                if (r > worst) worst = r;
            }
        CHECK(worst < ldexp(1.0, -16), "cancellation (param 20): |AB| / |A||B| at most %.2e", worst);
    }
    CHECK(oz_generate(OZ_UNIFORM, -1, 1, 0, 1, 1, NULL, NULL) == -1, "invalid arguments refused");

    printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
