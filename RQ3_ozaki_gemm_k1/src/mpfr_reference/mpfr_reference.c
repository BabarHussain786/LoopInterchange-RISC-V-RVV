/* Ozaki-II GEMM S2 reference and metrics; see mpfr_reference.h. */
#include "mpfr_reference.h"

#include <gmp.h>
#include <math.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void widen_exponent_range(void)
{
    mpfr_set_emin(mpfr_get_emin_min());
    mpfr_set_emax(mpfr_get_emax_max());
}

int oz_reference_compute(int m, int k, int n, const double *A, const double *B,
                          oz_reference *ref)
{
    memset(ref, 0, sizeof *ref);
    if (m < 1 || k < 1 || n < 1)
        return -1;
    for (size_t t = 0; t < (size_t)m * k; t++)
        if (!isfinite(A[t]))
            return -1;
    for (size_t t = 0; t < (size_t)k * n; t++)
        if (!isfinite(B[t]))
            return -1;
    widen_exponent_range();
    const size_t mn = (size_t)m * n;
    ref->hi = malloc(mn * sizeof(double));
    ref->lo = malloc(mn * sizeof(double));
    ref->absab = malloc(mn * sizeof(double));
    ref->zero = malloc(mn);
    mpfr_t *prod = malloc(((size_t)k + 1) * sizeof(mpfr_t));
    mpfr_ptr *ptr = malloc(((size_t)k + 1) * sizeof(mpfr_ptr));
    if (!ref->hi || !ref->lo || !ref->absab || !ref->zero || !prod || !ptr) {
        free(prod);
        free(ptr);
        oz_reference_free(ref);
        return -1;
    }
    ref->m = m;
    ref->k = k;
    ref->n = n;
    /* products of two doubles are exact with 106 bits */
    for (int p = 0; p <= k; p++) {
        mpfr_init2(prod[p], 106);
        ptr[p] = prod[p];
    }
    mpfr_t a, b, s;
    mpfr_inits2(53, a, b, s, (mpfr_ptr)0);

    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            for (int p = 0; p < k; p++) {
                mpfr_set_d(a, A[(size_t)i * k + p], MPFR_RNDN);  /* exact */
                mpfr_set_d(b, B[(size_t)p * n + j], MPFR_RNDN);  /* exact */
                mpfr_mul(prod[p], a, b, MPFR_RNDN);               /* exact (106 bits) */
            }
            const size_t idx = (size_t)i * n + j;
            /* hi = RN(sum) */
            mpfr_sum(s, ptr, (unsigned long)k, MPFR_RNDN);
            const int is_zero = mpfr_zero_p(s);
            ref->zero[idx] = (unsigned char)is_zero;
            const double hi = mpfr_get_d(s, MPFR_RNDN);
            ref->hi[idx] = hi;
            /* lo = RN(sum - hi): append -hi to the same exact sum */
            mpfr_set_d(prod[k], -hi, MPFR_RNDN);
            mpfr_sum(s, ptr, (unsigned long)k + 1, MPFR_RNDN);
            ref->lo[idx] = mpfr_get_d(s, MPFR_RNDN);
            /* (|A||B|)_ij */
            for (int p = 0; p < k; p++)
                mpfr_abs(prod[p], prod[p], MPFR_RNDN);
            mpfr_sum(s, ptr, (unsigned long)k, MPFR_RNDN);
            ref->absab[idx] = mpfr_get_d(s, MPFR_RNDN);
        }
    mpfr_clears(a, b, s, (mpfr_ptr)0);
    for (int p = 0; p <= k; p++)
        mpfr_clear(prod[p]);
    free(prod);
    free(ptr);
    return 0;
}

void oz_reference_free(oz_reference *ref)
{
    free(ref->hi);
    free(ref->lo);
    free(ref->absab);
    free(ref->zero);
    memset(ref, 0, sizeof *ref);
}

/* |c - (hi + lo)| with an error-free subtraction (TwoSum): accurate to a
 * relative 2^-100 of the error itself, enough for any FP64-level error. */
static double abs_error(double c, double hi, double lo, unsigned char zero)
{
    if (zero)
        return fabs(c);
    const double s = c - hi;
    const double bb = s - c;
    const double e = (c - (s - bb)) + (-hi - bb);   /* s + e = c - hi exactly */
    return fabs(s + (e - lo));
}

void oz_metrics_compute(const oz_reference *ref, const double *C, oz_metrics *out)
{
    memset(out, 0, sizeof *out);
    const size_t mn = (size_t)ref->m * ref->n;
    /* norms with scaling (no overflow): first the maxima, then scaled sums */
    double emax = 0, cmax = 0;
    for (size_t t = 0; t < mn; t++) {
        if (!isfinite(C[t])) {
            out->nonfinite++;
            continue;
        }
        const double e = abs_error(C[t], ref->hi[t], ref->lo[t], ref->zero[t]);
        if (e > emax) emax = e;
        if (fabs(ref->hi[t]) > cmax) cmax = fabs(ref->hi[t]);
    }
    double es = 0, cs = 0;
    for (size_t t = 0; t < mn; t++) {
        if (!isfinite(C[t]))
            continue;
        const double e = abs_error(C[t], ref->hi[t], ref->lo[t], ref->zero[t]);
        if (emax > 0) es += (e / emax) * (e / emax);
        if (cmax > 0) cs += (ref->hi[t] / cmax) * (ref->hi[t] / cmax);
        const double sc = ref->absab[t] > 0 ? e / ref->absab[t] : (e > 0 ? INFINITY : 0.0);
        if (sc > out->max_scaled) out->max_scaled = sc;
        if (ref->zero[t]) {
            out->zero_entries++;
            if (sc > out->max_scaled_zero) out->max_scaled_zero = sc;
        } else {
            out->nonzero_entries++;
            const double r = e / fabs(ref->hi[t] + ref->lo[t]);
            if (r > out->max_rel) out->max_rel = r;
        }
    }
    if (out->nonfinite) {
        out->max_rel = out->max_scaled = out->norm_rel = INFINITY;
        return;
    }
    out->norm_rel = (cmax > 0) ? (emax * sqrt(es)) / (cmax * sqrt(cs))
                               : (emax > 0 ? INFINITY : 0.0);
}

double oz_max_scaled_ratio(const oz_reference *ref, const double *C, double factor)
{
    double worst = 0;
    const size_t mn = (size_t)ref->m * ref->n;
    for (size_t t = 0; t < mn; t++) {
        if (!isfinite(C[t]))
            return INFINITY;
        const double e = abs_error(C[t], ref->hi[t], ref->lo[t], ref->zero[t]);
        const double bound = factor * ref->absab[t];
        const double r = bound > 0 ? e / bound : (e > 0 ? INFINITY : 0.0);
        if (r > worst) worst = r;
    }
    return worst;
}

double oz_entry_error(const oz_reference *ref, size_t idx, double c)
{
    return abs_error(c, ref->hi[idx], ref->lo[idx], ref->zero[idx]);
}

double oz_gamma(int k, double u)
{
    return (double)k * u / (1.0 - (double)k * u);
}

void oz_gemm_fp64(int m, int k, int n, const double *A, const double *B, double *C)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int p = 0; p < k; p++)
                s += A[(size_t)i * k + p] * B[(size_t)p * n + j];
            C[(size_t)i * n + j] = s;
        }
}

void oz_gemm_fp32(int m, int k, int n, const double *A, const double *B, double *C)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0.0f;
            for (int p = 0; p < k; p++)
                s += (float)A[(size_t)i * k + p] * (float)B[(size_t)p * n + j];
            C[(size_t)i * n + j] = (double)s;
        }
}

const char *oz_reference_versions(void)
{
    static char buf[64];
    snprintf(buf, sizeof buf, "MPFR %s, GMP %s", mpfr_get_version(), gmp_version);
    return buf;
}
