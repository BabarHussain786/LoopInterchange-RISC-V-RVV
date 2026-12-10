/*
 * Ozaki-II GEMM S2: exact reference product (MPFR) and error metrics.
 *
 * Reference. For every entry, the products a_ip * b_pj are formed exactly
 * (MPFR, 106-bit precision) and summed with mpfr_sum, which returns the
 * correctly rounded sum of any set of MPFR numbers whatever their exponents.
 * The exact entry c_ij is stored as
 *     hi = RN(c_ij), lo = RN(c_ij - hi)       (double-double, ~106 bits),
 *     zero = 1 if c_ij is exactly 0,
 *     absab = RN((|A||B|)_ij).
 * hi + lo represents c_ij to a relative accuracy of about 2^-106, far below
 * the FP64 rounding level, so errors of FP64-level results are measured
 * accurately. The MPFR exponent range is set to its maximum, so no
 * intermediate overflows or underflows.
 *
 * Metrics (for a candidate C), with err_ij = |C_ij - c_ij|:
 *     max_rel        max err_ij / |c_ij|            over entries with c_ij != 0
 *     max_scaled     max err_ij / (|A||B|)_ij        over all entries (0/0 = 0)
 *     max_scaled_zero  the same, over entries with c_ij == 0 only
 *     norm_rel       ||C - c||_F / ||c||_F
 * As the plan requires, entries whose exact result is zero use the scaled
 * error, since their relative error is undefined.
 *
 * Native baselines: oz_gemm_fp64 (FP64, k-ascending dot products) and
 * oz_gemm_fp32 (inputs rounded to FP32, FP32 dot products). Build with
 * -ffp-contract=off so no FMA is contracted.
 */
#ifndef OZ_REFERENCE_H
#define OZ_REFERENCE_H

#include <stddef.h>

typedef struct {
    double *hi, *lo, *absab;
    unsigned char *zero;
    int m, n, k;
} oz_reference;

/* Computes the reference of A (m x k) * B (k x n), row-major. Returns 0, or
 * -1 on allocation failure or non-finite input. Release with
 * oz_reference_free. */
int oz_reference_compute(int m, int k, int n, const double *A, const double *B,
                          oz_reference *ref);
void oz_reference_free(oz_reference *ref);

typedef struct {
    double max_rel, max_scaled, max_scaled_zero, norm_rel;
    long nonzero_entries, zero_entries;
    long nonfinite;               /* entries of C that are NaN or Inf */
} oz_metrics;

/* Error metrics of C (m x n, row-major) against the reference. */
void oz_metrics_compute(const oz_reference *ref, const double *C, oz_metrics *out);

/* Largest err_ij / (|A||B|)_ij divided by a per-entry bound factor, i.e.
 * returns max_ij err_ij / (factor * (|A||B|)_ij): <= 1 means every entry is
 * within factor * (|A||B|)_ij. */
double oz_max_scaled_ratio(const oz_reference *ref, const double *C, double factor);

/* |C_idx - c_idx| for one entry, computed error-free against hi + lo (the
 * same computation as in oz_metrics_compute). */
double oz_entry_error(const oz_reference *ref, size_t idx, double c);

/* gamma_k(u) = k u / (1 - k u), the classical bound of a k-term sum. */
double oz_gamma(int k, double u);

/* Native baselines. */
void oz_gemm_fp64(int m, int k, int n, const double *A, const double *B, double *C);
void oz_gemm_fp32(int m, int k, int n, const double *A, const double *B, double *C);

/* Version strings of MPFR and GMP. */
const char *oz_reference_versions(void);

#endif /* OZ_REFERENCE_H */
