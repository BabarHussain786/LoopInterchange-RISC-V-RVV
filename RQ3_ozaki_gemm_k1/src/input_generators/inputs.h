/*
 * Ozaki-II GEMM S1 input generators: five input classes with fixed seeds.
 *
 * Bit-identical on every IEEE-754 machine: the generator uses only integer
 * arithmetic, +, -, *, /, sqrt (all correctly rounded in IEEE 754) and exact
 * scaling by powers of two; no libm function such as log or exp, whose
 * results may differ between C libraries. Build with -ffp-contract=off.
 *
 * Matrices are row-major: A is m x k (A[i*k + p]), B is k x n (B[p*n + j]).
 *
 * Classes
 *   OZ_UNIFORM       a ~ U(-1, 1)
 *   OZ_GAUSSIAN      a ~ N(0, 1) (Marsaglia polar method)
 *   OZ_OUTLIERS      U(-1, 1); each entry with probability 1 % multiplied
 *                     by 2^param (default param 20)
 *   OZ_CANCELLATION  A = [X  X], B = [Y ; -Y + 2^-param * Z] (X, Y, Z
 *                     uniform): the products of the two halves cancel, so
 *                     |AB| is about 2^-param times |A||B| (default param 20)
 *   OZ_WIDE_EXPONENT a = u * 2^round(param * log2(e) * g), u ~ U(-1, 1),
 *                     g ~ N(0, 1): the same exponent spread as the
 *                     u * exp(param * g) inputs of the Ozaki-scheme papers,
 *                     with the exponent rounded to an integer so the value
 *                     is exact (default param 1)
 *
 * Exact zeros: in every class the last row of A has the pattern
 * (x0, -x0, x1, -x1, ...) and the last two columns of B the pattern
 * (y0, y0, y1, y1, ...), so C[m-1][n-1] and C[m-1][n-2] are exactly 0 in
 * exact arithmetic (for k >= 2; an odd last column of that row of A is 0).
 */
#ifndef OZ_INPUTS_H
#define OZ_INPUTS_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    OZ_UNIFORM = 0,
    OZ_GAUSSIAN = 1,
    OZ_OUTLIERS = 2,
    OZ_CANCELLATION = 3,
    OZ_WIDE_EXPONENT = 4,
    OZ_NUM_CLASSES = 5
} oz_class;

const char *oz_class_name(oz_class c);
/* Class by name, or -1. */
int oz_class_from_name(const char *name);
/* Default difficulty parameter of a class (see above). */
double oz_class_default_param(oz_class c);

/* Random number generator: xoshiro256**, seeded with splitmix64. */
typedef struct { uint64_t s[4]; } oz_rng;
void oz_rng_seed(oz_rng *r, uint64_t seed);
uint64_t oz_rng_u64(oz_rng *r);
/* Uniform double in [-1, 1) with 53 random bits (exact). */
double oz_rng_uniform_pm1(oz_rng *r);
/* Standard normal, polar method with oz_det_log. */
double oz_rng_gaussian(oz_rng *r);

/* Natural logarithm from basic IEEE operations only (series of atanh).
 * Measured error against MPFR: at most 2.45 ulp over 200000 values (test
 * limit 3 ulp; |x - 1| < 1e-3 excluded, where log(x) is close to 0).
 * It only drives the Gaussian generator, where what matters is that it is
 * deterministic on every IEEE machine. */
double oz_det_log(double x);

/* Fills A (m x k) and B (k x n). Returns 0, or -1 for invalid arguments.
 * param < 0 selects the class default. */
int oz_generate(oz_class c, double param, uint64_t seed, int m, int k, int n,
                 double *A, double *B);

#endif /* OZ_INPUTS_H */
