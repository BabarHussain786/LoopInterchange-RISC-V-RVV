/* Ozaki-II GEMM S1 input generators; see inputs.h. */
#include "inputs.h"

#include <math.h>
#include <string.h>

static const char *const NAMES[OZ_NUM_CLASSES] = {
    "uniform", "gaussian", "outliers", "cancellation", "wide_exponent"};
static const double DEFAULT_PARAM[OZ_NUM_CLASSES] = {0.0, 0.0, 20.0, 20.0, 1.0};

const char *oz_class_name(oz_class c)
{
    return (c >= 0 && c < OZ_NUM_CLASSES) ? NAMES[c] : "invalid";
}

int oz_class_from_name(const char *name)
{
    for (int c = 0; c < OZ_NUM_CLASSES; c++)
        if (!strcmp(name, NAMES[c]))
            return c;
    return -1;
}

double oz_class_default_param(oz_class c)
{
    return (c >= 0 && c < OZ_NUM_CLASSES) ? DEFAULT_PARAM[c] : 0.0;
}

/* ------------------------------------------------------------------ RNG */
static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void oz_rng_seed(oz_rng *r, uint64_t seed)
{
    uint64_t x = seed;
    for (int i = 0; i < 4; i++)
        r->s[i] = splitmix64(&x);
}

static inline uint64_t rotl(uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

uint64_t oz_rng_u64(oz_rng *r)
{
    uint64_t *s = r->s;
    const uint64_t result = rotl(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

double oz_rng_uniform_pm1(oz_rng *r)
{
    /* 53 random bits: integer in [0, 2^53), times 2^-52 gives [0, 2), minus 1:
     * every step is exact. */
    const uint64_t b = oz_rng_u64(r) >> 11;
    return ldexp((double)b, -52) - 1.0;
}

/* ----------------------------------------------------- deterministic log */
double oz_det_log(double x)
{
    if (!(x > 0.0))
        return x == 0.0 ? -HUGE_VAL : NAN;
    if (isinf(x))
        return x;
    int e;
    double m = frexp(x, &e); /* x = m * 2^e, m in [0.5, 1): exact */
    /* move m into [sqrt(1/2), sqrt(2)) so |z| <= 0.1716 */
    if (m < 0.70710678118654752440) {
        m *= 2.0;
        e -= 1;
    }
    const double z = (m - 1.0) / (m + 1.0);
    const double z2 = z * z;
    /* log(m) = 2 atanh(z) = 2 (z + z^3/3 + z^5/5 + ...); |z| <= 0.1716,
     * terms up to z^41 leave a remainder below 1e-32 relative. Horner, fixed order. */
    double s = 1.0 / 41.0;
    for (int d = 39; d >= 1; d -= 2)
        s = s * z2 + 1.0 / (double)d;
    const double logm = 2.0 * z * s;
    /* ln 2 split into a high part with 36 significant bits (e * hi is exact
     * for |e| < 2^17; here |e| <= 1075) and the rounded remainder (checked
     * against MPFR in the tests). */
    const double ln2_hi = 0x1.62e42fefa0000p-1;
    const double ln2_lo = 0x1.cf79abc9e3b3ap-40;
    return (double)e * ln2_hi + ((double)e * ln2_lo + logm);
}

double oz_rng_gaussian(oz_rng *r)
{
    for (;;) {
        const double u = oz_rng_uniform_pm1(r);
        const double v = oz_rng_uniform_pm1(r);
        const double s = u * u + v * v;
        if (s >= 1.0 || s == 0.0)
            continue;
        return u * sqrt(-2.0 * oz_det_log(s) / s);
    }
}

/* ------------------------------------------------------------ classes */
static double entry(oz_class c, double param, oz_rng *r)
{
    switch (c) {
    case OZ_UNIFORM:
        return oz_rng_uniform_pm1(r);
    case OZ_GAUSSIAN:
        return oz_rng_gaussian(r);
    case OZ_OUTLIERS: {
        const double u = oz_rng_uniform_pm1(r);
        /* probability 1 %: 53-bit integer below 0.01 * 2^53 */
        const uint64_t t = oz_rng_u64(r) >> 11;
        return t < (uint64_t)90071992547410ULL ? ldexp(u, (int)param) : u;
    }
    case OZ_WIDE_EXPONENT: {
        const double u = oz_rng_uniform_pm1(r);
        const double g = oz_rng_gaussian(r);
        const double log2e = 1.4426950408889634074;
        const double t = param * log2e * g;
        /* round half away from zero, without libm rounding functions */
        const long ex = t >= 0 ? (long)(t + 0.5) : -(long)(-t + 0.5);
        return ldexp(u, (int)ex);
    }
    default:
        return oz_rng_uniform_pm1(r);
    }
}

int oz_generate(oz_class c, double param, uint64_t seed, int m, int k, int n,
                 double *A, double *B)
{
    if (c < 0 || c >= OZ_NUM_CLASSES || m < 1 || k < 1 || n < 1 || !A || !B)
        return -1;
    if (param < 0)
        param = DEFAULT_PARAM[c];
    oz_rng ra, rb;
    oz_rng_seed(&ra, seed);
    oz_rng_seed(&rb, seed ^ 0xA5A5A5A55A5A5A5AULL);

    if (c == OZ_CANCELLATION) {
        if (k < 2)
            return -1;
        const int h = k / 2;
        for (int i = 0; i < m; i++) {
            for (int p = 0; p < h; p++) {
                const double x = oz_rng_uniform_pm1(&ra);
                A[(size_t)i * k + p] = x;
                A[(size_t)i * k + h + p] = x;
            }
            if (k % 2)
                A[(size_t)i * k + k - 1] = oz_rng_uniform_pm1(&ra);
        }
        for (int p = 0; p < h; p++)
            for (int j = 0; j < n; j++) {
                const double y = oz_rng_uniform_pm1(&rb);
                const double z = oz_rng_uniform_pm1(&rb);
                B[(size_t)p * n + j] = y;
                B[(size_t)(h + p) * n + j] = -y + ldexp(z, -(int)param);
            }
        if (k % 2)
            for (int j = 0; j < n; j++)
                B[(size_t)(k - 1) * n + j] = oz_rng_uniform_pm1(&rb);
    } else {
        for (size_t t = 0; t < (size_t)m * k; t++)
            A[t] = entry(c, param, &ra);
        for (size_t t = 0; t < (size_t)k * n; t++)
            B[t] = entry(c, param, &rb);
    }

    /* Exact zeros: C[m-1][n-1] (and C[m-1][n-2] when n >= 2). */
    if (k >= 2) {
        double *ar = A + (size_t)(m - 1) * k;
        for (int p = 0; p + 1 < k; p += 2)
            ar[p + 1] = -ar[p];
        if (k % 2)
            ar[k - 1] = 0.0;
        for (int jj = (n >= 2 ? n - 2 : n - 1); jj < n; jj++)
            for (int p = 0; p + 1 < k; p += 2)
                B[(size_t)(p + 1) * n + jj] = B[(size_t)p * n + jj];
    }
    return 0;
}
