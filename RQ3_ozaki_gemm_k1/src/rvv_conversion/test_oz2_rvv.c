/*
 * R6 test: the RVV stages (oz2_stages_rvv) against the scalar stages of S4,
 * bit for bit. Runs under QEMU (any VLEN) and natively on the K1; needs no
 * MPFR/GMP.
 *
 *   V1  shifts      5 input classes and special rows (zeros, signed zeros,
 *                   subnormals, values near DBL_MAX, mixed magnitudes where
 *                   the scaled squares underflow), rows and columns, 2..20 moduli
 *   V2  residues    random bit patterns with random shifts over the whole
 *                   valid range (including |2^s x| >= 2^63), per row and per column
 *   V3  reduce      random int32 products, including INT32_MIN/INT32_MAX
 *   V4  CRT         random X < P and the edge values 0, 1, P/2-1, P/2, P/2+1,
 *                   P-1, with scalings that give overflow, subnormals and zero
 *   V5  pipeline    oz2_gemm_stages(rvv) = oz2_gemm_stages(scalar) for all
 *                   classes, sizes across the strip boundaries, K blocking
 * Every comparison is of the bits (memcmp), so +0/-0 are distinguished.
 */
#include "oz2.h"
#include "inputs.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <riscv_vector.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const oz2_stages oz2_stages_rvv;
extern const oz2_stages oz2_stages_rvv_v1;

/* the reference INT8 GEMM with A given as A^T (K x M), for the transposed layout */
static int igemm_ref_t(long M, long N, long K, int32_t alpha, const int8_t *At, const int8_t *B,
                       int32_t *C, long ldc, void *ctx)
{
    (void)ctx;
    for (long i = 0; i < M; i++)
        for (long j = 0; j < N; j++) {
            int32_t s = 0;
            for (long p = 0; p < K; p++)
                s += (int32_t)At[p * M + i] * (int32_t)B[p * N + j];
            C[i * ldc + j] += alpha * s;
        }
    return 0;
}

static int fails;
static long compared;
#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        printf("%s ", (cond) ? "PASS" : "FAIL");                                  \
        printf(__VA_ARGS__);                                                      \
        printf("\n");                                                             \
        if (!(cond)) fails++;                                                     \
    } while (0)

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void)
{
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return rs;
}
static double bits2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

/* a random finite double: random bits, or special values */
static double rnd_double(void)
{
    switch (rnd() % 8) {
    case 0: return 0.0;
    case 1: return -0.0;
    case 2: return bits2d(rnd() & 0x800fffffffffffffull);              /* subnormal */
    case 3: return (rnd() & 1 ? -1 : 1) * DBL_MAX;
    case 4: return ldexp(1.0, (int)(rnd() % 2098) - 1074);           /* power of two */
    default: {
        uint64_t u;
        do u = rnd(); while (((u >> 52) & 0x7ff) == 0x7ff);
        return bits2d(u);
    }
    }
}

static int same(const void *a, const void *b, size_t bytes)
{
    compared += (long)bytes;
    return memcmp(a, b, bytes) == 0;
}

/* special matrices for the shifts */
static void special_matrix(int kind, int r, int c, double *X)
{
    for (int i = 0; i < r * c; i++) {
        double x;
        switch (kind) {
        case 0: x = 0.0; break;                                         /* all zero */
        case 1: x = (i & 1) ? -0.0 : 0.0; break;
        case 2: x = bits2d(rnd() & 0x800fffffffffffffull); break;       /* subnormal */
        case 3: x = (rnd() & 1 ? -1 : 1) * DBL_MAX * (0.5 + 0.5 * (double)(rnd() >> 11) * 0x1p-53); break;
        case 4: x = (i % 7 == 0) ? 0x1p1000 : bits2d(rnd() & 0x000fffffffffffffull); break; /* mixed */
        case 5: x = ldexp(1.0, (int)(rnd() % 2098) - 1074); break;
        default: x = rnd_double(); break;
        }
        X[i] = x;
    }
    if (kind >= 4 && r > 1)                                             /* one zero row */
        for (int j = 0; j < c; j++) X[j] = 0.0;
}

int main(void)
{
    oz2_init();
    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    printf("RVV stages vs scalar stages; VLEN = %zu bits\n", vlmax * 64);
    const oz2_stages *S = &oz2_stages_scalar, *V = &oz2_stages_rvv;
    static const int dims[] = {1, 2, 3, 7, 16, 33, 64, 255, 256, 257, 300};
    const int nd = (int)(sizeof dims / sizeof dims[0]);

    /* V1 shifts */
    {
        int ok = 1;
        long cases = 0;
        int32_t *s1 = malloc(4 * 300), *s2 = malloc(4 * 300);
        double *X = malloc(sizeof(double) * 300 * 300), *Y = malloc(sizeof(double) * 300 * 300);
        for (int a = 0; a < nd; a++)
            for (int b = 0; b < nd; b += 2) {
                const int r = dims[a], c = dims[b];
                for (int kind = -5; kind < 7; kind++) {
                    if (kind < 0)
                        oz_generate(-kind - 1, -1, (uint64_t)(r * 1000 + c), r, c, 1, X, Y);
                    else
                        special_matrix(kind, r, c, X);
                    for (int nm = 2; nm <= 20; nm += (kind < 0 ? 3 : 6)) {
                        for (int rw = 0; rw < 2; rw++) {
                            const int cnt = rw ? r : c;
                            S->shifts(r, c, X, rw, nm, s1);
                            V->shifts(r, c, X, rw, nm, s2);
                            ok &= same(s1, s2, 4 * (size_t)cnt);
                            cases++;
                        }
                    }
                }
            }
        CHECK(ok, "V1 shifts bit-identical: %ld cases (rows and columns, 5 classes + 7 special kinds, 2..20 moduli)", cases);
        free(s1); free(s2); free(X); free(Y);
    }
    /* V1b shifts at the rounding boundary. For each number of moduli,
     * B = Q 4^-e in [1, 4) is the largest squared norm that still gets shift
     * e. Rows [y, x0] with pred(B) < x0^2 < B and 0 < y^2 < B - x0^2 (y a
     * power of two) give, in the scaled domain:
     *   upward, separate operations: RU(x0^2) = B, B + y^2 -> succ(B): shift e-1
     *   to nearest:                  <= B: shift e
     *   upward with FMA:             RU(y^2 + x0^2) = B: shift e
     * so the test fails if the RVV kernel rounds to nearest or contracts. */
    {
        enum { NR = 64 };
        double R[NR * 2], Rt[2 * NR];
        int32_t s1[NR], s2[NR];
        int ok = 1, used = 0, verified = 1;
        for (int nm = 2; nm <= 20; nm++) {
            const double Q = oz2_bound(nm);
            const int e = ilogb(Q) / 2;
            const double Bv = ldexp(Q, -2 * e), pB = nextafter(Bv, 0);
            double x0 = sqrt(Bv);
            while (fma(x0, x0, -Bv) >= 0) x0 = nextafter(x0, 0);
            if (!(fma(x0, x0, -pB) > 0))
                continue;                                  /* no such x0 for this B */
            const double d = -fma(x0, x0, -Bv);            /* B - x0^2, exact */
            const double y = ldexp(1.0, ilogb(d) / 2 - 2);
            /* check the three claims with the scalar operations. volatile: GCC
             * may move register arithmetic across fesetround (GCC bug 34678) */
            {
                volatile double vx0 = x0, vy = y, vu, vn, vf;
                const int old = fegetround();
                fesetround(FE_UPWARD);
                {
                    volatile double q0 = vy * vy, q1 = vx0 * vx0;
                    vu = q0 + q1;
                    vf = fma(vx0, vx0, fma(vy, vy, 0.0));
                }
                fesetround(FE_TONEAREST);
                {
                    volatile double r0 = vy * vy, r1 = vx0 * vx0;
                    vn = r0 + r1;
                }
                fesetround(old);
                verified &= oz2_largest_shift(vu, Q) == e - 1 && oz2_largest_shift(vn, Q) == e &&
                            oz2_largest_shift(vf, Q) == e;
            }
            for (int i = 0; i < NR; i++) {
                const int sc = (int)(rnd() % 1200) - 600;  /* the shift moves with 2^sc */
                const double sg = (rnd() & 1) ? -1.0 : 1.0;
                R[2 * i] = sg * ldexp(y, sc);
                R[2 * i + 1] = ((rnd() & 1) ? -1.0 : 1.0) * ldexp(x0, sc);
                Rt[i] = R[2 * i];
                Rt[NR + i] = R[2 * i + 1];
            }
            S->shifts(NR, 2, R, 1, nm, s1);
            V->shifts(NR, 2, R, 1, nm, s2);
            ok &= same(s1, s2, sizeof s1);
            S->shifts(2, NR, Rt, 0, nm, s1);
            V->shifts(2, NR, Rt, 0, nm, s2);
            ok &= same(s1, s2, sizeof s1);
            used++;
        }
        CHECK(ok && verified && used >= 5,
              "V1b shifts bit-identical on boundary rows for %d of 19 moduli counts (rows where rounding to "
              "nearest or FMA would give a different shift: checked)", used);
    }
    /* V2 residues */
    {
        int ok = 1, okt = 1;
        long elems = 0;
        const int r = 37, c = 300;
        double *X = malloc(sizeof(double) * r * c);
        int32_t sr[37], sc[300];
        int8_t *o1 = malloc((size_t)OZ2_MAX_MODULI * r * c), *o2 = malloc((size_t)OZ2_MAX_MODULI * r * c);
        for (int rep = 0; rep < 60; rep++) {
            for (int i = 0; i < r * c; i++)
                X[i] = rnd_double();
            const int per_row = rep & 1;
            /* random shifts with |2^s x| < 2^1023 for every x they apply to:
             * s <= 1022 - ilogb(max |x|), anywhere down to -1200 */
            if (per_row)
                for (int i = 0; i < r; i++) {
                    int emax = -1075;
                    for (int j = 0; j < c; j++)
                        if (X[i * c + j] != 0 && ilogb(X[i * c + j]) > emax) emax = ilogb(X[i * c + j]);
                    const int hi = 1022 - emax;
                    sr[i] = hi - (int32_t)(rnd() % (uint64_t)(hi + 1200 + 1));
                    if (rep % 6 == 1) sr[i] = hi;                    /* largest allowed */
                }
            else
                for (int j = 0; j < c; j++) {
                    int emax = -1075;
                    for (int i = 0; i < r; i++)
                        if (X[i * c + j] != 0 && ilogb(X[i * c + j]) > emax) emax = ilogb(X[i * c + j]);
                    const int hi = 1022 - emax;
                    sc[j] = hi - (int32_t)(rnd() % (uint64_t)(hi + 1200 + 1));
                    if (rep % 6 == 2) sc[j] = hi;
                }
            const int nm = 2 + rep % (OZ2_MAX_MODULI - 1);
            S->residues(X, r, c, per_row ? sr : sc, per_row, nm, o1, (size_t)r * c);
            V->residues(X, r, c, per_row ? sr : sc, per_row, nm, o2, (size_t)r * c);
            ok &= same(o1, o2, (size_t)nm * r * c);
            elems += (long)nm * r * c;
            if (per_row) {   /* transposed writer: the same residues at (j, i) */
                V->residues_t(X, r, c, sr, nm, o2, (size_t)r * c, r);
                for (int t = 0; t < nm; t++)
                    for (int i = 0; i < r; i++)
                        for (int j = 0; j < c; j++)
                            okt &= o1[(size_t)t * r * c + (size_t)i * c + j] == o2[(size_t)t * r * c + (size_t)j * r + i];
                S->residues_t(X, r, c, sr, nm, o2, (size_t)r * c, r);
                for (int t = 0; t < nm; t++)
                    for (int i = 0; i < r; i++)
                        for (int j = 0; j < c; j++)
                            okt &= o1[(size_t)t * r * c + (size_t)i * c + j] == o2[(size_t)t * r * c + (size_t)j * r + i];
            }
        }
        CHECK(ok, "V2 residues bit-identical: %ld residues (random bit patterns, shifts over the valid range, 2..%d moduli)",
              elems, OZ2_MAX_MODULI);
        CHECK(okt, "V2b transposed residue writers (RVV and scalar) = row-major residues at (j, i)");
        free(X); free(o1); free(o2);
    }
    /* V3 reduce */
    {
        int ok = 1;
        const size_t len = 1003;
        int32_t *a1 = malloc(4 * len), *a2 = malloc(4 * len), *p = malloc(4 * len);
        for (int rep = 0; rep < 200; rep++) {
            const int32_t m = oz2_moduli[rep % OZ2_MAX_MODULI];
            for (size_t e = 0; e < len; e++) {
                a1[e] = a2[e] = (int32_t)(rnd() % (uint64_t)m);
                p[e] = (int32_t)(uint32_t)rnd();
            }
            p[0] = INT32_MIN; p[1] = INT32_MAX; p[2] = 0; p[3] = -1; p[4] = m; p[5] = -m;
            S->reduce(a1, p, len, m);
            V->reduce(a2, p, len, m);
            ok &= same(a1, a2, 4 * len);
        }
        CHECK(ok, "V3 reduction mod m bit-identical: 200 x 1003 values (with INT32_MIN, INT32_MAX)");
        free(a1); free(a2); free(p);
    }
    /* V4 CRT (2..OZ2_MAX_MODULI moduli; also the double-double form) */
    {
        int ok = 1, okd = 1;
        long vals = 0;
        const int n = 300;
        int32_t *res = malloc(sizeof(int32_t) * OZ2_MAX_MODULI * n), sB[300];
        double out1[300], out2[300], h1[300], l1[300], h2[300], l2[300];
        for (int nm = 2; nm <= OZ2_MAX_MODULI; nm++) {
            const uint32_t *P = oz2_P_words(nm);
            const int NWd = OZ2_WORDS;
            for (int rep = 0; rep < 20; rep++) {
                for (int j = 0; j < n; j++) {
                    /* X: random below P, or an edge value */
                    uint32_t X[OZ2_WORDS];
                    const int edge = (int)(rnd() % 10);
                    if (edge < 6) {
                        /* 0, 1, P/2-1, P/2, P/2+1, P-1 as base + d */
                        static const uint32_t zero6[OZ2_WORDS] = {0};
                        uint32_t half[OZ2_WORDS];
                        for (int i = 0; i < NWd; i++) half[i] = (P[i] >> 1) | (i + 1 < NWd ? P[i + 1] << 31 : 0);
                        static const int dd[6] = {0, 1, -1, 0, 1, -1};
                        const uint32_t *b = edge <= 1 ? zero6 : edge <= 4 ? half : P;
                        int64_t carry = dd[edge];
                        for (int i = 0; i < NWd; i++) {
                            const int64_t x = (int64_t)b[i] + carry;
                            X[i] = (uint32_t)x;
                            carry = x >> 32;          /* arithmetic: -1 propagates the borrow */
                        }
                    } else {
                        /* random words, reduced below P by masking the top */
                        int top = NWd - 1;
                        while (P[top] == 0) top--;
                        for (int i = 0; i < NWd; i++) X[i] = i < top ? (uint32_t)rnd() : 0;
                        X[top] = P[top] > 1 ? (uint32_t)(rnd() % (P[top] - 1)) : 0;
                    }
                    for (int t = 0; t < nm; t++) {
                        uint64_t r = 0;
                        for (int i = NWd - 1; i >= 0; i--)
                            r = ((r << 32) | X[i]) % (uint64_t)oz2_moduli[t];
                        res[(size_t)t * n + j] = (int32_t)r;
                    }
                    /* scalings from overflow to below the subnormals */
                    const int kind = (int)(rnd() % 4);
                    sB[j] = kind == 0 ? (int32_t)(rnd() % 200) - 100
                          : kind == 1 ? 1100 - (int32_t)(rnd() % 200)   /* very small results */
                          : kind == 2 ? -1000 - (int32_t)(rnd() % 120)  /* overflow */
                          : (int32_t)(rnd() % 2400) - 1200;
                    if (nm > 20) sB[j] += 140;   /* larger X: keep a share of the results finite */
                }
                const int32_t si = (int32_t)(rnd() % 41) - 20;
                S->crt_row(res, (size_t)n, nm, n, si, sB, out1);
                V->crt_row(res, (size_t)n, nm, n, si, sB, out2);
                ok &= same(out1, out2, sizeof out1);
                S->crt_row_dd(res, (size_t)n, nm, n, si, sB, h1, l1);
                V->crt_row_dd(res, (size_t)n, nm, n, si, sB, h2, l2);
                okd &= same(h1, h2, sizeof h1) && same(l1, l2, sizeof l1) && same(h1, out1, sizeof h1);
                vals += n;
            }
        }
        CHECK(ok, "V4 CRT and scaling bit-identical: %ld values (2..%d moduli; X = 0, 1, P/2-1, P/2, P/2+1, P-1, random; "
              "results from overflow to zero)", vals, OZ2_MAX_MODULI);
        CHECK(okd, "V4b double-double CRT bit-identical (hi and lo), and hi = the FP64 result: %ld values", vals);
        free(res);
    }
    /* V5 pipeline */
    {
        int ok = 1;
        long runs = 0;
        static const int sz[][3] = {{1, 1, 1}, {3, 5, 7}, {17, 300, 9}, {64, 64, 64}, {33, 257, 129}, {100, 3, 260}};
        for (int z = 0; z < 6; z++) {
            const int m = sz[z][0], n = sz[z][1], k = sz[z][2];
            double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
            double *C1 = malloc(sizeof(double) * m * n), *C2 = malloc(sizeof(double) * m * n);
            double *Clo = malloc(sizeof(double) * m * n);
            for (int c = 0; c < OZ_NUM_CLASSES; c++)
                for (int nm = 2; nm <= OZ2_MAX_MODULI; nm += 3) {
                    oz_generate(c, -1, (uint64_t)(77 * z + c), m, k, n, A, B);
                    oz2_options o = {NULL, (z == 4 ? 50 : 0), 0, (z == 3 ? 9 : 0)};
                    const int r1 = oz2_gemm_stages(m, n, k, A, B, C1, nm, &o, NULL, NULL, NULL, S);
                    const int r2 = oz2_gemm_stages(m, n, k, A, B, C2, nm, &o, NULL, NULL, NULL, V);
                    ok &= r1 == OZ2_OK && r2 == OZ2_OK && same(C1, C2, sizeof(double) * m * n);
                    /* threads, transposed A planes and the double-double form give the same bits */
                    oz2_backend bt = oz2_backend_ref;
                    bt.fn = igemm_ref_t;
                    bt.a_transposed = 1;
                    oz2_options ot = o;
                    ot.backend = (nm % 2) ? &bt : NULL;
                    ot.threads = 2 + nm % 4;
                    const int r3 = oz2_gemm_stages(m, n, k, A, B, C2, nm, &ot, NULL, NULL, NULL, V);
                    ok &= r3 == OZ2_OK && same(C1, C2, sizeof(double) * m * n);
                    const int r4 = oz2_gemm_dd(m, n, k, A, B, C2, Clo, nm, &ot, NULL, V);
                    ok &= r4 == OZ2_OK && same(C1, C2, sizeof(double) * m * n);
                    /* the stages before the revision (kept for before/after timing) */
                    const int r5 = oz2_gemm_stages(m, n, k, A, B, C2, nm, &o, NULL, NULL, NULL, &oz2_stages_rvv_v1);
                    ok &= r5 == OZ2_OK && same(C1, C2, sizeof(double) * m * n);
                    runs++;
                }
            free(A); free(B); free(C1); free(C2); free(Clo);
        }
        CHECK(ok, "V5 whole Scheme II with RVV stages = with scalar stages, bit for bit: %ld runs "
              "(5 classes, 6 shapes, K blocking, panels, 2..%d moduli; also threaded, transposed A, "
              "double-double hi; and the stage set rvv_v1)", runs, OZ2_MAX_MODULI);
    }
    printf("\n%s: %d failure(s); %ld bytes compared\n", fails ? "FAIL" : "PASS", fails, compared);
    return fails ? 1 : 0;
}
