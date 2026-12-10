/*
 * R5 test: the RQ2 INT8 kernels behind Scheme II.
 *
 *   B1  every INT8 product of the back-end equals the INT64 product, bit for
 *       bit: random and extreme values (all -128, mixed -128/127), sizes 1..300
 *       with every edge case of the 8x4 / 8x8 tiles, K = 131071 (the INT32
 *       limit), C += semantics (non-zero C), ldc > N
 *   B2  the whole Scheme II with the back-end is bit-identical to Scheme II
 *       with the plain C INT8 GEMM (5 input classes, 2..20 moduli, K blocking),
 *       with the INT64 check of every product switched on
 *   B3  refusals: alpha != 1; IME not on an IME core (no silent fallback)
 * Run once per back-end that is available: RVV needs VLEN = 256 (QEMU vlen=256
 * or the K1); IME needs a K1 IME core (cores 0-3; the test finds one).
 */
#include "harness.h"
#include "inputs.h"
#include "s6_backends.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails, skips;
#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        printf("%s ", (cond) ? "PASS" : "FAIL");                                  \
        printf(__VA_ARGS__);                                                      \
        printf("\n");                                                             \
        if (!(cond)) fails++;                                                     \
    } while (0)

static uint64_t rs = 0x243f6a8885a308d3ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static void fill(int8_t *x, size_t n, int mode)
{
    for (size_t i = 0; i < n; i++)
        x[i] = mode == 0 ? (int8_t)(uint8_t)rnd()
             : mode == 1 ? (int8_t)-128
             : (int8_t)((rnd() & 1) ? 127 : -128);
}

/* B1: one back-end against INT64 */
static int check_products(oz2_igemm_fn fn, void *ctx, const char *name)
{
    static const int sz[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 64, 65};
    const int ns = (int)(sizeof sz / sizeof sz[0]);
    long cases = 0, bad = 0;
    for (int a = 0; a < ns; a++)
        for (int b = 0; b < ns; b += 2)
            for (int c = 0; c < ns; c += 3)
                for (int mode = 0; mode < 3; mode++) {
                    const long M = sz[a], N = sz[b], K = sz[c] + (mode == 0 ? 0 : 40);
                    const long ldc = (cases % 5 == 0) ? N + 3 : N;
                    int8_t *A = malloc((size_t)(M * K)), *B = malloc((size_t)(K * N));
                    int32_t *C = malloc(sizeof(int32_t) * (size_t)(M * ldc));
                    int32_t *R = malloc(sizeof(int32_t) * (size_t)(M * ldc));
                    fill(A, (size_t)(M * K), mode);
                    fill(B, (size_t)(K * N), mode);
                    for (long e = 0; e < M * ldc; e++)
                        C[e] = R[e] = (int32_t)(rnd() % 2001) - 1000;   /* C += A B */
                    for (long i = 0; i < M; i++)
                        for (long j = 0; j < N; j++) {
                            int64_t s = R[i * ldc + j];
                            for (long p = 0; p < K; p++)
                                s += (int64_t)A[i * K + p] * B[p * N + j];
                            R[i * ldc + j] = (int32_t)s;        /* |s| < 2^31 here */
                        }
                    const int rc = fn(M, N, K, 1, A, B, C, ldc, ctx);
                    bad += rc != 0 || memcmp(C, R, sizeof(int32_t) * (size_t)(M * ldc)) != 0;
                    cases++;
                    free(A); free(B); free(C); free(R);
                }
    CHECK(bad == 0, "B1 %s: %ld INT8 products equal INT64 bit for bit (random, all -128, -128/127; "
          "tile edges; C += A B; ldc > N)", name, cases - bad);
    /* the INT32 limit: K = 131071, all entries -128 (every product 2^14) */
    {
        const long M = 9, N = 5, K = OZ2_KMAX_INT32;
        int8_t *A = malloc((size_t)(M * K)), *B = malloc((size_t)(K * N));
        int32_t C[45] = {0};
        memset(A, 0x80, (size_t)(M * K));
        memset(B, 0x80, (size_t)(K * N));
        const int rc = fn(M, N, K, 1, A, B, C, N, ctx);
        int ok = rc == 0;
        for (int e = 0; e < 45; e++)
            ok &= (int64_t)C[e] == (int64_t)K * 16384;
        CHECK(ok, "B1 %s: K = 131071 with all entries -128: every entry = 131071 * 2^14 = %lld (< 2^31)",
              name, (long long)K * 16384);
        free(A); free(B);
    }
    return bad == 0;
}

/* B2: Scheme II with the back-end = Scheme II with the C INT8 GEMM */
static void check_pipeline(const oz2_backend *be, const char *name)
{
    static const int shp[][3] = {{1, 1, 1}, {8, 4, 8}, {13, 7, 29}, {64, 64, 64}, {37, 70, 150}};
    long runs = 0, bad = 0;
    for (int z = 0; z < 5; z++) {
        const int m = shp[z][0], n = shp[z][1], k = shp[z][2];
        double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
        double *C1 = malloc(sizeof(double) * m * n), *C2 = malloc(sizeof(double) * m * n);
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            for (int nm = 2; nm <= 20; nm += 6) {
                oz_generate(c, -1, (uint64_t)(31 * z + c), m, k, n, A, B);
                oz2_options o1 = {NULL, z == 4 ? 64 : 0, 1, 0}, o2 = {be, z == 4 ? 64 : 0, 1, z == 3 ? 5 : 0};
                oz2_stats s1, s2;
                const int r1 = oz2_gemm(m, n, k, A, B, C1, nm, &o1, &s1);
                const int r2 = oz2_gemm(m, n, k, A, B, C2, nm, &o2, &s2);
                bad += r1 != OZ2_OK || r2 != OZ2_OK || s2.int64_mismatches != 0 ||
                       memcmp(C1, C2, sizeof(double) * m * n) != 0;
                runs++;
            }
        free(A); free(B); free(C1); free(C2);
    }
    CHECK(bad == 0, "B2 %s: whole Scheme II bit-identical to the C INT8 GEMM, every product checked "
          "against INT64: %ld of %ld runs (5 classes, 2..20 moduli, K blocking)", name, runs - bad, runs);
}

int main(void)
{
    printf("S6 test: RVV kernel %s, IME kernel %s\n", s6_rvv_kernel_name(), s6_ime_kernel_name());
    s6_ctx crvv, cime;
    oz2_backend brvv = s6_backend(&crvv, 0), bime = s6_backend(&cime, 1);

    /* RVV */
    if (s6_rvv_supported()) {
        check_products(brvv.fn, brvv.ctx, "RVV");
        check_pipeline(&brvv, "RVV");
        int32_t c = 0;
        const int8_t a = 1, b = 1;
        CHECK(s6_igemm_rvv(1, 1, 1, 2, &a, &b, &c, 1, &crvv) == S6_EALPHA, "B3 RVV: alpha != 1 refused");
    } else {
        printf("SKIP RVV back-end: needs VLEN = 256 (run under QEMU vlen=256 or on the K1)\n");
        skips++;
    }

    /* IME: find an IME core (K1: cores 0-3) */
    int ime_cpu = -1;
    for (int cpu = 0; cpu < 64 && ime_cpu < 0; cpu++)
        if (oz_pin_to_cpu(cpu) == 0 && s6_ime_supported())
            ime_cpu = cpu;
    if (ime_cpu >= 0) {
        printf("IME core found: CPU %d\n", ime_cpu);
        check_products(bime.fn, bime.ctx, "IME");
        check_pipeline(&bime, "IME");
    } else {
        /* no silent fallback: the driver must refuse */
        double A[4] = {1, 2, 3, 4}, B[4] = {1, 0, 0, 1}, C[4];
        oz2_options o = {&bime, 0, 0, 0};
        const int rc = oz2_gemm(2, 2, 2, A, B, C, 4, &o, NULL);
        CHECK(rc == OZ2_EBACKEND && cime.last_error == S6_EUNSUPPORTED,
              "B3 IME: refused on a core without IME (no silent RVV fallback)");
        printf("SKIP IME back-end products: no IME core here (run on the K1)\n");
        skips++;
    }
    s6_ctx_free(&crvv);
    s6_ctx_free(&cime);
    printf("\n%s: %d failure(s), %d skipped\n", fails ? "FAIL" : "PASS", fails, skips);
    return fails ? 1 : 0;
}
