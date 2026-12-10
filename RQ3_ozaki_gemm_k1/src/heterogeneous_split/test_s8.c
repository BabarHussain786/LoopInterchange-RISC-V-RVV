/*
 * R9 test: the heterogeneous back-end gives the same bits as the C reference
 * for every split and schedule, and assigns the products as specified.
 *
 *   H1  static splits (IME share 0, 1/4, 1/2, 3/4, 1) and dynamic scheduling,
 *       5 classes, several shapes, K blocking and row panels, every product
 *       checked against INT64: results bit-identical to the C reference
 *   H2  product counts per worker follow the split (static) and add up to
 *       nmod x blocks x panels (both schedules)
 *   H3  an IME worker away from an IME core refuses (no silent fallback)
 * On the K1 (IME cores found) the IME workers run on IME; elsewhere (QEMU) the
 * "IME" workers use the RVV back-end (ime_as_rvv, a scheduling test only).
 */
#include "harness.h"
#include "inputs.h"
#include "s8_hetero.h"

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

int main(void)
{
    /* is there an IME core? (K1: cores 0-3) */
    int ime_cpu = -1;
    for (int cpu = 0; cpu < 64 && ime_cpu < 0; cpu++)
        if (oz_pin_to_cpu(cpu) == 0 && s6_ime_supported())
            ime_cpu = cpu;
    const int real = ime_cpu >= 0;
    printf("S8 test: %s\n", real ? "IME cores found: real heterogeneous run"
                                 : "no IME core: IME workers use RVV (scheduling test only)");
    if (!s6_rvv_supported() && !real) {
        printf("SKIP: needs VLEN 256 (QEMU vlen=256 or the K1)\n");
        return 0;
    }
    static const int shp[][3] = {{8, 8, 8}, {37, 53, 29}, {64, 64, 64}, {5, 70, 140}};
    static const double shares[] = {0, 0.25, 0.5, 0.75, 1};
    long runs = 0, bad = 0, count_bad = 0;
    for (int z = 0; z < 4; z++) {
        const int m = shp[z][0], k = shp[z][1], n = shp[z][2];
        double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
        double *C0 = malloc(sizeof(double) * m * n), *C1 = malloc(sizeof(double) * m * n);
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            for (int nm = 4; nm <= 20; nm += 8)
                for (int sch = 0; sch < 6; sch++) {
                    oz_generate(c, -1, (uint64_t)(17 * z + c), m, k, n, A, B);
                    const long kb = z == 3 ? 64 : 0, pan = z == 1 ? 10 : 0;
                    oz2_options o0 = {NULL, kb, 1, pan};
                    oz2_gemm(m, n, k, A, B, C0, nm, &o0, NULL);
                    s8_ctx x;
                    s8_init(&x, 2, 2, sch < 5 ? shares[sch] : 0.5, sch == 5);
                    x.ime_as_rvv = !real;
                    if (!real)
                        for (int w = 0; w < S8_MAX_WORKERS; w++) x.ime_cpus[w] = x.rvv_cpus[w] = -1;
                    oz2_backend be = s8_backend(&x);
                    oz2_options o1 = {&be, kb, 1, pan};
                    oz2_stats st;
                    const int rc = oz2_gemm(m, n, k, A, B, C1, nm, &o1, &st);
                    bad += rc != OZ2_OK || st.int64_mismatches || memcmp(C0, C1, sizeof(double) * m * n);
                    /* H2 */
                    const long blocks = (k + (kb ? kb : k) - 1) / (kb ? kb : k);
                    const long total = (long)nm * blocks * st.panels;
                    long sum = 0, ime = 0;
                    for (int w = 0; w < 4; w++) sum += x.products[w];
                    ime = x.products[0] + x.products[1];
                    count_bad += sum != total || st.int8_products != total;
                    if (sch < 5)
                        count_bad += ime != lround(shares[sch] * nm) * blocks * st.panels;
                    s8_free(&x);
                    runs++;
                }
        free(A); free(B); free(C0); free(C1);
    }
    CHECK(bad == 0, "H1 heterogeneous Scheme II bit-identical to the C reference, every product checked "
          "against INT64: %ld of %ld runs (static shares 0..1, dynamic; 5 classes; K blocks; panels)",
          runs - bad, runs);
    CHECK(count_bad == 0, "H2 products per worker group follow the split and add up (%ld runs)", runs);
    if (!real) {
        double A[4] = {1, 2, 3, 4}, B[4] = {1, 0, 0, 1}, C[4];
        s8_ctx x;
        s8_init(&x, 1, 1, 0.5, 0);
        for (int w = 0; w < S8_MAX_WORKERS; w++) x.ime_cpus[w] = x.rvv_cpus[w] = -1;
        oz2_backend be = s8_backend(&x);
        oz2_options o = {&be, 0, 0, 0};
        CHECK(oz2_gemm(2, 2, 2, A, B, C, 4, &o, NULL) == OZ2_EBACKEND,
              "H3 an IME worker away from an IME core refuses (no silent RVV fallback)");
        s8_free(&x);
    }
    printf("\n%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
