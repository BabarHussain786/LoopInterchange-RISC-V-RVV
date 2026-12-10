/* Prints a checksum (FNV-1a) of the Scheme II results and shifts for every
 * input class, several shapes and numbers of moduli. Identical output on two
 * machines means bit-identical Scheme II results there (roadmap gate P1). */
#include "oz2.h"
#include "inputs.h"

#include <inttypes.h>

/* -DOZ2_DIGEST_RVV: the same digest with the RVV stages of S7 */
#ifdef OZ2_DIGEST_RVV
extern const oz2_stages oz2_stages_rvv;
#define STAGES (&oz2_stages_rvv)
#else
#define STAGES NULL
#endif
#include <stdio.h>
#include <stdlib.h>

static uint64_t fnv(const void *p, size_t bytes, uint64_t h)
{
    const unsigned char *c = p;
    for (size_t i = 0; i < bytes; i++) {
        h ^= c[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(void)
{
    static const int dims[][3] = {{8, 8, 8}, {37, 53, 29}, {64, 96, 64}};
    static const int nms[] = {2, 4, 8, 14, 15, 16, 20, 30, 40};   /* 30, 40: revision 2026-12 */
    int rc_all = 0;
    for (int c = 0; c < OZ_NUM_CLASSES; c++)
        for (size_t d = 0; d < sizeof dims / sizeof dims[0]; d++)
            for (size_t q = 0; q < sizeof nms / sizeof nms[0]; q++) {
                const int m = dims[d][0], k = dims[d][1], n = dims[d][2];
                double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
                double *C = malloc(sizeof(double) * m * n);
                int32_t *sA = malloc(sizeof(int32_t) * m), *sB = malloc(sizeof(int32_t) * n);
                oz_generate(c, c == OZ_WIDE_EXPONENT ? 10.0 : -1, 100 + d, m, k, n, A, B);
                oz2_options o = {NULL, 0, 1, 0};
                oz2_stats st;
                const int rc = oz2_gemm_stages(m, n, k, A, B, C, nms[q], &o, &st, NULL, NULL, STAGES);
                oz2_shifts(m, k, A, 1, nms[q], sA);
                oz2_shifts(k, n, B, 0, nms[q], sB);
                uint64_t h = fnv(C, sizeof(double) * m * n, 0xcbf29ce484222325ULL);
                h = fnv(sA, sizeof(int32_t) * m, h);
                h = fnv(sB, sizeof(int32_t) * n, h);
                printf("%s m=%d k=%d n=%d moduli=%d rc=%d int64_mismatch=%ld %016" PRIx64 "\n",
                       oz_class_name(c), m, k, n, nms[q], rc, st.int64_mismatches, h);
                rc_all |= rc;
                free(A); free(B); free(C); free(sA); free(sB);
            }
    /* double-double results (revision 2026-12): digest of hi and lo */
    {
        static const int nmd[] = {14, 30, 40};
        for (int c = 0; c < OZ_NUM_CLASSES; c++)
            for (size_t d = 0; d < sizeof dims / sizeof dims[0]; d++)
                for (size_t q = 0; q < sizeof nmd / sizeof nmd[0]; q++) {
                    const int m = dims[d][0], k = dims[d][1], n = dims[d][2];
                    double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
                    double *C = malloc(sizeof(double) * m * n), *L = malloc(sizeof(double) * m * n);
                    oz_generate(c, c == OZ_WIDE_EXPONENT ? 10.0 : -1, 100 + d, m, k, n, A, B);
                    oz2_options o = {NULL, 0, 1, 0};
                    oz2_stats st;
                    const int rc = oz2_gemm_dd(m, n, k, A, B, C, L, nmd[q], &o, &st, STAGES);
                    uint64_t h = fnv(C, sizeof(double) * m * n, 0xcbf29ce484222325ULL);
                    h = fnv(L, sizeof(double) * m * n, h);
                    printf("dd %s m=%d k=%d n=%d moduli=%d rc=%d int64_mismatch=%ld %016" PRIx64 "\n",
                           oz_class_name(c), m, k, n, nmd[q], rc, st.int64_mismatches, h);
                    rc_all |= rc;
                    free(A); free(B); free(C); free(L);
                }
    }
    return rc_all ? 1 : 0;
}
