/*
 * Bit-equality gate (roadmap stages A1 / P1): the 105 Scheme II results of
 * S4's oz2_digest, computed with a chosen back-end, stage set and panel
 * size, printed in exactly oz2_digest's format. Identical output to
 * reference_digests/oz2_digest.txt (host, C reference) means bit-identical
 * results. Every INT8 product is also checked against INT64.
 *
 * Usage: oz2_gate [--backend ref|rvv|ime|hetero] [--stages scalar|rvv] [--panel N] [--cpu C]
 *        [--ime-workers 4 --rvv-workers 4 --ime-share 0.5 --dynamic --ime-as-rvv]
 *        [--stage-threads N] [--a-layout transposed|row]
 * The output must be the same for every stage thread count and A layout.
 */
#include "inputs.h"
#include "s9_select.h"

#include <inttypes.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    const char *backend = "ref", *stages = "scalar";
    long panel = 0;
    int cpu = -1;
    s9_hopt ho = S9_HOPT_DEFAULT;
    for (int a = 1; a < argc; a++) {
        const char *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (s9_parse_hopt(&ho, argc, argv, &a)) continue;
        if (x && !strcmp(argv[a], "--backend")) { backend = x; a++; }
        else if (x && !strcmp(argv[a], "--stages")) { stages = x; a++; }
        else if (x && !strcmp(argv[a], "--panel")) { panel = atol(x); a++; }
        else if (x && !strcmp(argv[a], "--cpu")) { cpu = atoi(x); a++; }
        else { fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
    }
    s9_sel sel;
    if (s9_select(&sel, backend, stages, cpu, &ho) != 0)
        return 3;
    /* the same cases as ozaki_scheme2/tests/oz2_digest.c */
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
                const int sthreads = s9_stage_threads(&sel, &ho);
                oz2_options o = {&sel.be, 0, 1, panel, sthreads, NULL,
                                 sthreads > 1 ? s9_pin_stage_thread : NULL, &sel};
                oz2_stats st;
                const int rc = oz2_gemm_stages(m, n, k, A, B, C, nms[q], &o, &st, NULL, NULL, sel.stages);
                oz2_shifts(m, k, A, 1, nms[q], sA);
                oz2_shifts(k, n, B, 0, nms[q], sB);
                uint64_t h = s9_fnv(C, sizeof(double) * m * n, 0xcbf29ce484222325ULL);
                h = s9_fnv(sA, sizeof(int32_t) * m, h);
                h = s9_fnv(sB, sizeof(int32_t) * n, h);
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
                    const int sthreads = s9_stage_threads(&sel, &ho);
                    oz2_options o = {&sel.be, 0, 1, panel, sthreads, NULL,
                                     sthreads > 1 ? s9_pin_stage_thread : NULL, &sel};
                    oz2_stats st;
                    const int rc = oz2_gemm_dd(m, n, k, A, B, C, L, nmd[q], &o, &st, sel.stages);
                    uint64_t h = s9_fnv(C, sizeof(double) * m * n, 0xcbf29ce484222325ULL);
                    h = s9_fnv(L, sizeof(double) * m * n, h);
                    printf("dd %s m=%d k=%d n=%d moduli=%d rc=%d int64_mismatch=%ld %016" PRIx64 "\n",
                           oz_class_name(c), m, k, n, nmd[q], rc, st.int64_mismatches, h);
                    rc_all |= rc;
                    free(A); free(B); free(C); free(L);
                }
    }
    s9_release(&sel);
    return rc_all ? 1 : 0;
}
