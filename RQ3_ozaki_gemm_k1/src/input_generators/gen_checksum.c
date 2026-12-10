/* Prints a checksum (FNV-1a, 64 bit) of the bytes of A and B for every class
 * and a few seeds and sizes. Run on two machines: identical output means the
 * generators produce bit-identical inputs there. */
#include "inputs.h"

#include <inttypes.h>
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
    static const int sizes[][3] = {{8, 8, 8}, {33, 17, 9}, {64, 128, 64}};
    static const uint64_t seeds[] = {1, 20261115, 0xFFFFFFFFFFFFFFFFULL};
    for (int c = 0; c < OZ_NUM_CLASSES; c++)
        for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++)
            for (size_t q = 0; q < sizeof seeds / sizeof seeds[0]; q++) {
                const int m = sizes[s][0], k = sizes[s][1], n = sizes[s][2];
                double *A = malloc(sizeof(double) * m * k), *B = malloc(sizeof(double) * k * n);
                oz_generate(c, -1, seeds[q], m, k, n, A, B);
                uint64_t h = fnv(A, sizeof(double) * m * k, 0xcbf29ce484222325ULL);
                h = fnv(B, sizeof(double) * k * n, h);
                printf("%s m=%d k=%d n=%d seed=%" PRIu64 " %016" PRIx64 "\n",
                       oz_class_name(c), m, k, n, seeds[q], h);
                free(A);
                free(B);
            }
    /* oz_det_log on a fixed set of values */
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 1; i <= 100000; i++) {
        const double x = (double)i * 1.37e-3;
        const double l = oz_det_log(x);
        h = fnv(&l, sizeof l, h);
    }
    printf("det_log %016" PRIx64 "\n", h);
    return 0;
}
