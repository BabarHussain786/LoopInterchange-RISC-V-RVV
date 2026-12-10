/* Table of the RQ2 native kernels (generated: s5_variants.c). */
#ifndef S5_VARIANTS_H
#define S5_VARIANTS_H
typedef struct {
    const char *name;
    int fp64;          /* 1: FP64 (dgemm), 0: FP32 (sgemm) */
    int nr;            /* tile 8 x nr */
    const char *lmul;  /* mf2, 1, 2, 4, 8 */
    int unroll;
    void (*fn)(void);  /* cast to s5_dkernel / s5_skernel */
} s5_variant;
typedef int (*s5_dkernel)(long, long, long, double, double *, double *, double *, long);
typedef int (*s5_skernel)(long, long, long, float, float *, float *, float *, long);
extern const s5_variant s5_variants[];
extern const int s5_num_variants;
#endif
