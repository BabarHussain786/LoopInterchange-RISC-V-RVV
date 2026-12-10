/*
 * S5 packing unit, compiled four times (FP32/FP64 x NR = 4/8). The packing
 * is RQ2's call_packed_rvv_tile_kernel (openmp_kernel_dispatch.h, included
 * unmodified) with its final kernel call suppressed, as RQ2's rvv_adapter.c
 * does, so packing and kernel time are measured separately.
 *
 * s5_pack_*   packs A (all rows) and one strip of B: exactly RQ2's code
 * s5_packA_*  A only, s5_packB_* B only: the same loops, for the "pack A
 *             once" variant; s5_sweep checks that both give the same bits.
 */
#include <stdint.h>
#include <stddef.h>

typedef long BLASLONG;
#if S5_FP64
typedef double INPUT_T;
typedef double OUTPUT_T;
#define OMP_KIND_FP64 1
#define S5_P d
#else
typedef float INPUT_T;
typedef float OUTPUT_T;
#define OMP_KIND_FP32 1
#define S5_P s
#endif
#define OMP_KERNEL_MR 8
#define OMP_KERNEL_NR S5_NR

#define S5_CAT3(a, b, c) a##b##c
#define S5_NAME(f, p, nr) S5_CAT3(f, p, nr)

static int pack_only(BLASLONG M, BLASLONG N, BLASLONG K, INPUT_T alpha, INPUT_T *A, INPUT_T *B,
                     OUTPUT_T *C, BLASLONG ldc)
{
    (void)M; (void)N; (void)K; (void)alpha; (void)A; (void)B; (void)C; (void)ldc;
    return 0;
}
#define KERNEL_SYMBOL pack_only
#include "openmp_kernel_dispatch.h"

int S5_NAME(s5_pack_, S5_P, S5_NR)(BLASLONG M, BLASLONG N, BLASLONG K, BLASLONG n0, BLASLONG full_n,
                                   INPUT_T *A, INPUT_T *B, OUTPUT_T *C, INPUT_T *Ap, INPUT_T *Bp)
{
    return call_packed_rvv_tile_kernel(M, N, K, n0, full_n, A, B, C, Ap, Bp);
}

void S5_NAME(s5_packA_, S5_P, S5_NR)(BLASLONG M, BLASLONG K, const INPUT_T *A, INPUT_T *Ap)
{
    BLASLONG m_top = 0;
    while (m_top < M) {
        const BLASLONG rows = packed_block_size(M - m_top, OMP_KERNEL_MR);
        for (BLASLONG k = 0; k < K; ++k)
            for (BLASLONG row = 0; row < rows; ++row)
                Ap[m_top * K + k * rows + row] = A[k * M + m_top + row];
        m_top += rows;
    }
}

void S5_NAME(s5_packB_, S5_P, S5_NR)(BLASLONG N, BLASLONG K, BLASLONG n0, BLASLONG full_n,
                                     const INPUT_T *B, INPUT_T *Bp)
{
    BLASLONG n_top = 0;
    while (n_top < N) {
        const BLASLONG columns = packed_block_size(N - n_top, OMP_KERNEL_NR);
        for (BLASLONG k = 0; k < K; ++k)
            for (BLASLONG column = 0; column < columns; ++column)
                Bp[n_top * K + k * columns + column] = B[k * full_n + n0 + n_top + column];
        n_top += columns;
    }
}
