// Manual_JIK.c — Manual RVV GEMM with JIK loop order
// Uses strided (indexed) loads/stores to vectorize across 'i' for fixed (j,k)

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <riscv_vector.h>

static inline size_t idx(int r, int c, int ncols) {
    return (size_t)r * (size_t)ncols + (size_t)c;
}

static void fillA(float *A, int rows, int inner) {
    for (int r = 0; r < rows; r++)
        for (int k = 0; k < inner; k++)
            A[idx(r, k, inner)] = (float)((r + k) % 7 - 3);
}

static void fillB(float *B, int inner, int cols) {
    for (int k = 0; k < inner; k++)
        for (int c = 0; c < cols; c++)
            B[idx(k, c, cols)] = (float)(((k - c) % 5) + 1);
}

// Manual RVV JIK: vectorize across 'i' (not 'k')
static void gemm_rvv_jik(int rows, int cols, int inner,
                         const float *A, const float *B, float *C)
{
    // Zero C (since we do +=)
    size_t total = (size_t)rows * cols;
    for (size_t i = 0; i < total; ++i) C[i] = 0.0f;

    // JIK order: j → k → i (we swap k and i internally for vectorization)
    for (int j = 0; j < cols; j++) {
        for (int k = 0; k < inner; k++) {
            float b_val = B[idx(k, j, cols)]; // scalar

            int i = 0;
            while (i < rows) {
                size_t vl = __riscv_vsetvl_e32m1(rows - i);

                // Create vector of indices: [i, i+1, ..., i+vl-1]
                vuint32m1_t vi = __riscv_vid_v_u32m1(vl);
                vi = __riscv_vadd_vx_u32m1(vi, (uint32_t)i, vl);

                // Compute addresses for A[i][k]: A[i*inner + k]
                vuint64m2_t addr_A = __riscv_vwmulu_vx_u64m2(vi, (uint32_t)inner, vl);
                addr_A = __riscv_vadd_vx_u64m2(addr_A, (uint64_t)k, vl);
                addr_A = __riscv_vmul_vx_u64m2(addr_A, sizeof(float), vl);
                addr_A = __riscv_vadd_vx_u64m2(addr_A, (uint64_t)A, vl);

                // Gather A[i][k]
                vfloat32m1_t va = __riscv_vloxei64_v_f32m1((const float*)0, addr_A, vl);

                // Compute addresses for C[i][j]: C[i*cols + j]
                vuint64m2_t addr_C = __riscv_vwmulu_vx_u64m2(vi, (uint32_t)cols, vl);
                addr_C = __riscv_vadd_vx_u64m2(addr_C, (uint64_t)j, vl);
                addr_C = __riscv_vmul_vx_u64m2(addr_C, sizeof(float), vl);
                addr_C = __riscv_vadd_vx_u64m2(addr_C, (uint64_t)C, vl);

                // Gather C[i][j]
                vfloat32m1_t vc = __riscv_vloxei64_v_f32m1((const float*)0, addr_C, vl);

                // Broadcast b_val
                vfloat32m1_t vb = __riscv_vfmv_v_f_f32m1(b_val, vl);

                // vc += va * vb
                vc = __riscv_vfmacc_vv_f32m1(vc, va, vb, vl);

                // Scatter back to C
                __riscv_vsoxei64_v_f32m1((float*)0, addr_C, vc, vl);

                i += vl;
            }
        }
    }
}

int main(int argc, char **argv) {
    int rows = 2048, cols = 2048, inner = 2048;
    if (argc == 4) {
        rows = atoi(argv[1]); cols = atoi(argv[2]); inner = atoi(argv[3]);
    }

    size_t eA = (size_t)rows * inner;
    size_t eB = (size_t)inner * cols;
    size_t eC = (size_t)rows * cols;

    float *A = malloc(eA * sizeof(float));
    float *B = malloc(eB * sizeof(float));
    float *C = malloc(eC * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failed\n");
        free(A); free(B); free(C);
        return 1;
    }

    fillA(A, rows, inner);
    fillB(B, inner, cols);

    gemm_rvv_jik(rows, cols, inner, A, B, C);

    printf("C[0,0] = %.3f  C[last,last] = %.3f\n",
           C[idx(0, 0, cols)], C[idx(rows-1, cols-1, cols)]);

    free(A); free(B); free(C);
    return 0;
}
