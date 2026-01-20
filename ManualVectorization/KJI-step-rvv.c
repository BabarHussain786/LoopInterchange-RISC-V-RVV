// Manual_KJI.c — RVV GEMM with KJI loop order (CORRECTED VERSION)
// Loop: K → J → I
// Vectorizes inner I loop using gather/scatter for non-contiguous access
// -------------------------------------------------------------//

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <riscv_vector.h>

static inline size_t idx(int r, int c, int num_cols) {
    return (size_t)r * (size_t)num_cols + (size_t)c;
}

static bool safe_mul(size_t a, size_t b, size_t *p) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *p = a * b;
    return true;
}

static void fillA(float *A, int rows, int inner) {
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < inner; ++k)
            A[idx(r, k, inner)] = (float)((r + k) % 7 - 3);
}

static void fillB(float *B, int inner, int cols) {
    for (int k = 0; k < inner; ++k)
        for (int c = 0; c < cols; ++c)
            B[idx(k, c, cols)] = (float)(((k - c) % 5) + 1);
}

// -------------------------------------------------------------
// CORRECTED RVV KJI kernel using gather/scatter for strided access
// -------------------------------------------------------------
static void gemm_kji_rvv(int rows, int cols, int inner,
                         const float *A, const float *B, float *C) {
    for (int k = 0; k < inner; ++k) {
        for (int j = 0; j < cols; ++j) {
            float bkj = B[(size_t)k * cols + j];
            size_t vl_b = __riscv_vsetvl_e32m1(1);
            vfloat32m1_t vb = __riscv_vfmv_v_f_f32m1(bkj, vl_b);

            int i = 0;
            while (i < rows) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rows - i);

                // Create vector of row indices: [i, i+1, ..., i+vl-1]
                vuint32m1_t vi = __riscv_vid_v_u32m1(vl);
                vi = __riscv_vadd_vx_u32m1(vi, (uint32_t)i, vl);

                // Compute addresses for A[i][k]: A[i*inner + k]
                vuint64m2_t addr_A = __riscv_vwmulu_vx_u64m2(vi, (uint32_t)inner, vl);
                addr_A = __riscv_vadd_vx_u64m2(addr_A, (uint64_t)k, vl);
                addr_A = __riscv_vmul_vx_u64m2(addr_A, sizeof(float), vl);
                addr_A = __riscv_vadd_vx_u64m2(addr_A, (uint64_t)A, vl);

                // Gather A[i][k] values
                vfloat32m1_t va = __riscv_vloxei64_v_f32m1((const float*)0, addr_A, vl);

                // Compute addresses for C[i][j]: C[i*cols + j]
                vuint64m2_t addr_C = __riscv_vwmulu_vx_u64m2(vi, (uint32_t)cols, vl);
                addr_C = __riscv_vadd_vx_u64m2(addr_C, (uint64_t)j, vl);
                addr_C = __riscv_vmul_vx_u64m2(addr_C, sizeof(float), vl);
                addr_C = __riscv_vadd_vx_u64m2(addr_C, (uint64_t)C, vl);

                // Gather current C[i][j] values
                vfloat32m1_t vc = __riscv_vloxei64_v_f32m1((const float*)0, addr_C, vl);

                // Compute: C[i][j] += A[i][k] * B[k][j]
                vc = __riscv_vfmacc_vv_f32m1(vc, va, vb, vl);

                // Scatter updated values back to C
                __riscv_vsoxei64_v_f32m1((float*)0, addr_C, vc, vl);

                i += vl;
            }
        }
    }
}

int main(int argc, char **argv) {
    int rows = 2048, cols = 2048, inner = 2048;
    if (argc == 4) {
        rows = atoi(argv[1]);
        cols = atoi(argv[2]);
        inner = atoi(argv[3]);
    }

    size_t eA, eB, eC;
    if (!safe_mul(rows, inner, &eA) ||
        !safe_mul(inner, cols, &eB) ||
        !safe_mul(rows, cols, &eC)) {
        fprintf(stderr, "Size overflow.\n");
        return 1;
    }

    float *A = malloc(eA * sizeof(float));
    float *B = malloc(eB * sizeof(float));
    float *C = malloc(eC * sizeof(float));
    if (!A || !B || !C) {
        free(A); free(B); free(C);
        fprintf(stderr, "Allocation failure.\n");
        return 1;
    }

    fillA(A, rows, inner);
    fillB(B, inner, cols);
    memset(C, 0, eC * sizeof(float));

    gemm_kji_rvv(rows, cols, inner, A, B, C);

    printf("C: %dx%d  C[0,0]=%.3f  C[last,last]=%.3f\n",
        rows, cols,
        C[idx(0, 0, cols)],
        C[idx(rows - 1, cols - 1, cols)]
    );
    free(A); free(B); free(C);
    return 0;
}
