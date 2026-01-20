// Manual_KIJ.c — RVV GEMM with KIJ loop order
// Loop: K → I → J
// Vectorizes inner J loop over contiguous B[k][j] and C[i][j]
// -------------------------------------------------------------//

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <riscv_vector.h>

static inline size_t row_major_index(int row, int col, int num_cols) {
    return (size_t)row * (size_t)num_cols + (size_t)col;
}

static bool safe_size_multiply(size_t a, size_t b, size_t *product) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *product = a * b;
    return true;
}

static void fill_matrix_A_deterministic(float *A, int rows, int inner) {
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < inner; ++k)
            A[row_major_index(r, k, inner)] = (float)((r + k) % 7 - 3);
}

static void fill_matrix_B_deterministic(float *B, int inner, int cols) {
    for (int k = 0; k < inner; ++k)
        for (int c = 0; c < cols; ++c)
            B[row_major_index(k, c, cols)] = (float)(((k - c) % 5) + 1);
}

// -------------------------------------------------------------
// RVV KIJ kernel (fixed with __riscv_ prefix)
// -------------------------------------------------------------
static void gemm_kij_rvv(int rows, int cols, int inner,
                         const float *A, const float *B, float *C) {
    for (int k = 0; k < inner; ++k) {
        const float *brow = &B[(size_t)k * cols]; // B[k, :]
        for (int i = 0; i < rows; ++i) {
            float aik = A[(size_t)i * inner + k];
            float *crow = &C[(size_t)i * cols];   // C[i, :]

            size_t j = 0;
            while (j < (size_t)cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)cols - j);
                vfloat32m1_t vb = __riscv_vle32_v_f32m1(&brow[j], vl);
                vfloat32m1_t vc = __riscv_vle32_v_f32m1(&crow[j], vl);
                vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(vc, aik, vb, vl);
                __riscv_vse32_v_f32m1(&crow[j], vout, vl);
                j += vl;
            }
        }
    }
}

int main(int argc, char **argv) {
    int rows = 2048, cols = 2048, inner = 2048;
    if (argc == 4) {
        rows  = atoi(argv[1]);
        cols  = atoi(argv[2]);
        inner = atoi(argv[3]);
    }

    size_t elems_A, elems_B, elems_C;
    if (!safe_size_multiply((size_t)rows, inner, &elems_A) ||
        !safe_size_multiply((size_t)inner, cols, &elems_B) ||
        !safe_size_multiply((size_t)rows, cols, &elems_C)) {
        fprintf(stderr, "Size overflow.\n");
        return 1;
    }

    float *A = malloc(elems_A * sizeof(float));
    float *B = malloc(elems_B * sizeof(float));
    float *C = malloc(elems_C * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failure.\n");
        free(A); free(B); free(C);
        return 1;
    }

    fill_matrix_A_deterministic(A, rows, inner);
    fill_matrix_B_deterministic(B, inner, cols);
    memset(C, 0, elems_C * sizeof(float)); // REQUIRED

    gemm_kij_rvv(rows, cols, inner, A, B, C);

    printf("C is %dx%d. Samples: C[0,0] = %.3f   C[last,last] = %.3f\n",
           rows, cols,
           C[row_major_index(0, 0, cols)],
           C[row_major_index(rows - 1, cols - 1, cols)]);

    free(A); free(B); free(C);
    return 0;
}
