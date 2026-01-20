// gemm_descriptive_commented_kji.c
// ---------------------------------------------------------------------------
// Purpose: GEMM with **KJI** loop order (row-major).
//   Computes: C = A(rows×inner) * B(inner×cols) -> C(rows×cols)
//
// Why KJI:
//   - Outer over shared dim k, then columns j, inner over rows i.
//   - For each (k,j): use scalar b = B[k,j] and add A[* ,k] * b into C[* ,j].
//   - Both A column and C column are strided in row-major → usually least
//     cache-friendly, but still correct. Requires C to be zeroed.
//
// Build:
//   gcc -O2 gemm_descriptive_commented_kji.c -o gemm
// Run:
//   ./gemm                 // defaults: 2048 2048 2048
//   ./gemm rows cols inner // e.g., ./gemm 128 256 64
// ---------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

// Row-major index helper: index = row * num_cols + col
static inline size_t row_major_index(int row, int col, int num_cols) {
    return (size_t)row * (size_t)num_cols + (size_t)col;
}

// Overflow-checked size multiply for allocation counts
static bool safe_size_multiply(size_t a, size_t b, size_t *product) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *product = a * b;
    return true;
}

// Deterministic fillers (repeatable patterns)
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

// ---------------------------------------------------------------------------
// KJI kernel (row-major):
//   for k in [0..inner)
//     for j in [0..cols)
//       b = B[k,j];
//       for i in [0..rows)  C[i,j] += A[i,k] * b;
//
// Notes:
//   - Accumulates into C → **memset C to zero** before calling.
//   - Access patterns: A[i,k] (column stride), C[i,j] (column stride).
// ---------------------------------------------------------------------------
static void gemm_kji(int rows, int cols, int inner,
                     const float *A, const float *B, float *C) {
    for (int k = 0; k < inner; ++k) {                    // shared dimension
        for (int j = 0; j < cols; ++j) {                 // output column
            const float bkj = B[(size_t)k * (size_t)cols + (size_t)j];
            for (int i = 0; i < rows; ++i) {             // walk down column j
                C[(size_t)i * (size_t)cols + (size_t)j] +=
                    A[(size_t)i * (size_t)inner + (size_t)k] * bkj;
            }
        }
    }
}

int main(int argc, char **argv) {
    int rows = 2048, cols = 2048, inner = 2048; // defaults
    if (argc == 4) {
        rows  = atoi(argv[1]);
        cols  = atoi(argv[2]);
        inner = atoi(argv[3]);
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [rows cols inner]\n", argv[0]);
        return 1;
    }
    if (rows <= 0 || cols <= 0 || inner <= 0) {
        fprintf(stderr, "All sizes must be positive. Example: %s 128 256 64\n", argv[0]);
        return 1;
    }

    size_t elems_A, elems_B, elems_C;
    if (!safe_size_multiply((size_t)rows,  (size_t)inner, &elems_A) ||
        !safe_size_multiply((size_t)inner, (size_t)cols,  &elems_B) ||
        !safe_size_multiply((size_t)rows,  (size_t)cols,  &elems_C)) {
        fprintf(stderr, "Size overflow computing element counts.\n");
        return 1;
    }

    float *A = (float*)malloc(elems_A * sizeof(float));
    float *B = (float*)malloc(elems_B * sizeof(float));
    float *C = (float*)malloc(elems_C * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failed (try smaller sizes).\n");
        free(A); free(B); free(C);
        return 1;
    }

    fill_matrix_A_deterministic(A, rows, inner);
    fill_matrix_B_deterministic(B, inner, cols);
    memset(C, 0, elems_C * sizeof(float)); // REQUIRED for += accumulation

    gemm_kji(rows, cols, inner, A, B, C);

    printf("C is %dx%d. Samples: C[0,0]=%.3f  C[last,last]=%.3f\n",
           rows, cols,
           C[row_major_index(0, 0, cols)],
           C[row_major_index(rows - 1, cols - 1, cols)]);

    free(A); free(B); free(C);
    return 0;
}

