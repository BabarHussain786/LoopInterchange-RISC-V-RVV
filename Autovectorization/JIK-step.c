// gemm_descriptive_commented_jik.c
// ---------------------------------------------------------------------------
// Purpose:
//   Same clean GEMM template, but with **JIK loop order** (row-major).
//   Computes: C = A(rows×inner) * B(inner×cols) -> C(rows×cols)
//
// Why JIK:
//   - Outer over columns (j), then rows (i), inner reduction (k).
//   - Computes one C[i,j] at a time with a local accumulator (no need to pre-zero C).
//   - Correctness baseline with a different traversal pattern.
//
// Build:
//   gcc -O2 gemm_descriptive_commented_jik.c -o gemm
// Run:
//   ./gemm                 // defaults: 2048 2048 2048
//   ./gemm rows cols inner // e.g., ./gemm 128 256 64
// ---------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>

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

// Deterministic fillers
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
// JIK kernel (row-major):
//   for j in [0..cols)
//     for i in [0..rows)
//       sum = 0; for k in [0..inner) sum += A[i,k]*B[k,j];
//       C[i,j] = sum;
// Notes:
//   - Uses an accumulator and assigns once; **no need to zero C** beforehand.
// ---------------------------------------------------------------------------
static void gemm_jik(int rows, int cols, int inner,
                     const float *A, const float *B, float *C) {
    for (int j = 0; j < cols; ++j) {                 // output column
        for (int i = 0; i < rows; ++i) {             // output row
            float sum = 0.0f;
            const float *arow = &A[(size_t)i * (size_t)inner]; // A row i
            for (int k = 0; k < inner; ++k) {        // reduction
                sum += arow[k] * B[(size_t)k * (size_t)cols + j];
            }
            C[(size_t)i * (size_t)cols + j] = sum;   // write C[i,j]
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
    // No need to pre-zero C for JIK (we assign, not accumulate).

    gemm_jik(rows, cols, inner, A, B, C);

    printf("C is %dx%d. Samples: C[0,0]=%.3f  C[last,last]=%.3f\n",
           rows, cols,
           C[row_major_index(0, 0, cols)],
           C[row_major_index(rows - 1, cols - 1, cols)]);

    free(A); free(B); free(C);
    return 0;
}

