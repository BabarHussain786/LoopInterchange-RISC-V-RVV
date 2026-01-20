// gemm_descriptive_commented_kij.c
// ---------------------------------------------------------------------------
// Purpose: GEMM with **KIJ** loop order (row-major).
//   Computes: C = A(rows×inner) * B(inner×cols) -> C(rows×cols)
//
// Why KIJ:
//   - Outer over shared dim k, then rows i, inner over cols j.
//   - For each (k,i): broadcast A[i,k] across B's row k into C's row i.
//   - Keeps B rows and C rows contiguous (cache-friendly).
//   - Uses += accumulation → **C must be zeroed** first.
//
// Build:
//   gcc -O2 gemm_descriptive_commented_kij.c -o gemm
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
// KIJ kernel (row-major):
//   for k in [0..inner)
//     for i in [0..rows)
//       aik = A[i,k];
//       for j in [0..cols)  C[i,j] += aik * B[k,j];
//
// Notes:
//   - Accumulates into C → **memset C to zero** before calling.
//   - `crow` points to C's row i; `brow` points to B's row k.
// ---------------------------------------------------------------------------
static void gemm_kij(int rows, int cols, int inner,
                     const float *A, const float *B, float *C) {
    for (int k = 0; k < inner; ++k) {                       // shared dimension
        const float *brow = &B[(size_t)k * (size_t)cols];   // B row k (contiguous)
        for (int i = 0; i < rows; ++i) {                    // output row
            float *crow = &C[(size_t)i * (size_t)cols];     // C row i (contiguous)
            const float aik = A[row_major_index(i, k, inner)];
            for (int j = 0; j < cols; ++j) {                // output col
                crow[j] += aik * brow[j];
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

    gemm_kij(rows, cols, inner, A, B, C);

    printf("C is %dx%d. Samples: C[0,0]=%.3f  C[last,last]=%.3f\n",
           rows, cols,
           C[row_major_index(0, 0, cols)],
           C[row_major_index(rows - 1, cols - 1, cols)]);

    free(A); free(B); free(C);
    return 0;
}

