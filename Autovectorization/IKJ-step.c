// gemm_descriptive_commented_ikj.c
// ---------------------------------------------------------------------------
// Purpose:
//   A clean, easy-to-read GEMM in C using row-major layout, but with
//   **IKJ loop order**. It computes:
//       C = A(rows×inner) * B(inner×cols) -> C(rows×cols).
//
// Why IKJ:
//   - For each A[i,k], we add aik * B[k,*] into C[i,*].
//   - Keeps B rows and C rows contiguous in memory (nice for caches).
//   - Requires C to be zero-initialized (we use += accumulation).
//
// Build examples:
//   gcc -O2 gemm_descriptive_commented_ikj.c -o gemm          // faster, may autovectorize
//   gcc -O0 gemm_descriptive_commented_ikj.c -o gemm          // strict scalar baseline
//   gcc -O2 -fno-tree-vectorize -fno-unroll-loops 
//       gemm_descriptive_commented_ikj.c -o gemm              // optimized but no auto-SIMD
//
// Run:
//   ./gemm                    // defaults: 2048 2048 2048
//   ./gemm rows cols inner    // custom sizes, e.g., ./gemm 128 256 64
// ---------------------------------------------------------------------------

#include <stdio.h>    // printf, fprintf
#include <stdlib.h>   // malloc, free, atoi
#include <stdint.h>   // SIZE_MAX
#include <stdbool.h>  // bool, true, false
#include <string.h>   // memset

// ---------------------------------------------------------------------------
// row_major_index
// Converts (row, col) into a flat 1-D index for a row-major matrix that has
// 'num_cols' columns. We return size_t for safety with large matrices.
// Formula (row-major): index = row * num_cols + col
// ---------------------------------------------------------------------------
static inline size_t row_major_index(int row, int col, int num_cols) {
    return (size_t)row * (size_t)num_cols + (size_t)col;
}

// ---------------------------------------------------------------------------
// safe_size_multiply
// Multiplies two size_t values with an overflow check.
//   - If a*b would exceed SIZE_MAX, returns false (and product is unchanged).
//   - Otherwise stores the product in *product and returns true.
// We use this to compute element counts safely before allocating memory.
// ---------------------------------------------------------------------------
static bool safe_size_multiply(size_t a, size_t b, size_t *product) {
    if (a != 0 && b > SIZE_MAX / a) return false; // would overflow
    *product = a * b;
    return true;
}

// ---------------------------------------------------------------------------
// fill_matrix_A_deterministic
// Fills A(rows×inner) with a simple, repeatable pattern of small values.
//   A[r,k] = ( (r + k) % 7 ) - 3  ∈ [-3..3]
// ---------------------------------------------------------------------------
static void fill_matrix_A_deterministic(float *A, int rows, int inner) {
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < inner; ++k)
            A[row_major_index(r, k, inner)] = (float)((r + k) % 7 - 3);
}

// ---------------------------------------------------------------------------
// fill_matrix_B_deterministic
// Fills B(inner×cols) with another simple, repeatable pattern.
//   B[k,c] = ((k - c) % 5) + 1
// ---------------------------------------------------------------------------
static void fill_matrix_B_deterministic(float *B, int inner, int cols) {
    for (int k = 0; k < inner; ++k)
        for (int c = 0; c < cols; ++c)
            B[row_major_index(k, c, cols)] = (float)(((k - c) % 5) + 1);
}

// ---------------------------------------------------------------------------
// gemm_ikj
// IKJ loop order (row-major):
//   for i over rows
//     for k over inner
//       C[i,*] += A[i,k] * B[k,*]
//
// Notes:
//   - Uses += accumulation, so **C must be zeroed** before calling.
//   - crow points to C's row i; brow points to B's row k.
// ---------------------------------------------------------------------------
static void gemm_ikj(int rows, int cols, int inner,
                     const float *A, const float *B, float *C) {
    for (int i = 0; i < rows; ++i) {                     // output row
        float *crow = &C[(size_t)i * (size_t)cols];      // C row i
        for (int k = 0; k < inner; ++k) {                // shared dim
            const float aik   = A[row_major_index(i, k, inner)];
            const float *brow = &B[(size_t)k * (size_t)cols]; // B row k
            for (int j = 0; j < cols; ++j) {             // output col
                crow[j] += aik * brow[j];                // accumulate C[i,j]
            }
        }
    }
}

// ---------------------------------------------------------------------------
// main
// Parses sizes, allocates A/B/C, initializes A/B, **zeroes C**, calls GEMM,
// prints a couple sample outputs, and frees memory.
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    int rows  = 2048;   // rows of A and C
    int cols  = 2048;   // cols of B and C
    int inner = 2048;   // cols of A == rows of B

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

    // Compute element counts safely.
    size_t elems_A, elems_B, elems_C;
    if (!safe_size_multiply((size_t)rows,  (size_t)inner, &elems_A) ||
        !safe_size_multiply((size_t)inner, (size_t)cols,  &elems_B) ||
        !safe_size_multiply((size_t)rows,  (size_t)cols,  &elems_C)) {
        fprintf(stderr, "Size overflow computing element counts.\n");
        return 1;
    }

    // Allocate row-major buffers.
    float *A = (float*)malloc(elems_A * sizeof(float));
    float *B = (float*)malloc(elems_B * sizeof(float));
    float *C = (float*)malloc(elems_C * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failed (try smaller sizes).\n");
        free(A); free(B); free(C);
        return 1;
    }

    // Initialize inputs; zero C (required for IKJ += form).
    fill_matrix_A_deterministic(A, rows, inner);
    fill_matrix_B_deterministic(B, inner, cols);
    memset(C, 0, elems_C * sizeof(float));

    // Multiply (IKJ).
    gemm_ikj(rows, cols, inner, A, B, C);

    // Sample outputs.
    printf("C is %dx%d. Samples: C[0,0]=%.3f  C[last,last]=%.3f\n",
           rows, cols,
           C[row_major_index(0, 0, cols)],
           C[row_major_index(rows - 1, cols - 1, cols)]);

    free(A); free(B); free(C);
    return 0;
}

