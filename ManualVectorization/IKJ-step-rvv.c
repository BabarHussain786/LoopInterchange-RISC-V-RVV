// IKJ-step-rvv.c
// ---------------------------------------------------------------------------
// Manual RVV version of IKJ GEMM (row-major).
// - Keeps original scalar gemm_ikj()
// - Adds gemm_ikj_rvv() which uses RISC-V Vector intrinsics (float32)
// ---------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>

// ---------------------------------------------------------------------------
// row_major_index - same as original
static inline size_t row_major_index(int row, int col, int num_cols) {
    return (size_t)row * (size_t)num_cols + (size_t)col;
}

// ---------------------------------------------------------------------------
// safe_size_multiply - same as original
static bool safe_size_multiply(size_t a, size_t b, size_t *product) {
    if (a != 0 && b > SIZE_MAX / a) return false; // would overflow
    *product = a * b;
    return true;
}

// ---------------------------------------------------------------------------
// deterministic fillers - same as original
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
// Scalar IKJ (unchanged) - baseline
static void gemm_ikj(int rows, int cols, int inner,
                     const float *A, const float *B, float *C) {
    for (int i = 0; i < rows; ++i) {
        float *crow = &C[(size_t)i * (size_t)cols];
        for (int k = 0; k < inner; ++k) {
            const float aik   = A[row_major_index(i, k, inner)];
            const float *brow = &B[(size_t)k * (size_t)cols];
            for (int j = 0; j < cols; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RVV IKJ: vectorized inner loop over 'j' using RVV intrinsics (float32)
// Notes:
//  - Uses vsetvl_e32m2 (m2) vector length choice; this is portable and dynamic.
//  - Works with remainder automatically because vsetvl returns <= remaining elements.
//  - Requires compilation with -march=rv64gcv (or similar RVV enabled march).
// ---------------------------------------------------------------------------
static void gemm_ikj_rvv(int rows, int cols, int inner,
                         const float *A, const float *B, float *C) {

    for (int i = 0; i < rows; ++i) {
        float *crow = &C[(size_t)i * (size_t)cols];
        for (int k = 0; k < inner; ++k) {
            const float aik = A[row_major_index(i, k, inner)];
            const float *brow = &B[(size_t)k * (size_t)cols];

            int j = 0;
            while (j < cols) {
                // set vector length for 32-bit floats with group multiplier m2
                size_t vl = __riscv_vsetvl_e32m2((size_t)cols - (size_t)j);

                // load B row chunk (B[k][j .. j+vl-1])
                vfloat32m2_t b_vec = __riscv_vle32_v_f32m2(&brow[j], vl);

                // broadcast scalar aik into a vector
                vfloat32m2_t a_vec = __riscv_vfmv_v_f_f32m2(aik, vl);

                // load current C row chunk
                vfloat32m2_t c_vec = __riscv_vle32_v_f32m2(&crow[j], vl);

                // c_vec += a_vec * b_vec
                vfloat32m2_t prod = __riscv_vfmul_vv_f32m2(a_vec, b_vec, vl);
                c_vec = __riscv_vfadd_vv_f32m2(c_vec, prod, vl);

                // store back to C
                __riscv_vse32_v_f32m2(&crow[j], c_vec, vl);

                j += vl;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// main: accept optional args and a mode flag
// Usage:
//   ./ikj                -> run scalar (default sizes 2048)
//   ./ikj r 1024 1024 1024 -> run RVV (r) with custom sizes
//   ./ikj s 512 512 512   -> run scalar (s) with custom sizes
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    int rows  = 2048;
    int cols  = 2048;
    int inner = 2048;
    bool use_rvv = false;

    // parse args:
    // possible forms:
    //   ./ikj                    (defaults)
    //   ./ikj r rows cols inner  (r = rvv)
    //   ./ikj s rows cols inner  (s = scalar)
    if (argc == 2) {
        if (argv[1][0] == 'r') use_rvv = true;
        else if (argv[1][0] == 's') use_rvv = false;
    } else if (argc == 4) {
        // no mode flag, assume scalar default with given sizes
        rows = atoi(argv[1]);
        cols = atoi(argv[2]);
        inner = atoi(argv[3]);
    } else if (argc == 5) {
        if (argv[1][0] == 'r') use_rvv = true;
        else use_rvv = false;
        rows  = atoi(argv[2]);
        cols  = atoi(argv[3]);
        inner = atoi(argv[4]);
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [mode r|s] [rows cols inner]\n", argv[0]);
        return 1;
    }

    if (rows <= 0 || cols <= 0 || inner <= 0) {
        fprintf(stderr, "All sizes must be positive. Example: %s r 128 256 64\n", argv[0]);
        return 1;
    }

    // compute element counts safely
    size_t elems_A, elems_B, elems_C;
    if (!safe_size_multiply((size_t)rows,  (size_t)inner, &elems_A) ||
        !safe_size_multiply((size_t)inner, (size_t)cols,  &elems_B) ||
        !safe_size_multiply((size_t)rows,  (size_t)cols,  &elems_C)) {
        fprintf(stderr, "Size overflow computing element counts.\n");
        return 1;
    }

    // allocate
    float *A = (float*)malloc(elems_A * sizeof(float));
    float *B = (float*)malloc(elems_B * sizeof(float));
    float *C = (float*)malloc(elems_C * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failed (try smaller sizes).\n");
        free(A); free(B); free(C);
        return 1;
    }

    // init
    fill_matrix_A_deterministic(A, rows, inner);
    fill_matrix_B_deterministic(B, inner, cols);
    memset(C, 0, elems_C * sizeof(float));

    // multiply and time
    double t0 = (double)clock() / CLOCKS_PER_SEC;
    if (use_rvv) {
        printf("Running RVV IKJ GEMM (%d x %d x %d)\n", rows, cols, inner);
        gemm_ikj_rvv(rows, cols, inner, A, B, C);
    } else {
        printf("Running scalar IKJ GEMM (%d x %d x %d)\n", rows, cols, inner);
        gemm_ikj(rows, cols, inner, A, B, C);
    }
    double t1 = (double)clock() / CLOCKS_PER_SEC;

    // print samples
    printf("C is %dx%d. Samples: C[0,0]=%.3f  C[last,last]=%.3f\n",
           rows, cols,
           C[row_major_index(0, 0, cols)],
           C[row_major_index(rows - 1, cols - 1, cols)]);
    printf("Elapsed: %.6f sec\n", t1 - t0);

    free(A); free(B); free(C);
    return 0;
}
