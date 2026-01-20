// Manual_JKI_rvv.c
// ---------------------------------------------------------------------------
// Manual RVV version of JKI GEMM (row-major).
// Loop order: J -> K -> I
// We vectorize the inner updates across columns (j) using RVV intrinsics.
// C[i,j] += A[i,k] * B[k,j]  (for each j-vectorized chunk)
// ---------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <riscv_vector.h>
#include <time.h>

static inline size_t row_major_index(int row, int col, int num_cols) {
    return (size_t)row * (size_t)num_cols + (size_t)col;
}

static bool safe_size_multiply(size_t a, size_t b, size_t *product) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *product = a * b;
    return true;
}

static void fill_matrix_A(float *A, int rows, int inner) {
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < inner; ++k)
            A[row_major_index(r, k, inner)] = (float)((r + k) % 7 - 3);
}
static void fill_matrix_B(float *B, int inner, int cols) {
    for (int k = 0; k < inner; ++k)
        for (int c = 0; c < cols; ++c)
            B[row_major_index(k, c, cols)] = (float)(((k - c) % 5) + 1);
}

// ---------------------------------------------------------------------------
// gemm_jki_rvv
// JKI order but vectorized on the inner j-range. For each (j-block,k,i):
//   b_row = &B[k*cols + j_start]   (contiguous across j)
//   crow  = &C[i*cols + j_start]   (contiguous across j)
//   load b_vec, load c_vec, broadcast a_val, c_vec += a_val * b_vec
// ---------------------------------------------------------------------------
static void gemm_jki_rvv(int rows, int cols, int inner,
                         const float *A, const float *B, float *C) {

    // iterate over columns j in blocks that match the hardware vector length
    for (int j0 = 0; j0 < cols; ) {
        // pick VL for this j0 (dynamic VLEN through vsetvl)
        size_t max_rem = (size_t)(cols - j0);
        size_t vl = __riscv_vsetvl_e32m2(max_rem); // choose m2 as a reasonable default
        int j_block = (int)vl;

        // Now process the JKI loops, but step j inside micro-loop by 'vl'
        for (int k = 0; k < inner; ++k) {
            const float *brow = &B[(size_t)k * (size_t)cols + j0]; // B row k at column j0
            for (int i = 0; i < rows; ++i) {
                float a_ik = A[(size_t)i * (size_t)inner + k];

                // process the j-block in vector-sized chunks (this chunk has size 'vl')
                size_t j = 0;
                while (j < (size_t)j_block) {
                    size_t cur_rem = (size_t)j_block - j;
                    size_t cur_vl = __riscv_vsetvl_e32m2(cur_rem);

                    // load B[k, j0 + j : j0 + j + cur_vl)
                    vfloat32m2_t vB = __riscv_vle32_v_f32m2(&brow[j], cur_vl);

                    // broadcast scalar a_ik into a vector
                    vfloat32m2_t vA = __riscv_vfmv_v_f_f32m2(a_ik, cur_vl);

                    // load C[i, j0 + j : ... ) for row i
                    float *crow = &C[(size_t)i * (size_t)cols + j0];
                    vfloat32m2_t vC = __riscv_vle32_v_f32m2(&crow[j], cur_vl);

                    // fused multiply-accumulate: vC += vA * vB
                    vC = __riscv_vfmacc_vv_f32m2(vC, vA, vB, cur_vl);

                    // store back to C
                    __riscv_vse32_v_f32m2(&crow[j], vC, cur_vl);

                    j += cur_vl;
                }
            }
        }

        // advance outer j0 by block length we used
        j0 += j_block;
    }
}

// ---------------------------------------------------------------------------
// main: parse args, allocate, initialize, run and sample output
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    int rows = 2048, cols = 2048, inner = 2048;
    if (argc == 4) {
        rows  = atoi(argv[1]);
        cols  = atoi(argv[2]);
        inner = atoi(argv[3]);
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [rows cols inner]\n", argv[0]);
        return 1;
    }

    if (rows <= 0 || cols <= 0 || inner <= 0) {
        fprintf(stderr, "Sizes must be positive.\n");
        return 1;
    }

    size_t elems_A, elems_B, elems_C;
    if (!safe_size_multiply((size_t)rows, (size_t)inner, &elems_A) ||
        !safe_size_multiply((size_t)inner, (size_t)cols, &elems_B) ||
        !safe_size_multiply((size_t)rows, (size_t)cols, &elems_C)) {
        fprintf(stderr, "Size overflow.\n");
        return 1;
    }

    float *A = (float*)malloc(elems_A * sizeof(float));
    float *B = (float*)malloc(elems_B * sizeof(float));
    float *C = (float*)malloc(elems_C * sizeof(float));
    if (!A || !B || !C) { fprintf(stderr, "Allocation failed\n"); return 1; }

    fill_matrix_A(A, rows, inner);
    fill_matrix_B(B, inner, cols);
    memset(C, 0, elems_C * sizeof(float)); // JKI uses += so we must zero C

    // time measurement
    double start = (double)clock() / CLOCKS_PER_SEC;
    gemm_jki_rvv(rows, cols, inner, A, B, C);
    double end = (double)clock() / CLOCKS_PER_SEC;

    printf("RVV JKI GEMM: C[%d x %d], C[0,0]=%.3f, C[last,last]=%.3f\n",
           rows, cols, C[row_major_index(0,0,cols)], C[row_major_index(rows-1, cols-1, cols)]);
    printf("Time: %.6f sec\n", end - start);

    free(A); free(B); free(C);
    return 0;
}
