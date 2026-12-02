#include "detector.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
int rvv_compiled(void) { return 1; }

void matmul_rvv(const int8_t *a, const int8_t *b, int32_t *c,
                size_t m, size_t n, size_t k)
{
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n;) {
            const size_t vl = __riscv_vsetvl_e16m1(n - col);
            vint32m2_t acc = __riscv_vmv_v_x_i32m2(0, vl);
            for (size_t p = 0; p < k; ++p) {
                vint8mf2_t w8 = __riscv_vle8_v_i8mf2(b + p * n + col, vl);
                vint16m1_t w16 = __riscv_vsext_vf2_i16m1(w8, vl);
                acc = __riscv_vwmacc_vx_i32m2(acc, (int16_t)a[row * k + p], w16, vl);
            }
            __riscv_vse32_v_i32m2(c + row * n + col, acc, vl);
            col += vl;
        }
    }
}
#else
#include <stdlib.h>
int rvv_compiled(void) { return 0; }
void matmul_rvv(const int8_t *a, const int8_t *b, int32_t *c,
                size_t m, size_t n, size_t k)
{
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
    abort();
}
#endif
