#include "detector.h"
#include <stdlib.h>

int8_t *ime_pack_weights(const int8_t *weights, size_t n, size_t k)
{
    const size_t columns = (n + 3) / 4, depth = (k + 7) / 8;
    int8_t *packed = malloc(columns * depth * 32);
    if (!packed) return NULL;
    for (size_t col = 0; col < columns; ++col)
        for (size_t p = 0; p < depth; ++p)
            for (size_t i = 0; i < 4; ++i)
                for (size_t j = 0; j < 8; ++j) {
                    size_t x = p * 8 + j, y = col * 4 + i;
                    packed[(col * depth + p) * 32 + i * 8 + j] =
                        x < k && y < n ? weights[x * n + y] : 0;
                }
    return packed;
}

#if defined(ENABLE_IME1) && defined(__riscv_vector)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

/* SpacemiT IME1 at VLEN=256. Each packed block has four contiguous
   depth-eight rows or columns. Accumulate a whole tile in v8/v9. */
static void tile_compute(const int8_t *left, const int8_t *right, size_t depth, int32_t *tile)
{
    __asm__ volatile(
        "vsetivli zero,16,e32,m2,ta,ma\n\t"
        "vmv.v.i v8,0\n\t"
        "li t0,32\n\t"
        "vsetvli zero,t0,e8,m1,ta,ma\n\t"
        "1:\n\t"
        "vle8.v v16,(%[left])\n\t"
        "vle8.v v20,(%[right])\n\t"
        ".word 0xE348342B\n\t"
        "addi %[left],%[left],32\n\t"
        "addi %[right],%[right],32\n\t"
        "addi %[depth],%[depth],-1\n\t"
        "bnez %[depth],1b\n\t"
        "vsetivli zero,16,e32,m2,ta,ma\n\t"
        "vse32.v v8,(%[out])\n\t"
        : [left] "+&r"(left), [right] "+&r"(right), [depth] "+&r"(depth)
        : [out] "r"(tile)
        : "t0", "v8", "v9", "v16", "v20", "memory");
}

void matmul_ime(const int8_t *a, const int8_t *b, int32_t *c,
                size_t m, size_t n, size_t k, uint64_t *packing)
{
    uint64_t start = now_ns();
    size_t rows = (m + 3) / 4, columns = (n + 3) / 4, depth = (k + 7) / 8;
    size_t stride = depth * 32;
    int8_t left[rows * stride];
    for (size_t row = 0; row < rows; ++row)
        for (size_t p = 0; p < depth; ++p)
            for (size_t i = 0; i < 4; ++i)
                for (size_t j = 0; j < 8; ++j) {
                    size_t x = row * 4 + i, y = p * 8 + j;
                    left[row * stride + p * 32 + i * 8 + j] = x < m && y < k ? a[x*k+y] : 0;
                }
    *packing += now_ns() - start;

    for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < columns; ++col) {
            int32_t tile[16];
            tile_compute(left + row * stride, b + col * stride, depth, tile);
            for (size_t i = 0; i < 4 && row * 4 + i < m; ++i)
                for (size_t j = 0; j < 4 && col * 4 + j < n; ++j)
                    c[(row * 4 + i) * n + col * 4 + j] = tile[i * 4 + j];
        }
}

int ime_probe(void)
{
    /* A child isolates illegal instructions on a non-IME core. Test
       nonuniform operands and edge tiles to check the native layout. */
    pid_t pid = fork();
    if (pid == 0) {
        struct rlimit disabled = {0, 0};
        (void)setrlimit(RLIMIT_CORE, &disabled);
        size_t vlenb;
        __asm__ volatile("csrr %0,vlenb" : "=r"(vlenb));
        if (vlenb != 32) _exit(1);
        int8_t a[65], b[91];
        int32_t expected[35], actual[35];
        uint64_t packing = 0;
        for (int i = 0; i < 65; ++i) a[i] = (int8_t)(i % 13 - 6);
        for (int i = 0; i < 91; ++i) b[i] = (int8_t)(i % 11 - 5);
        matmul_scalar(a, b, expected, 5, 7, 13);
        int8_t *packed = ime_pack_weights(b, 7, 13);
        if (!packed) _exit(1);
        matmul_ime(a, packed, actual, 5, 7, 13, &packing);
        free(packed);
        for (int i = 0; i < 35; ++i)
            if (actual[i] != expected[i]) _exit(1);
        _exit(0);
    }
    int status;
    return pid > 0 && waitpid(pid, &status, 0) == pid
           && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
#else
int ime_probe(void) { return 0; }
void matmul_ime(const int8_t *a, const int8_t *b, int32_t *c,
                size_t m, size_t n, size_t k, uint64_t *packing)
{
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k; (void)packing;
    abort();
}
#endif
