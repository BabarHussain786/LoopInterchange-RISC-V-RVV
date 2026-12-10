/*
 * int8_time: timing of one INT8 GEMM back-end (the RQ2 RVV or IME kernel used
 * by Scheme II, through the unmodified S6 adapters), C (m x n) += A (m x k) B (k x n),
 * INT8 inputs, INT32 result, one core. For exp01 (engine speed).
 *
 * Every timed run computes the full product from a zeroed C; 64 entries,
 * chosen with a fixed seed, are checked against an exact INT64 dot product.
 * One CSV row per timed run, written immediately; warm-up runs are not written.
 *
 * Usage: int8_time --backend rvv|ime --sizes 256,512 [--cpu C] [--warmup 3]
 *                  [--reps 10] --out file.csv [--meta env.jsonl] [--tag text]
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "harness.h"
#include "s6_backends.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const COLS[] = {"backend", "kernel", "tag", "cpu", "m", "n", "k", "run", "t_total_s",
                                   "t_layout_s", "t_pack_s", "t_kernel_s", "t_execute_s", "gops",
                                   "checked", "status"};
enum { NCOLS = (int)(sizeof COLS / sizeof COLS[0]) };

static uint64_t rng = 88172645463325252ull;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

int main(int argc, char **argv)
{
    const char *backend = "rvv", *out = NULL, *meta = NULL, *tag = "";
    char sizes_s[256] = "256";
    int cpu = -1, warm = 3, reps = 10;
    for (int a = 1; a < argc; a++) {
        const char *o = argv[a], *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (x && !strcmp(o, "--backend")) { backend = x; a++; }
        else if (x && !strcmp(o, "--sizes")) { snprintf(sizes_s, sizeof sizes_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--cpu")) { cpu = atoi(x); a++; }
        else if (x && !strcmp(o, "--warmup")) { warm = atoi(x); a++; }
        else if (x && !strcmp(o, "--reps")) { reps = atoi(x); a++; }
        else if (x && !strcmp(o, "--out")) { out = x; a++; }
        else if (x && !strcmp(o, "--meta")) { meta = x; a++; }
        else if (x && !strcmp(o, "--tag")) { tag = x; a++; }
        else { fprintf(stderr, "unknown option %s\n", o); return 2; }
    }
    const int ime = !strcmp(backend, "ime");
    if (!ime && strcmp(backend, "rvv")) { fprintf(stderr, "--backend rvv|ime\n"); return 2; }
    if (cpu >= 0 && oz_pin_to_cpu(cpu) != 0) { fprintf(stderr, "cannot pin to cpu %d\n", cpu); return 3; }
    if (ime ? !s6_ime_supported() : !s6_rvv_supported()) {
        fprintf(stderr, "backend %s not available on this cpu (IME: IME core; RVV: VLEN 256)\n", backend);
        return 3;
    }
    FILE *f = out ? fopen(out, "w") : stdout;
    if (!f) { perror(out); return 2; }
    if (meta) {
        FILE *mf = fopen(meta, "w");
        if (mf) { oz_write_environment(mf, "int8_time", ime ? s6_ime_kernel_name() : s6_rvv_kernel_name()); fclose(mf); }
    }
    oz_csv c;
    oz_csv_begin(&c, f, COLS, NCOLS);
    int failures = 0;
    char *d = strdup(sizes_s);
    for (char *t = strtok(d, ","); t; t = strtok(NULL, ",")) {
        const long n = atol(t), m = n, k = n;
        int8_t *A = oz_alloc((size_t)(m * k), 1), *B = oz_alloc((size_t)(k * n), 1);
        int32_t *C = oz_alloc((size_t)(m * n), sizeof(int32_t));
        if (!A || !B || !C) { fprintf(stderr, "out of memory at n = %ld\n", n); return 4; }
        for (long i = 0; i < m * k; i++) A[i] = (int8_t)(next() % 256 - 128);
        for (long i = 0; i < k * n; i++) B[i] = (int8_t)(next() % 256 - 128);
        s6_ctx ctx;
        memset(&ctx, 0, sizeof ctx);
        ctx.kind = ime;
        for (int r = -warm; r < reps; r++) {
            memset(C, 0, (size_t)(m * n) * sizeof(int32_t));
            memset(&ctx.times, 0, sizeof ctx.times);
            const double t0 = oz_now();
            const int rc = ime ? s6_igemm_ime(m, n, k, 1, A, B, C, n, &ctx)
                               : s6_igemm_rvv(m, n, k, 1, A, B, C, n, &ctx);
            const double dt = oz_now() - t0;
            int bad = rc != 0;
            uint64_t s = 1234567ull + (uint64_t)n;
            for (int q = 0; q < 64 && !bad; q++) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                const long i = (long)(s % (uint64_t)m), j = (long)((s >> 20) % (uint64_t)n);
                int64_t ref = 0;
                for (long p = 0; p < k; p++) ref += (int64_t)A[i * k + p] * B[p * n + j];
                bad = ref != C[i * n + j];
            }
            if (r < 0) continue;
            failures += bad;
            oz_csv_str(&c, backend);
            oz_csv_str(&c, ime ? s6_ime_kernel_name() : s6_rvv_kernel_name());
            oz_csv_str(&c, tag);
            oz_csv_int(&c, oz_current_cpu());
            oz_csv_int(&c, m); oz_csv_int(&c, n); oz_csv_int(&c, k);
            oz_csv_int(&c, r);
            oz_csv_double(&c, dt);
            oz_csv_double(&c, ctx.times.t_layout);
            oz_csv_double(&c, ctx.times.t_pack);
            oz_csv_double(&c, ctx.times.t_kernel);
            oz_csv_double(&c, ctx.times.t_execute);
            oz_csv_double(&c, 2.0 * (double)m * (double)n * (double)k / dt / 1e9);
            oz_csv_int(&c, 64);
            oz_csv_str(&c, rc ? "backend_error" : (bad ? "mismatch" : "ok"));
            oz_csv_end_row(&c);
            fflush(f);
        }
        s6_ctx_free(&ctx);
        oz_free(A); oz_free(B); oz_free(C);
    }
    free(d);
    if (out) fclose(f);
    return failures ? 1 : 0;
}
