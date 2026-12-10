/* S8 heterogeneous back-end: see s8_hetero.h. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "s8_hetero.h"

#include "harness.h"

#include <math.h>
#include <omp.h>
#include <sched.h>
#include <string.h>

void s8_init(s8_ctx *x, int n_ime, int n_rvv, double ime_share, int dynamic)
{
    memset(x, 0, sizeof *x);
    x->n_ime = n_ime;
    x->n_rvv = n_rvv;
    for (int w = 0; w < S8_MAX_WORKERS; w++) {
        x->ime_cpus[w] = w;          /* K1: cores 0-3 have IME */
        x->rvv_cpus[w] = 4 + w;      /* K1: cores 4-7 */
    }
    x->ime_share = ime_share;
    x->dynamic = dynamic;
}

void s8_reset_stats(s8_ctx *x)
{
    for (int w = 0; w < S8_MAX_WORKERS; w++) {
        memset(&x->ctx[w].times, 0, sizeof x->ctx[w].times);
        x->busy[w] = 0;
        x->products[w] = 0;
    }
    x->task_len = 0;
    x->task_dropped = 0;
}

void s8_free(s8_ctx *x)
{
    for (int w = 0; w < S8_MAX_WORKERS; w++)
        s6_ctx_free(&x->ctx[w]);
}

/* worker w computes product t */
static int one(s8_ctx *x, int w, int t, long M, long N, long K, const int8_t *const *A,
               const int8_t *const *B, int32_t *const *C)
{
    const int ime = w < x->n_ime && !x->ime_as_rvv;
    memset(C[t], 0, sizeof(int32_t) * (size_t)M * (size_t)N);
    const double s = oz2_now();
    const int rc = ime ? s6_igemm_ime(M, N, K, 1, A[t], B[t], C[t], N, &x->ctx[w])
                       : s6_igemm_rvv(M, N, K, 1, A[t], B[t], C[t], N, &x->ctx[w]);
    const double e = oz2_now();
    x->busy[w] += e - s;
    x->products[w]++;
    if (x->tasks) {
        int slot;
#pragma omp atomic capture
        slot = x->task_len++;
        if (slot < x->task_cap) {
            s8_task *k = &x->tasks[slot];
            k->product = t;
            k->worker = w;
            k->cpu = sched_getcpu();
            k->ime = ime;
            k->t0 = s;
            k->t1 = e;
        } else {
#pragma omp atomic
            x->task_dropped++;
        }
    }
    return rc;
}

static int batch(int nmod, long M, long N, long K, const int8_t *const *A, const int8_t *const *B,
                 int32_t *const *C, void *ctx)
{
    s8_ctx *x = ctx;
    const int nw = x->n_ime + x->n_rvv;
    if (nw < 1 || nw > S8_MAX_WORKERS || x->n_ime < 0 || x->n_rvv < 0 || x->ime_share < 0 ||
        x->ime_share > 1)
        return x->last_error = -1;
    /* static split: products [0, q) to IME, [q, nmod) to RVV */
    int q = (int)lround(x->ime_share * nmod);
    if (x->n_ime == 0) q = 0;
    if (x->n_rvv == 0) q = nmod;
    int next = 0, err = 0;
    for (int w = 0; w < nw; w++)
        x->ctx[w].a_transposed = x->a_transposed;
    /* the calling thread becomes worker 0 and is pinned: restore its affinity after */
    cpu_set_t saved;
    const int have_saved = sched_getaffinity(0, sizeof saved, &saved) == 0;
#pragma omp parallel num_threads(nw) reduction(|:err)
    {
        const int w = omp_get_thread_num();
        const int cpu = w < x->n_ime ? x->ime_cpus[w] : x->rvv_cpus[w - x->n_ime];
        if (cpu >= 0 && oz_pin_to_cpu(cpu) != 0)
            err |= 1;
        if (!err) {
            if (x->dynamic) {
                for (;;) {
                    int t;
#pragma omp atomic capture
                    t = next++;
                    if (t >= nmod) break;
                    err |= one(x, w, t, M, N, K, A, B, C) != 0;
                }
            } else if (w < x->n_ime) {
                for (int t = w; t < q; t += x->n_ime)
                    err |= one(x, w, t, M, N, K, A, B, C) != 0;
            } else {
                const int r = w - x->n_ime;
                for (int t = q + r; t < nmod; t += x->n_rvv)
                    err |= one(x, w, t, M, N, K, A, B, C) != 0;
            }
        }
    }
    if (have_saved)
        sched_setaffinity(0, sizeof saved, &saved);
    return x->last_error = err ? -2 : 0;
}

static int single(long M, long N, long K, int32_t alpha, const int8_t *A, const int8_t *B, int32_t *C,
                  long ldc, void *ctx)
{
    (void)M; (void)N; (void)K; (void)alpha; (void)A; (void)B; (void)C; (void)ldc; (void)ctx;
    return -1;   /* the driver always uses batch for this back-end */
}

oz2_backend s8_backend(s8_ctx *x)
{
    oz2_backend b = {"heterogeneous", single, x, batch, x->a_transposed};
    return b;
}
