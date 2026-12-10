/*
 * Back-end and stage selection for the S9 programs.
 *   backend: ref (plain C INT8 GEMM), rvv, ime (S6: RQ2 kernels; RISC-V build only),
 *            hetero (S8: products shared between IME and RVV workers; with -DS9_WITH_S8)
 *   stages:  scalar (S4), rvv (S7; RISC-V build only), rvv_v1 (the S7 stages before the
 *            2026-12 revision, for before/after timing; same bits)
 * Built with -DS9_WITH_S6 and -DS9_WITH_S7 on RISC-V.
 */
#ifndef S9_SELECT_H
#define S9_SELECT_H

#include "oz2.h"
#include "harness.h"

#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef S9_WITH_S6
#include "s6_backends.h"
#endif
#ifdef S9_WITH_S7
extern const oz2_stages oz2_stages_rvv;
extern const oz2_stages oz2_stages_rvv_v1;   /* the RVV stages before the 2026-12 revision */
#endif
#ifdef S9_WITH_S8
#include "s8_hetero.h"
#endif

/* options of the heterogeneous back-end, and of the driver (2026-12 revision) */
typedef struct {
    int n_ime, n_rvv;      /* workers (K1: 4 + 4) */
    double ime_share;      /* static split: share of the products for IME */
    int dynamic;           /* 1: dynamic schedule */
    int ime_as_rvv;        /* testing without IME only */
    int stage_threads;     /* threads of the O(n^2) stages; -1: auto (hetero: all workers, else 1) */
    int a_transposed;      /* 1 (default): residues of A written as A^T for the RQ2 back-ends,
                              0: one transpose copy per product (the layout before the revision) */
} s9_hopt;
#define S9_HOPT_DEFAULT {4, 4, 0.5, 0, 0, -1, 1}

/* parses one heterogeneous option at argv[*a]; returns 1 if it was one */
static inline int s9_parse_hopt(s9_hopt *h, int argc, char **argv, int *a)
{
    const char *o = argv[*a], *x = *a + 1 < argc ? argv[*a + 1] : NULL;
    if (!strcmp(o, "--dynamic")) { h->dynamic = 1; return 1; }
    if (!strcmp(o, "--ime-as-rvv")) { h->ime_as_rvv = 1; return 1; }
    if (!x) return 0;
    if (!strcmp(o, "--ime-workers")) { h->n_ime = atoi(x); (*a)++; return 1; }
    if (!strcmp(o, "--rvv-workers")) { h->n_rvv = atoi(x); (*a)++; return 1; }
    if (!strcmp(o, "--ime-share")) { h->ime_share = atof(x); (*a)++; return 1; }
    if (!strcmp(o, "--stage-threads")) { h->stage_threads = atoi(x); (*a)++; return 1; }
    if (!strcmp(o, "--a-layout")) {
        if (!strcmp(x, "transposed")) h->a_transposed = 1;
        else if (!strcmp(x, "row")) h->a_transposed = 0;
        else return 0;
        (*a)++;
        return 1;
    }
    return 0;
}

typedef struct {
    oz2_backend be;
    const oz2_stages *stages;
    int kind;          /* -1 ref, 0 rvv, 1 ime, 2 hetero */
    int cpu;           /* pinned CPU or -1 */
#ifdef S9_WITH_S6
    s6_ctx ctx;
#endif
#ifdef S9_WITH_S8
    s8_ctx hctx;
#endif
} s9_sel;

/* Returns 0, or prints why the selection is impossible here and returns -1.
 * For ime, pins the thread to the first CPU with IME (or to want_cpu). */
static inline int s9_select(s9_sel *s, const char *backend, const char *stages, int want_cpu,
                            const s9_hopt *h)
{
    memset(s, 0, sizeof *s);
    (void)h;
    s->cpu = -1;
    if (want_cpu >= 0) {
        if (oz_pin_to_cpu(want_cpu) != 0) {
            fprintf(stderr, "cannot pin to CPU %d\n", want_cpu);
            return -1;
        }
        s->cpu = want_cpu;
    }
    if (!strcmp(stages, "scalar")) {
        s->stages = &oz2_stages_scalar;
    } else if (!strcmp(stages, "rvv") || !strcmp(stages, "rvv_v1")) {
#ifdef S9_WITH_S7
        s->stages = !strcmp(stages, "rvv") ? &oz2_stages_rvv : &oz2_stages_rvv_v1;
#else
        fprintf(stderr, "stages rvv: not in this build (RISC-V only)\n");
        return -1;
#endif
    } else {
        fprintf(stderr, "unknown stages %s\n", stages);
        return -1;
    }
    if (!strcmp(backend, "ref")) {
        s->be = oz2_backend_ref;
        s->kind = -1;
        return 0;
    }
#ifdef S9_WITH_S8
    if (!strcmp(backend, "hetero")) {
        if (!h || h->n_ime < 0 || h->n_rvv < 0 || h->n_ime + h->n_rvv < 1 ||
            h->n_ime + h->n_rvv > S8_MAX_WORKERS || h->ime_share < 0 || h->ime_share > 1) {
            fprintf(stderr, "hetero: bad worker options\n");
            return -1;
        }
        s->kind = 2;
        s8_init(&s->hctx, h->n_ime, h->n_rvv, h->ime_share, h->dynamic);
        s->hctx.ime_as_rvv = h->ime_as_rvv;
        if (h->ime_as_rvv) {   /* testing: no pinning (the host may have fewer CPUs) */
            for (int w = 0; w < S8_MAX_WORKERS; w++) s->hctx.ime_cpus[w] = s->hctx.rvv_cpus[w] = -1;
        } else {
            /* every IME worker's CPU must have IME, every RVV worker's CPU VLEN 256 */
            cpu_set_t saved;
            const int have = sched_getaffinity(0, sizeof saved, &saved) == 0;
            int ok = 1;
            for (int w = 0; w < h->n_ime + h->n_rvv && ok; w++) {
                const int cpu = w < h->n_ime ? s->hctx.ime_cpus[w] : s->hctx.rvv_cpus[w - h->n_ime];
                ok = oz_pin_to_cpu(cpu) == 0 && (w < h->n_ime ? s6_ime_supported() : s6_rvv_supported());
            }
            if (have)
                sched_setaffinity(0, sizeof saved, &saved);
            if (!ok) {
                fprintf(stderr, "hetero: the worker CPUs are not available (K1: IME on 0-3, RVV on 4-7)\n");
                return -1;
            }
        }
        s->hctx.a_transposed = h->a_transposed;
        s->be = s8_backend(&s->hctx);
        return 0;
    }
#endif
#ifdef S9_WITH_S6
    if (!strcmp(backend, "rvv") || !strcmp(backend, "ime")) {
        s->kind = !strcmp(backend, "ime");
        if (s->kind == 1 && want_cpu < 0) {
            for (int cpu = 0; cpu < 64 && s->cpu < 0; cpu++)
                if (oz_pin_to_cpu(cpu) == 0 && s6_ime_supported())
                    s->cpu = cpu;
        }
        if (s->kind == 1 ? !s6_ime_supported() : !s6_rvv_supported()) {
            fprintf(stderr, "backend %s: not available on this CPU (IME: K1 IME core; RVV: VLEN 256)\n", backend);
            return -1;
        }
        s->be = s6_backend_layout(&s->ctx, s->kind, h ? h->a_transposed : 0);
        return 0;
    }
#endif
    fprintf(stderr, "backend %s: not in this build\n", backend);
    return -1;
}

/* number of stage threads for the selection (resolves -1 = auto) */
static inline int s9_stage_threads(const s9_sel *s, const s9_hopt *h)
{
    if (h && h->stage_threads >= 1)
        return h->stage_threads;
    return s->kind == 2 && h ? h->n_ime + h->n_rvv : 1;
}

/* thread_init hook of the driver: stage thread tid runs on the core of
 * hetero worker tid (IME cores first, then RVV), as the products do */
static inline void s9_pin_stage_thread(int tid, void *arg)
{
#ifdef S9_WITH_S8
    const s9_sel *s = arg;
    if (s->kind != 2)
        return;
    const s8_ctx *x = &s->hctx;
    const int nw = x->n_ime + x->n_rvv;
    if (tid < 0 || nw < 1)
        return;
    const int w = tid % nw;
    const int cpu = w < x->n_ime ? x->ime_cpus[w] : x->rvv_cpus[w - x->n_ime];
    if (cpu >= 0)
        (void)oz_pin_to_cpu(cpu);
#else
    (void)tid; (void)arg;
#endif
}

static inline void s9_release(s9_sel *s)
{
#ifdef S9_WITH_S8
    if (s->kind == 2) {
        s8_free(&s->hctx);
        return;
    }
#endif
#ifdef S9_WITH_S6
    if (s->kind >= 0)
        s6_ctx_free(&s->ctx);
#else
    (void)s;
#endif
}

static inline const char *s9_rvv_kernel(void)
{
#ifdef S9_WITH_S6
    return s6_rvv_kernel_name();
#else
    return "";
#endif
}
static inline const char *s9_ime_kernel(void)
{
#ifdef S9_WITH_S6
    return s6_ime_kernel_name();
#else
    return "";
#endif
}

static inline uint64_t s9_fnv(const void *p, size_t bytes, uint64_t h)
{
    const unsigned char *c = p;
    for (size_t i = 0; i < bytes; i++) {
        h ^= c[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

#endif
