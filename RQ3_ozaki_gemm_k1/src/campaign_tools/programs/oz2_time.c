/*
 * Scheme II timing with stage breakdown (roadmap R7, stages P3 and P5).
 *
 * For every configuration (class x size x number of moduli) it runs
 * --warmup untimed and --reps timed products and writes one CSV row per
 * timed run, immediately (fflush), so a campaign can resume with --resume.
 * Each configuration runs in its own child process: a crash is recorded as
 * a row with status "crashed" and the sweep goes on.
 *
 * Stages (seconds, one run): shift, convert (residues of A and B), products
 * (back-end calls; for the RQ2 back-ends split further into layout, pack and
 * execute; kernel = the kernel part of execute, which for IME excludes the
 * output scatter and the scalar edges), reduce (mod m), reconstruct (CRT + scaling), check (INT64, only
 * with --check-int64), total. "digest" is the FNV-1a hash of C: equal digests
 * of two runs mean bit-identical results.
 *
 * Memory: --mem-mb limits the work memory; the driver then computes C in row
 * panels (bit-identical results; the B planes are packed once per panel).
 *
 * Heterogeneous back-end (S8): --backend hetero [--ime-workers 4] [--rvv-workers 4]
 * [--ime-share 0.5 | --dynamic]; the CSV then also has the busy time and the
 * number of products per worker group. --ime-as-rvv is a scheduling test without
 * IME (the rows are marked; they are not heterogeneous results).
 *
 * Revision 2026-12 (results are the same bits for every setting):
 *   --stage-threads N   threads of shift, convert, reduce and reconstruct
 *                       (default: hetero = all workers, pinned to the worker
 *                       cores; other back-ends = 1, as before)
 *   --a-layout transposed|row   A residues written as A^T once per GEMM
 *                       (default) or transposed per product (layout before)
 *   --timeline FILE     exp05: one CSV row per stage call and per INT8 product
 *                       of every timed run (start and end on one clock)
 *
 * Usage: oz2_time [--backend ref|rvv|ime|hetero] [--stages scalar|rvv] [--classes all|uniform,...]
 *        [--sizes 256,512] [--moduli 8,14,16] [--seed 1] [--warmup 2] [--reps 7]
 *        [--kblock K] [--panel N | --mem-mb MB] [--check-int64] [--cpu C]
 *        [--out file.csv] [--resume] [--meta env.jsonl] [--dd]
 *        --dd: double-double output (C_hi, C_lo) with oz2_gemm_dd; the digest covers both parts
 */
#include "inputs.h"
#include "s9_select.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *const COLS[] = {
    "backend", "stages", "rvv_kernel", "ime_kernel", "cpu", "class", "param", "seed", "m", "n", "k",
    "moduli", "kblock", "panel", "panels", "run", "t_total_s", "t_shift_s", "t_convert_s", "t_products_s",
    "t_layout_s", "t_pack_s", "t_kernel_s", "t_execute_s", "t_reduce_s", "t_reconstruct_s", "t_check_s",
    "int8_products", "int64_mismatches", "work_bytes", "ime_workers", "rvv_workers", "ime_share",
    "schedule", "ime_as_rvv", "busy_ime_s", "busy_rvv_s", "products_ime", "products_rvv", "digest", "status",
    "stage_threads", "a_layout", "output"};
enum { NCOLS = (int)(sizeof COLS / sizeof COLS[0]) };

static int parse_list(const char *s, long *out, int max)
{
    int n = 0;
    char *d = strdup(s);
    for (char *t = strtok(d, ","); t && n < max; t = strtok(NULL, ","))
        out[n++] = atol(t);
    free(d);
    return n;
}

/* rows of a panel so that the work memory stays below mb megabytes */
static long panel_for(long mb, long m, long n, long k, int nmod, int batched)
{
    if (mb <= 0)
        return 0;
    const double budget = (double)mb * 1048576.0;
    const double fixed = (double)nmod * (double)k * (double)n + 8.0 * (double)(m + n);
    const double per_row = (double)nmod * (double)k + 4.0 * (double)(nmod + 1) * (double)n + (double)k +
                           (batched ? 4.0 * nmod * (double)n + (double)nmod * (double)k : 0.0);
    if (fixed >= budget)
        return -1;
    long r = (long)((budget - fixed) / per_row);
    return r >= m ? 0 : (r < 1 ? -1 : r);
}

int main(int argc, char **argv)
{
    const char *backend = "ref", *stages = "scalar", *classes = "all", *out = NULL, *meta = NULL;
    const char *timeline = NULL;
    char sizes_s[256] = "256", moduli_s[256] = "8,14,16";
    long seed = 1, kblock = 0, panel = 0, mem_mb = 0;
    int warm = 2, reps = 7, check = 0, cpu = -1, resume = 0, dd = 0;
    s9_hopt ho = S9_HOPT_DEFAULT;
    for (int a = 1; a < argc; a++) {
        const char *o = argv[a], *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (s9_parse_hopt(&ho, argc, argv, &a)) continue;
        if (!strcmp(o, "--check-int64")) check = 1;
        else if (!strcmp(o, "--resume")) resume = 1;
        else if (x && !strcmp(o, "--backend")) { backend = x; a++; }
        else if (x && !strcmp(o, "--stages")) { stages = x; a++; }
        else if (!strcmp(o, "--dd")) dd = 1;   /* double-double output (oz2_gemm_dd), revision 2026-12 */
        else if (x && !strcmp(o, "--classes")) { classes = x; a++; }
        else if (x && !strcmp(o, "--sizes")) { snprintf(sizes_s, sizeof sizes_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--moduli")) { snprintf(moduli_s, sizeof moduli_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--seed")) { seed = atol(x); a++; }
        else if (x && !strcmp(o, "--warmup")) { warm = atoi(x); a++; }
        else if (x && !strcmp(o, "--reps")) { reps = atoi(x); a++; }
        else if (x && !strcmp(o, "--kblock")) { kblock = atol(x); a++; }
        else if (x && !strcmp(o, "--panel")) { panel = atol(x); a++; }
        else if (x && !strcmp(o, "--mem-mb")) { mem_mb = atol(x); a++; }
        else if (x && !strcmp(o, "--cpu")) { cpu = atoi(x); a++; }
        else if (x && !strcmp(o, "--out")) { out = x; a++; }
        else if (x && !strcmp(o, "--meta")) { meta = x; a++; }
        else if (x && !strcmp(o, "--timeline")) { timeline = x; a++; }
        else { fprintf(stderr, "unknown option %s (see the comment at the top of oz2_time.c)\n", o); return 2; }
    }
    long sizes[64], mods[64];
    const int ns = parse_list(sizes_s, sizes, 64), nm = parse_list(moduli_s, mods, 64);
    if (warm < 0 || reps < 1 || ns < 1 || nm < 1 || panel < 0 || (panel && mem_mb)) {
        fprintf(stderr, "bad options\n");
        return 2;
    }
    for (int i = 0; i < nm; i++)
        if (mods[i] < OZ2_MIN_MODULI || mods[i] > OZ2_MAX_MODULI) { fprintf(stderr, "moduli %d..%d\n", OZ2_MIN_MODULI, OZ2_MAX_MODULI); return 2; }
    int cls[OZ_NUM_CLASSES], nc = 0;
    if (!strcmp(classes, "all")) {
        for (int c = 0; c < OZ_NUM_CLASSES; c++) cls[nc++] = c;
    } else {
        char *d = strdup(classes);
        for (char *t = strtok(d, ","); t; t = strtok(NULL, ",")) {
            const int c = oz_class_from_name(t);
            if (c < 0 || nc == OZ_NUM_CLASSES) { fprintf(stderr, "unknown class %s\n", t); return 2; }
            cls[nc++] = c;
        }
        free(d);
    }
    /* check the selection once in the parent (prints the reason if impossible) */
    {
        s9_sel probe;
        if (s9_select(&probe, backend, stages, cpu, &ho) != 0)
            return 3;
        s9_release(&probe);
    }
    FILE *f = stdout;
    int have_header = 0;
    if (out) {
        FILE *r = resume ? fopen(out, "r") : NULL;
        have_header = r && fgetc(r) != EOF;
        if (r) fclose(r);
        f = fopen(out, resume ? "a" : "w");
        if (!f) { perror(out); return 1; }
    }
    if (meta) {
        FILE *mf = fopen(meta, "a");
        if (mf) { oz_write_environment(mf, "oz2_time", ""); fclose(mf); }
    }
    oz_csv c;
    if (have_header) { c.f = f; c.ncols = NCOLS; c.col = 0; c.errors = 0; }
    else oz_csv_begin(&c, f, COLS, NCOLS);
    fflush(f);
    int fails = 0;
    for (int ci = 0; ci < nc; ci++)
        for (int si = 0; si < ns; si++)
            for (int mi = 0; mi < nm; mi++) {
                const long n = sizes[si];
                const int nmod = (int)mods[mi];
                const double param = oz_class_default_param(cls[ci]);
                const long pan = panel ? panel : panel_for(mem_mb, n, n, n, nmod, !strcmp(backend, "hetero"));
                fflush(f);
                const pid_t pid = fork();
                if (pid == 0) {
                    s9_sel sel;
                    if (s9_select(&sel, backend, stages, cpu, &ho) != 0) _exit(3);
                    double *A = oz_alloc((size_t)(n * n), sizeof(double));
                    double *B = oz_alloc((size_t)(n * n), sizeof(double));
                    double *C = oz_alloc((size_t)(n * n), sizeof(double));
                    double *Clo = dd ? oz_alloc((size_t)(n * n), sizeof(double)) : NULL;
                    int rc = (!A || !B || !C || (dd && !Clo) || pan < 0) ? OZ2_ENOMEM : OZ2_OK;
                    if (rc == OZ2_OK)
                        rc = oz_generate(cls[ci], param, (uint64_t)seed, (int)n, (int)n, (int)n, A, B) ? OZ2_EINVAL : OZ2_OK;
                    const int sthreads = s9_stage_threads(&sel, &ho);
                    static oz2_event evbuf[4096];
#ifdef S9_WITH_S8
                    static s8_task taskbuf[S8_MAX_TASKS];
                    if (timeline && sel.kind == 2) { sel.hctx.tasks = taskbuf; sel.hctx.task_cap = S8_MAX_TASKS; }
#endif
                    FILE *tlf = timeline ? fopen(timeline, "a") : NULL;
                    if (tlf && ftell(tlf) == 0)
                        fprintf(tlf, "backend,class,n,moduli,stage_threads,a_layout,ime_workers,rvv_workers,schedule,"
                                    "run,kind,name,panel,block,product,worker,cpu,engine,t_start_s,t_end_s\n");
                    for (int r = -warm; r < reps && rc == OZ2_OK; r++) {
                        oz2_trace trace = {evbuf, 4096, 0, 0};
                        oz2_options o = {&sel.be, kblock, check, pan, sthreads, tlf ? &trace : NULL,
                                         sthreads > 1 ? s9_pin_stage_thread : NULL, &sel};
                        oz2_stats st;
#ifdef S9_WITH_S6
                        memset(&sel.ctx.times, 0, sizeof sel.ctx.times);
#endif
#ifdef S9_WITH_S8
                        if (sel.kind == 2) s8_reset_stats(&sel.hctx);
#endif
                        rc = dd ? oz2_gemm_dd((int)n, (int)n, (int)n, A, B, C, Clo, nmod, &o, &st, sel.stages)
                                : oz2_gemm_stages((int)n, (int)n, (int)n, A, B, C, nmod, &o, &st, NULL, NULL,
                                                  sel.stages);
                        if (r < 0) continue;
                        double tl = NAN, tp = NAN, tk = NAN, tx = NAN;
                        double bi = NAN, br = NAN;
                        long pi = -1, pr = -1;
#ifdef S9_WITH_S8
                        if (sel.kind == 2) {
                            bi = br = 0;
                            pi = pr = 0;
                            for (int w = 0; w < sel.hctx.n_ime + sel.hctx.n_rvv; w++) {
                                if (w < sel.hctx.n_ime) { bi += sel.hctx.busy[w]; pi += sel.hctx.products[w]; }
                                else { br += sel.hctx.busy[w]; pr += sel.hctx.products[w]; }
                            }
                        }
#endif
#ifdef S9_WITH_S6
                        if (sel.kind == 0 || sel.kind == 1) {
                            tl = sel.ctx.times.t_layout;
                            tp = sel.ctx.times.t_pack;
                            tk = sel.ctx.times.t_kernel;
                            tx = sel.ctx.times.t_execute;
                        }
#endif
                        uint64_t h = s9_fnv(C, sizeof(double) * (size_t)(n * n), 0xcbf29ce484222325ULL);
                        if (dd) h = s9_fnv(Clo, sizeof(double) * (size_t)(n * n), h);
                        char hs[24];
                        snprintf(hs, sizeof hs, "%016" PRIx64, h);
                        oz_csv_str(&c, backend); oz_csv_str(&c, stages);
                        oz_csv_str(&c, sel.kind == 0 ? s9_rvv_kernel() : "");
                        oz_csv_str(&c, sel.kind == 1 ? s9_ime_kernel() : "");
                        oz_csv_int(&c, sel.cpu >= 0 ? sel.cpu : oz_current_cpu());
                        oz_csv_str(&c, oz_class_name(cls[ci])); oz_csv_double(&c, param);
                        oz_csv_int(&c, seed); oz_csv_int(&c, n); oz_csv_int(&c, n); oz_csv_int(&c, n);
                        oz_csv_int(&c, nmod); oz_csv_int(&c, kblock); oz_csv_int(&c, pan);
                        oz_csv_int(&c, st.panels); oz_csv_int(&c, r);
                        oz_csv_double(&c, st.t_total); oz_csv_double(&c, st.t_shift);
                        oz_csv_double(&c, st.t_convert); oz_csv_double(&c, st.t_products);
                        oz_csv_double(&c, tl); oz_csv_double(&c, tp); oz_csv_double(&c, tk); oz_csv_double(&c, tx);
                        oz_csv_double(&c, st.t_reduce); oz_csv_double(&c, st.t_reconstruct);
                        oz_csv_double(&c, st.t_check); oz_csv_int(&c, st.int8_products);
                        oz_csv_int(&c, st.int64_mismatches); oz_csv_int(&c, (long long)st.work_bytes);
                        if (sel.kind == 2) {
                            oz_csv_int(&c, ho.n_ime); oz_csv_int(&c, ho.n_rvv);
                            if (ho.dynamic) oz_csv_str(&c, ""); else oz_csv_double(&c, ho.ime_share);
                            oz_csv_str(&c, ho.dynamic ? "dynamic" : "static");
                            oz_csv_int(&c, ho.ime_as_rvv);
                            oz_csv_double(&c, bi); oz_csv_double(&c, br);
                            oz_csv_int(&c, pi); oz_csv_int(&c, pr);
                        } else {
                            for (int e = 0; e < 9; e++) oz_csv_str(&c, "");
                        }
                        oz_csv_str(&c, hs);
                        oz_csv_str(&c, rc == OZ2_OK ? "ok" : "error");
                        oz_csv_int(&c, sthreads);
                        oz_csv_str(&c, sel.be.a_transposed ? "transposed" : "row");
                        oz_csv_str(&c, dd ? "dd" : "fp64");
                        oz_csv_end_row(&c);
                        fflush(f);
                        if (tlf) {   /* exp05 time line, relative to the start of the run */
                            const double base = trace.len ? trace.ev[0].t0 : 0;
                            const char *sch = sel.kind == 2 ? (ho.dynamic ? "dynamic" : "static") : "";
                            const int ni = sel.kind == 2 ? ho.n_ime : 0, nr = sel.kind == 2 ? ho.n_rvv : 0;
                            for (int e = 0; e < trace.len && e < trace.cap; e++)
                                fprintf(tlf, "%s,%s,%ld,%d,%d,%s,%d,%d,%s,%d,stage,%s,%d,%ld,,,,,%.9f,%.9f\n",
                                        backend, oz_class_name(cls[ci]), n, nmod, sthreads,
                                        sel.be.a_transposed ? "transposed" : "row", ni, nr, sch, r,
                                        oz2_event_name(trace.ev[e].kind), trace.ev[e].panel, trace.ev[e].block,
                                        trace.ev[e].t0 - base, trace.ev[e].t1 - base);
#ifdef S9_WITH_S8
                            if (sel.kind == 2) {
                                const int nt = sel.hctx.task_len < sel.hctx.task_cap ? sel.hctx.task_len : sel.hctx.task_cap;
                                for (int e = 0; e < nt; e++) {
                                    const s8_task *k = &sel.hctx.tasks[e];
                                    fprintf(tlf, "%s,%s,%ld,%d,%d,%s,%d,%d,%s,%d,product,int8_gemm,,,%d,%d,%d,%s,%.9f,%.9f\n",
                                            backend, oz_class_name(cls[ci]), n, nmod, sthreads,
                                            sel.be.a_transposed ? "transposed" : "row", ni, nr, sch, r,
                                            k->product, k->worker, k->cpu, k->ime ? "ime" : "rvv",
                                            k->t0 - base, k->t1 - base);
                                }
                            }
#endif
                            if (trace.dropped)
                                fprintf(stderr, "timeline: %ld stage events dropped\n", trace.dropped);
                            fflush(tlf);
                        }
                    }
                    if (tlf) fclose(tlf);
                    oz_free(A); oz_free(B); oz_free(C); oz_free(Clo);
                    s9_release(&sel);
                    _exit(rc == OZ2_OK ? 0 : 1);
                }
                int status = 0;
                const int waited = pid > 0 && waitpid(pid, &status, 0) == pid;
                if (!waited || WIFSIGNALED(status) || WEXITSTATUS(status) != 0) {
                    fails++;
                    /* a row that records the failure (no row was written for a crash) */
                    for (int i = 0; i < NCOLS; i++) {
                        if (!strcmp(COLS[i], "backend")) oz_csv_str(&c, backend);
                        else if (!strcmp(COLS[i], "stages")) oz_csv_str(&c, stages);
                        else if (!strcmp(COLS[i], "class")) oz_csv_str(&c, oz_class_name(cls[ci]));
                        else if (!strcmp(COLS[i], "m") || !strcmp(COLS[i], "n") || !strcmp(COLS[i], "k")) oz_csv_int(&c, n);
                        else if (!strcmp(COLS[i], "moduli")) oz_csv_int(&c, nmod);
                        else if (!strcmp(COLS[i], "run")) oz_csv_int(&c, -1);
                        else if (!strcmp(COLS[i], "ime_share") && !strcmp(backend, "hetero") && !ho.dynamic) oz_csv_double(&c, ho.ime_share);
                        else if (!strcmp(COLS[i], "schedule") && !strcmp(backend, "hetero")) oz_csv_str(&c, ho.dynamic ? "dynamic" : "static");
                        else if (!strcmp(COLS[i], "status"))
                            oz_csv_str(&c, !waited ? "not_run" : WIFSIGNALED(status) ? "crashed"
                                                    : WEXITSTATUS(status) == 3 ? "unavailable" : "failed");
                        else oz_csv_str(&c, "");
                    }
                    oz_csv_end_row(&c);
                    fflush(f);
                }
            }
    if (f != stdout) fclose(f);
    return fails ? 1 : 0;
}
