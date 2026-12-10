/*
 * Accuracy sweep on the host (roadmap stage A2): Scheme II error against the
 * exact product (MPFR, S2) for every input class, size, seed and number of
 * moduli, plus the native FP64 and FP32 errors on the same inputs.
 *
 * One CSV row per (class, size, seed, method), written immediately. The
 * native FP32 row is written last for a (class, size, seed), so --resume skips
 * exactly the inputs whose rows are complete.
 *
 * Every INT8 product is checked against INT64 (status "int64_mismatch" if
 * not; this never happened in the tests).
 *
 * Usage: oz2_accuracy [--classes all|uniform,...] [--sizes 64,128,256,512]
 *        [--seeds 5] [--moduli 6,8,10,12,13,14,15,16,18,20] [--out a2.csv] [--resume]
 *        [--meta env.jsonl] [--dd]
 *
 * --dd (revision 2026-12): also a row "ozaki2_dd" per number of moduli: the
 * double-double result hi + lo of oz2_gemm_dd, with its error measured in
 * double-double against the reference (max_rel, max_scaled, norm_rel of
 * hi + lo; the reference is exact to about 2^-106).
 */
#include "oz2.h"
#include "harness.h"
#include "inputs.h"
#include "mpfr_reference.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const COLS[] = {"method", "moduli", "int8_products", "class", "param", "n", "seed",
                                   "max_rel", "max_scaled", "max_scaled_zero", "norm_rel", "nonfinite",
                                   "zero_entries", "t_s", "status"};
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

/* keys "class|n|seed" whose native_fp32 row exists (complete) */
static char **done_keys(const char *path, int *count)
{
    *count = 0;
    FILE *f = fopen(path, "r");
    if (!f)
        return NULL;
    char line[4096];
    char **keys = NULL;
    int cap = 0;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "native_fp32,", 12) != 0)
            continue;
        /* method,moduli,int8_products,class,param,n,seed,... */
        char *fld[8];
        int nf = 0;
        for (char *p = line; nf < 8; ) {
            fld[nf++] = p;
            char *q = strchr(p, ',');
            if (!q) break;
            *q = 0;
            p = q + 1;
        }
        if (nf < 8) continue;
        if (*count == cap) {
            cap = cap ? 2 * cap : 64;
            keys = realloc(keys, sizeof(char *) * (size_t)cap);
        }
        char k[256];
        snprintf(k, sizeof k, "%s|%s|%s", fld[3], fld[5], fld[6]);
        keys[(*count)++] = strdup(k);
    }
    fclose(f);
    return keys;
}

static void row(oz_csv *c, const char *method, long nmod, long prods, oz_class cl, double param,
                long n, long seed, const oz_metrics *m, double t, const char *status)
{
    oz_csv_str(c, method);
    if (nmod > 0) oz_csv_int(c, nmod); else oz_csv_str(c, "");
    if (nmod > 0) oz_csv_int(c, prods); else oz_csv_str(c, "");
    oz_csv_str(c, oz_class_name(cl));
    oz_csv_double(c, param);
    oz_csv_int(c, n);
    oz_csv_int(c, seed);
    oz_csv_double(c, m->max_rel);
    oz_csv_double(c, m->max_scaled);
    oz_csv_double(c, m->max_scaled_zero);
    oz_csv_double(c, m->norm_rel);
    oz_csv_int(c, m->nonfinite);
    oz_csv_int(c, m->zero_entries);
    oz_csv_double(c, t);
    oz_csv_str(c, status);
    oz_csv_end_row(c);
    fflush(c->f);
}

/* Error of the double-double result (hi + lo) against the reference
 * (ref.hi + ref.lo), formed as (hi - rhi) + (lo - rlo): the two differences are
 * exact when hi and rhi agree to within a few ulps (Sterbenz), which holds for
 * every result that is accurate at all. */
static void dd_metrics(const oz_reference *ref, const double *H, const double *L, oz_metrics *out)
{
    memset(out, 0, sizeof *out);
    double num2 = 0, den2 = 0;
    const size_t N = (size_t)ref->m * (size_t)ref->n;
    for (size_t e = 0; e < N; e++) {
        if (!isfinite(H[e]) || !isfinite(L[e])) { out->nonfinite++; continue; }
        const double err = fabs((H[e] - ref->hi[e]) + (L[e] - ref->lo[e]));
        const double c = fabs(ref->hi[e]);
        if (ref->zero[e]) {
            out->zero_entries++;
            const double s = ref->absab[e] > 0 ? err / ref->absab[e] : err;
            if (s > out->max_scaled_zero) out->max_scaled_zero = s;
        } else {
            out->nonzero_entries++;
            if (err / c > out->max_rel) out->max_rel = err / c;
        }
        const double s = ref->absab[e] > 0 ? err / ref->absab[e] : err;
        if (s > out->max_scaled) out->max_scaled = s;
        num2 += err * err;
        den2 += ref->hi[e] * ref->hi[e];
    }
    out->norm_rel = den2 > 0 ? sqrt(num2 / den2) : sqrt(num2);
}

int main(int argc, char **argv)
{
    const char *classes = "all", *out = NULL, *meta = NULL;
    char sizes_s[256] = "64,128,256,512", moduli_s[256] = "6,8,10,12,13,14,15,16,18,20";
    long nseeds = 5;
    int resume = 0, dd = 0;
    for (int a = 1; a < argc; a++) {
        const char *o = argv[a], *x = a + 1 < argc ? argv[a + 1] : NULL;
        if (!strcmp(o, "--resume")) resume = 1;
        else if (!strcmp(o, "--dd")) dd = 1;
        else if (x && !strcmp(o, "--classes")) { classes = x; a++; }
        else if (x && !strcmp(o, "--sizes")) { snprintf(sizes_s, sizeof sizes_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--moduli")) { snprintf(moduli_s, sizeof moduli_s, "%s", x); a++; }
        else if (x && !strcmp(o, "--seeds")) { nseeds = atol(x); a++; }
        else if (x && !strcmp(o, "--out")) { out = x; a++; }
        else if (x && !strcmp(o, "--meta")) { meta = x; a++; }
        else { fprintf(stderr, "unknown option %s\n", o); return 2; }
    }
    long sizes[64], mods[64];
    const int ns = parse_list(sizes_s, sizes, 64), nm = parse_list(moduli_s, mods, 64);
    if (ns < 1 || nm < 1 || nseeds < 1) { fprintf(stderr, "bad options\n"); return 2; }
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
    int ndone = 0;
    char **done = (resume && out) ? done_keys(out, &ndone) : NULL;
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
        if (mf) { oz_write_environment(mf, "oz2_accuracy", oz_reference_versions()); fclose(mf); }
    }
    oz_csv c;
    if (have_header) { c.f = f; c.ncols = NCOLS; c.col = 0; c.errors = 0; }
    else oz_csv_begin(&c, f, COLS, NCOLS);
    int fails = 0;
    for (int ci = 0; ci < nc; ci++)
        for (int si = 0; si < ns; si++)
            for (long seed = 1; seed <= nseeds; seed++) {
                const long n = sizes[si];
                const double param = oz_class_default_param(cls[ci]);
                char key[256];
                snprintf(key, sizeof key, "%s|%ld|%ld", oz_class_name(cls[ci]), n, seed);
                int skip = 0;
                for (int i = 0; i < ndone && !skip; i++) skip = !strcmp(done[i], key);
                if (skip) continue;
                double *A = oz_alloc((size_t)(n * n), 8), *B = oz_alloc((size_t)(n * n), 8);
                double *C = oz_alloc((size_t)(n * n), 8);
                oz_reference ref;
                if (!A || !B || !C || oz_generate(cls[ci], param, (uint64_t)seed, (int)n, (int)n, (int)n, A, B) ||
                    oz_reference_compute((int)n, (int)n, (int)n, A, B, &ref)) {
                    fprintf(stderr, "cannot prepare %s\n", key);
                    fails++;
                    oz_free(A); oz_free(B); oz_free(C);
                    continue;
                }
                oz_metrics m;
                for (int q = 0; q < nm; q++) {
                    oz2_options o = {NULL, 0, 1, 0};
                    oz2_stats st;
                    /* with --dd one oz2_gemm_dd call gives both rows: its hi is bit-identical to
                     * oz2_gemm for every number of moduli (test T11), so the FP64 row is unchanged
                     * and the run takes half the time (revision 2026-12). t_s is then the dd call
                     * for both rows; timing results come from oz2_time, not from here. */
                    double *Lo = dd ? oz_alloc((size_t)(n * n), 8) : NULL;
                    const double t0 = oz_now();
                    const int rc = !dd ? oz2_gemm((int)n, (int)n, (int)n, A, B, C, (int)mods[q], &o, &st)
                                 : Lo ? oz2_gemm_dd((int)n, (int)n, (int)n, A, B, C, Lo, (int)mods[q], &o, &st, NULL)
                                      : OZ2_ENOMEM;
                    const double t = oz_now() - t0;
                    const char *status = rc == OZ2_OK ? "ok" : rc == OZ2_EINT64 ? "int64_mismatch" : "error";
                    oz_metrics_compute(&ref, C, &m);
                    row(&c, "ozaki2", mods[q], st.int8_products, cls[ci], param, n, seed, &m, t, status);
                    fails += rc != OZ2_OK;
                    if (dd) {
                        oz_metrics md;
                        dd_metrics(&ref, C, Lo, &md);
                        row(&c, "ozaki2_dd", mods[q], st.int8_products, cls[ci], param, n, seed, &md, t, status);
                        oz_free(Lo);
                    }
                }
                double t0 = oz_now();
                oz_gemm_fp64((int)n, (int)n, (int)n, A, B, C);
                double t = oz_now() - t0;
                oz_metrics_compute(&ref, C, &m);
                row(&c, "native_fp64", 0, 0, cls[ci], param, n, seed, &m, t, "ok");
                t0 = oz_now();
                oz_gemm_fp32((int)n, (int)n, (int)n, A, B, C);
                t = oz_now() - t0;
                oz_metrics_compute(&ref, C, &m);
                row(&c, "native_fp32", 0, 0, cls[ci], param, n, seed, &m, t, "ok");   /* last: marks complete */
                oz_reference_free(&ref);
                oz_free(A); oz_free(B); oz_free(C);
            }
    if (f != stdout) fclose(f);
    for (int i = 0; i < ndone; i++) free(done[i]);
    free(done);
    return fails ? 1 : 0;
}
