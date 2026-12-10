/* Ozaki-II GEMM S0 harness; see harness.h. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "harness.h"

#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <time.h>

#ifndef OZ_CFLAGS
#define OZ_CFLAGS "unknown"
#endif

#if defined(CLOCK_MONOTONIC_RAW)
#define OZ_CLOCK CLOCK_MONOTONIC_RAW
#else
#define OZ_CLOCK CLOCK_MONOTONIC
#endif

double oz_now(void)
{
    struct timespec ts;
    clock_gettime(OZ_CLOCK, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

double oz_timer_resolution(void)
{
    struct timespec ts;
    if (clock_getres(OZ_CLOCK, &ts) != 0)
        return -1.0;
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int oz_pin_to_cpu(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof set, &set) == 0 ? 0 : -1;
}

int oz_current_cpu(void)
{
    return sched_getcpu();
}

void *oz_alloc(size_t count, size_t size)
{
    if (size != 0 && count > SIZE_MAX / size)
        return NULL;
    size_t bytes = count * size;
    if (bytes == 0)
        bytes = 64;
    bytes = (bytes + 63) & ~(size_t)63;
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0)
        return NULL;
    return p;
}

void oz_free(void *p)
{
    free(p);
}

/* -------------------------------------------------------------- JSON */
static void key(oz_json *j, const char *k)
{
    fputs(j->first ? "{" : ",", j->f);
    j->first = 0;
    fprintf(j->f, "\"%s\":", k);
}

void oz_json_begin(oz_json *j, FILE *f)
{
    j->f = f;
    j->first = 1;
}

void oz_json_str(oz_json *j, const char *k, const char *v)
{
    key(j, k);
    fputc('"', j->f);
    for (const char *p = v ? v : ""; *p; p++) {
        if (*p == '"' || *p == '\\')
            fputc('\\', j->f);
        if ((unsigned char)*p < 0x20)
            fprintf(j->f, "\\u%04x", (unsigned char)*p);
        else
            fputc(*p, j->f);
    }
    fputc('"', j->f);
}

void oz_json_int(oz_json *j, const char *k, long long v)
{
    key(j, k);
    fprintf(j->f, "%lld", v);
}

void oz_json_double(oz_json *j, const char *k, double v)
{
    key(j, k);
    if (isnan(v))
        fputs("\"nan\"", j->f);
    else if (isinf(v))
        fputs(v > 0 ? "\"inf\"" : "\"-inf\"", j->f);
    else
        fprintf(j->f, "%.17g", v);
}

void oz_json_bool(oz_json *j, const char *k, int v)
{
    key(j, k);
    fputs(v ? "true" : "false", j->f);
}

void oz_json_end(oz_json *j)
{
    if (j->first)
        fputc('{', j->f);
    fputs("}\n", j->f);
    fflush(j->f);
}

void oz_write_environment(FILE *f, const char *program, const char *extra)
{
    struct utsname u;
    oz_json j;
    oz_json_begin(&j, f);
    oz_json_str(&j, "record_type", "environment");
    oz_json_str(&j, "program", program);
    if (uname(&u) == 0) {
        oz_json_str(&j, "machine", u.machine);
        oz_json_str(&j, "kernel", u.release);
    }
#if defined(__clang__)
    oz_json_str(&j, "compiler", "clang " __clang_version__);
#elif defined(__GNUC__)
    oz_json_str(&j, "compiler", "gcc " __VERSION__);
#endif
    oz_json_str(&j, "cflags", OZ_CFLAGS);
#if defined(__FP_FAST_FMA)
    oz_json_bool(&j, "fp_fast_fma_macro", 1);
#endif
    oz_json_str(&j, "versions", extra ? extra : "");
    oz_json_double(&j, "timer_resolution_s", oz_timer_resolution());
    oz_json_int(&j, "cpu", oz_current_cpu());
    oz_json_end(&j);
}

/* ---------------------------------------------------------------- CSV */
static void csv_field(oz_csv *c, const char *v)
{
    if (c->col++ > 0)
        fputc(',', c->f);
    if (strpbrk(v, ",\"\r\n") == NULL) {
        fputs(v, c->f);
        return;
    }
    fputc('"', c->f);
    for (; *v; v++) {
        if (*v == '"')
            fputc('"', c->f);
        fputc(*v, c->f);
    }
    fputc('"', c->f);
}

void oz_csv_begin(oz_csv *c, FILE *f, const char *const *columns, int ncols)
{
    c->f = f;
    c->ncols = ncols;
    c->col = 0;
    c->errors = 0;
    for (int i = 0; i < ncols; i++)
        csv_field(c, columns[i]);
    fputc('\n', f);
    c->col = 0;
}

void oz_csv_str(oz_csv *c, const char *v) { csv_field(c, v ? v : ""); }

void oz_csv_int(oz_csv *c, long long v)
{
    char b[32];
    snprintf(b, sizeof b, "%lld", v);
    csv_field(c, b);
}

void oz_csv_double(oz_csv *c, double v)
{
    char b[40];
    if (isnan(v))
        snprintf(b, sizeof b, "nan");
    else if (isinf(v))
        snprintf(b, sizeof b, v > 0 ? "inf" : "-inf");
    else
        snprintf(b, sizeof b, "%.17g", v);
    csv_field(c, b);
}

int oz_csv_end_row(oz_csv *c)
{
    fputc('\n', c->f);
    const int ok = c->col == c->ncols;
    c->col = 0;
    if (!ok)
        c->errors++;
    return ok ? 0 : -1;
}
