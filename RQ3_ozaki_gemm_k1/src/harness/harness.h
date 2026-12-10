/*
 * Ozaki-II GEMM S0 harness: timer, CPU pinning, environment record, CSV writer
 * (roadmap S0) and JSON-lines output, aligned allocation. Plain C11 + POSIX; the same file builds on the host
 * (x86-64) and on the K1 (RISC-V).
 *
 * Output formats: CSV (oz_csv_*: one header line, then one line per
 * measurement; RFC 4180 quoting) for the campaign tables, and one JSON object
 * per line (oz_json_*) for the environment record. Numbers are printed with
 * %.17g so a double read back is the same double; NaN and infinities are
 * written as nan, inf, -inf.
 */
#ifndef OZ_HARNESS_H
#define OZ_HARNESS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* ------------------------------------------------------------- timing */
/* Monotonic time in seconds (CLOCK_MONOTONIC_RAW where available). */
double oz_now(void);
/* Timer resolution in seconds (clock_getres). */
double oz_timer_resolution(void);

/* ------------------------------------------------------------ pinning */
/* Pins the calling thread to one CPU. Returns 0 on success. */
int oz_pin_to_cpu(int cpu);
/* CPU the calling thread runs on now, or -1. */
int oz_current_cpu(void);

/* --------------------------------------------------------- allocation */
/* 64-byte aligned allocation; free with oz_free. Returns NULL on failure
 * or on size overflow (count * size). */
void *oz_alloc(size_t count, size_t size);
void oz_free(void *p);

/* ------------------------------------------------------------- output */
typedef struct {
    FILE *f;
    int first;
} oz_json;

void oz_json_begin(oz_json *j, FILE *f);
void oz_json_str(oz_json *j, const char *key, const char *value);
void oz_json_int(oz_json *j, const char *key, long long value);
void oz_json_double(oz_json *j, const char *key, double value);
void oz_json_bool(oz_json *j, const char *key, int value);
void oz_json_end(oz_json *j);

typedef struct {
    FILE *f;
    int ncols;   /* columns in the header */
    int col;     /* fields written in the current row */
    int errors;  /* rows with a wrong number of fields */
} oz_csv;

/* Writes the header line (column names, quoted if needed). */
void oz_csv_begin(oz_csv *c, FILE *f, const char *const *columns, int ncols);
void oz_csv_str(oz_csv *c, const char *value);
void oz_csv_int(oz_csv *c, long long value);
void oz_csv_double(oz_csv *c, double value);
/* Ends the row; returns 0, or -1 (and counts an error) if the row did not
 * have exactly ncols fields. */
int oz_csv_end_row(oz_csv *c);

/* Writes one "environment" record: machine, kernel, compiler, flags,
 * library versions (MPFR/GMP when given), timer resolution. */
void oz_write_environment(FILE *f, const char *program, const char *extra_versions);

#endif /* OZ_HARNESS_H */
