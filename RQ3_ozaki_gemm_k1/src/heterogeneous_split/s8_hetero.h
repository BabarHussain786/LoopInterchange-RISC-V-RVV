/*
 * S8 (roadmap R9): heterogeneous Scheme II back-end. The INT8 products of the
 * different moduli are independent, so they are shared out between IME
 * workers (K1 cores 0-3) and RVV workers (K1 cores 4-7) with OpenMP, each
 * worker pinned and with its own S6 back-end context.
 *
 * Split (measured, not fixed):
 *   static   the first round(ime_share * nmod) products go to the IME workers,
 *            the rest to the RVV workers; within a group, round robin
 *   dynamic  every worker takes the next unclaimed product (shared counter)
 * Each product is exact (INT32, K <= 131071), so the result is the same bits
 * for every split and schedule (checked by oz2_gate / test_s8).
 *
 * As in RQ2's execution model, the IME workers must run on IME cores: an IME
 * worker that is not on an IME core refuses (no silent fallback).
 * ime_as_rvv = 1 is for testing the scheduling without IME (QEMU): the "IME"
 * workers then call the RVV back-end. Results from such runs are not
 * heterogeneous results.
 */
#ifndef S8_HETERO_H
#define S8_HETERO_H

#include "s6_backends.h"

#define S8_MAX_WORKERS 16
#define S8_MAX_TASKS 4096   /* product time line entries kept per GEMM (exp05) */

/* one INT8 product as run by a worker (exp05 time line; oz2_now() clock) */
typedef struct {
    int product;        /* modulus index t */
    int worker;         /* 0..n_ime-1 IME, then RVV */
    int cpu;            /* core the worker ran on */
    int ime;            /* 1 if computed with the IME back-end */
    double t0, t1;
} s8_task;

typedef struct {
    int n_ime, n_rvv;                 /* workers per group */
    int ime_cpus[S8_MAX_WORKERS];     /* CPU per IME worker (-1: do not pin) */
    int rvv_cpus[S8_MAX_WORKERS];
    double ime_share;                 /* static: share of the products for IME */
    int dynamic;                      /* 1: shared counter instead of static split */
    int ime_as_rvv;                   /* testing only, see above */
    /* filled in by the back-end, per call (summed over the K blocks) */
    s6_ctx ctx[S8_MAX_WORKERS];       /* worker w: 0..n_ime-1 IME, then RVV */
    double busy[S8_MAX_WORKERS];      /* seconds in back-end calls */
    long products[S8_MAX_WORKERS];    /* products computed */
    int last_error;
    int a_transposed;                 /* 1: A planes arrive as A^T (no transpose per product) */
    /* exp05 time line: filled when tasks != NULL (caller-owned, cap entries) */
    s8_task *tasks;
    int task_cap, task_len;
    long task_dropped;
} s8_ctx;

/* Prepares ctx with K1 defaults: IME workers on 0..n_ime-1, RVV on 4..4+n_rvv-1.
 * Set a_transposed (and tasks/task_cap for a time line) before s8_backend. */
void s8_init(s8_ctx *x, int n_ime, int n_rvv, double ime_share, int dynamic);
void s8_reset_stats(s8_ctx *x);
void s8_free(s8_ctx *x);
oz2_backend s8_backend(s8_ctx *x);

#endif
