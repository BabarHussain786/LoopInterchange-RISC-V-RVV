#ifndef DETECTOR_H
#define DETECTOR_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define AXES 3
#define LAYERS 4
#define MAX_BATCH 64
#define MAX_WIDTH 256
#define MAX_STEPS 4096

typedef enum { SCALAR, RVV, IME } backend_t;
typedef enum { IMMEDIATE_SCALAR, IMMEDIATE_RVV, FIXED_RVV, FIXED_IME, DISPATCH } dispatch_mode_t;

typedef struct {
    size_t input, output;
    int8_t *weights;                 /* K by N, row major */
    int8_t *ime_weights;             /* immutable packed columns */
    float *scale, *bias;             /* one value per output */
} projection_t;

typedef struct {
    uint32_t steps, width[LAYERS];
    float threshold;
    projection_t input[LAYERS], hidden[LAYERS], output;
} model_t;

typedef struct {
    float *sequence[2], *hidden, *gates[2], *decoded, *scales;
    int8_t *quantized;
    int32_t *accumulators;
    size_t capacity;
} scratch_t;

typedef struct {
    uint64_t packing_ns, inference_ns, scoring_ns, matrix_ns;
} stages_t;

typedef struct {
    uint32_t steps, streams, windows;
    uint64_t period_ns;
    float *data;                     /* stream, window, timestep, axis */
} trace_t;

typedef struct {
    uint64_t rvv[MAX_BATCH + 1], ime[MAX_BATCH + 1];
} service_t;

typedef struct {
    size_t count;
    backend_t backend;
    uint64_t wake;
} decision_t;

uint64_t now_ns(void);
int model_load(model_t *model, const char *path);
void model_free(model_t *model);
int scratch_init(scratch_t *scratch, const model_t *model, size_t capacity);
void scratch_free(scratch_t *scratch);
int trace_load(trace_t *trace, const char *path);
void trace_free(trace_t *trace);

void matmul_scalar(const int8_t *, const int8_t *, int32_t *, size_t, size_t, size_t);
void matmul_rvv(const int8_t *, const int8_t *, int32_t *, size_t, size_t, size_t);
int8_t *ime_pack_weights(const int8_t *, size_t, size_t);
void matmul_ime(const int8_t *, const int8_t *, int32_t *, size_t, size_t, size_t, uint64_t *);
int rvv_compiled(void);
int ime_probe(void);
int detect_batch(const model_t *, scratch_t *, backend_t, const float *, size_t, float *, stages_t *);

decision_t choose_dispatch(dispatch_mode_t, size_t, size_t, uint64_t, uint64_t,
                           uint64_t, uint64_t, const service_t *);

#endif
