#include "detector.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(sizeof(float) == 4, "Expected IEEE binary32");

uint64_t now_ns(void)
{
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (uint64_t)value.tv_sec * 1000000000 + (uint64_t)value.tv_nsec;
}

static int read_file(void *ptr, size_t size, size_t n, FILE *file)
{
    return fread(ptr, size, n, file) == n;
}

static int projection_load(projection_t *p, FILE *file, size_t input, size_t output)
{
    p->input = input;
    p->output = output;
    p->weights = malloc(input * output);
    p->scale = malloc(output * sizeof(float));
    p->bias = malloc(output * sizeof(float));
    if (!p->weights || !p->scale || !p->bias
        || !read_file(p->weights, 1, input * output, file)
        || !read_file(p->scale, 4, output, file)
        || !read_file(p->bias, 4, output, file)) return 0;
    for (size_t j = 0; j < output; ++j)
        if (!isfinite(p->scale[j]) || p->scale[j] <= 0 || !isfinite(p->bias[j])) return 0;
#if defined(ENABLE_IME1) && defined(__riscv_vector)
    p->ime_weights = ime_pack_weights(p->weights, output, input);
    if (!p->ime_weights) return 0;
#endif
    return 1;
}

static void projection_free(projection_t *p)
{
    free(p->weights);
    free(p->ime_weights);
    free(p->scale);
    free(p->bias);
}

int model_load(model_t *model, const char *path)
{
    memset(model, 0, sizeof(*model));
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    char tag[4];
    int ok = read_file(tag, 1, 4, file) && !memcmp(tag, "RVA1", 4)
          && read_file(&model->steps, 4, 1, file)
          && model->steps > 0 && model->steps <= MAX_STEPS
          && read_file(model->width, 4, LAYERS, file)
          && read_file(&model->threshold, 4, 1, file) && isfinite(model->threshold);
    for (size_t i = 0; ok && i < LAYERS; ++i) {
        size_t h = model->width[i];
        ok = h && h <= MAX_WIDTH
             && projection_load(&model->input[i], file, i ? model->width[i - 1] : AXES, 3 * h)
             && projection_load(&model->hidden[i], file, h, 3 * h);
    }
    ok = ok && projection_load(&model->output, file, model->width[LAYERS - 1], AXES)
         && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    if (!ok) model_free(model);
    return ok;
}

void model_free(model_t *model)
{
    for (size_t i = 0; i < LAYERS; ++i) {
        projection_free(&model->input[i]);
        projection_free(&model->hidden[i]);
    }
    projection_free(&model->output);
    memset(model, 0, sizeof(*model));
}

int scratch_init(scratch_t *s, const model_t *model, size_t capacity)
{
    memset(s, 0, sizeof(*s));
    if (!capacity || capacity > MAX_BATCH) return 0;
    size_t width = AXES;
    for (size_t i = 0; i < LAYERS; ++i)
        if (model->width[i] > width) width = model->width[i];
    size_t step_size = capacity * width;
    s->capacity = capacity;
    s->sequence[0] = malloc(model->steps * step_size * sizeof(float));
    s->sequence[1] = malloc(model->steps * step_size * sizeof(float));
    s->hidden = malloc(step_size * sizeof(float));
    s->gates[0] = malloc(step_size * 3 * sizeof(float));
    s->gates[1] = malloc(step_size * 3 * sizeof(float));
    s->decoded = malloc(capacity * AXES * sizeof(float));
    s->quantized = malloc(step_size);
    s->scales = malloc(capacity * sizeof(float));
    s->accumulators = malloc(step_size * 3 * sizeof(int32_t));
    if (s->sequence[0] && s->sequence[1] && s->hidden && s->gates[0] && s->gates[1]
        && s->decoded && s->quantized && s->scales && s->accumulators) return 1;
    scratch_free(s);
    return 0;
}

void scratch_free(scratch_t *s)
{
    for (size_t i = 0; i < 2; ++i) {
        free(s->sequence[i]);
        free(s->gates[i]);
    }
    free(s->hidden);
    free(s->decoded);
    free(s->quantized);
    free(s->scales);
    free(s->accumulators);
    memset(s, 0, sizeof(*s));
}

void matmul_scalar(const int8_t *a, const int8_t *b, int32_t *c,
                   size_t m, size_t n, size_t k)
{
    memset(c, 0, m * n * sizeof(*c));
    for (size_t i = 0; i < m; ++i)
        for (size_t p = 0; p < k; ++p)
            for (size_t j = 0; j < n; ++j)
                c[i * n + j] += (int32_t)a[i * k + p] * (int32_t)b[p * n + j];
}

static void project(const projection_t *p, scratch_t *s, backend_t backend, const float *input,
                    size_t rows, float *out, stages_t *clock)
{
    uint64_t start = now_ns();
    size_t k = p->input, n = p->output;
    for (size_t i = 0; i < rows; ++i) {
        float maximum = 0;
        for (size_t j = 0; j < k; ++j)
            maximum = fmaxf(maximum, fabsf(input[i * k + j]));
        const float scale = maximum > 0 ? fmaxf(maximum / 127.0f, FLT_MIN) : 1;
        s->scales[i] = scale;
        for (size_t j = 0; j < k; ++j) {
            float value = roundf(input[i * k + j] / scale);
            s->quantized[i * k + j] = (int8_t)fmaxf(-127, fminf(127, value));
        }
    }
    clock->packing_ns += now_ns() - start;
    uint64_t packing_before = clock->packing_ns;
    start = now_ns();
    if (backend == RVV)
        matmul_rvv(s->quantized, p->weights, s->accumulators, rows, n, k);
    else if (backend == IME)
        matmul_ime(s->quantized, p->ime_weights, s->accumulators, rows, n, k, &clock->packing_ns);
    else
        matmul_scalar(s->quantized, p->weights, s->accumulators, rows, n, k);
    clock->matrix_ns += (now_ns() - start) - (clock->packing_ns - packing_before);

    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < n; ++j)
            out[i * n + j] = (float)s->accumulators[i * n + j] *
                             (s->scales[i] * p->scale[j]) + p->bias[j];
}

static float sigmoid(float value)
{
    return 1.0f / (1.0f + expf(-fmaxf(-80, fminf(80, value))));
}

int detect_batch(const model_t *m, scratch_t *s, backend_t backend, const float *input,
                 size_t batch, float *scores, stages_t *clock)
{
    if (!batch || batch > s->capacity) return 0;
    uint64_t start = now_ns();
    memset(clock, 0, sizeof(*clock));
    for (size_t t = 0; t < m->steps; ++t)
        for (size_t i = 0; i < batch; ++i)
            memcpy(s->sequence[0] + (t * batch + i) * AXES,
                   input + (i * m->steps + t) * AXES, AXES * sizeof(float));
    clock->packing_ns = now_ns() - start;

    for (size_t layer = 0; layer < LAYERS; ++layer) {
        size_t h = m->width[layer], width = m->input[layer].input;
        float *from = s->sequence[layer % 2], *to = s->sequence[(layer + 1) % 2];
        memset(s->hidden, 0, batch * h * sizeof(float));
        for (size_t t = 0; t < m->steps; ++t) {
            project(&m->input[layer], s, backend, from + t * batch * width, batch, s->gates[0], clock);
            project(&m->hidden[layer], s, backend, s->hidden, batch, s->gates[1], clock);
            for (size_t i = 0; i < batch; ++i) {
                const float *xg = s->gates[0] + i * 3 * h;
                const float *hg = s->gates[1] + i * 3 * h;
                for (size_t j = 0; j < h; ++j) {
                    float z = sigmoid(xg[j] + hg[j]);
                    float r = sigmoid(xg[h + j] + hg[h + j]);
                    float candidate = fmaxf(0, xg[2 * h + j] + r * hg[2 * h + j]);
                    size_t i_h = i * h + j;
                    s->hidden[i_h] = z * s->hidden[i_h] + (1 - z) * candidate;
                }
            }
            if (layer != 1) memcpy(to + t * batch * h, s->hidden, batch * h * sizeof(float));
        }
        if (layer == 1)
            for (size_t t = 0; t < m->steps; ++t)
                memcpy(to + t * batch * h, s->hidden, batch * h * sizeof(float));
    }

    double sums[MAX_BATCH] = {0};
    for (size_t t = 0; t < m->steps; ++t) {
        project(&m->output, s, backend, s->sequence[0] + t * batch * m->output.input,
                batch, s->decoded, clock);
        uint64_t scoring_start = now_ns();
        for (size_t i = 0; i < batch; ++i)
            for (size_t j = 0; j < AXES; ++j) {
                double d = (double)input[(i * m->steps + t) * AXES + j] - s->decoded[i * AXES + j];
                sums[i] += d * d;
            }
        clock->scoring_ns += now_ns() - scoring_start;
    }
    for (size_t i = 0; i < batch; ++i) {
        scores[i] = (float)(sums[i] / (m->steps * AXES));
        if (!isfinite(scores[i])) return 0;
    }
    clock->inference_ns = now_ns() - start - clock->packing_ns - clock->scoring_ns;
    return 1;
}

int trace_load(trace_t *trace, const char *path)
{
    memset(trace, 0, sizeof(*trace));
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    char tag[4];
    int ok = read_file(tag, 1, 4, file) && !memcmp(tag, "RVT1", 4)
          && read_file(&trace->steps, 4, 1, file) && trace->steps && trace->steps <= MAX_STEPS
          && read_file(&trace->streams, 4, 1, file) && trace->streams && trace->streams <= MAX_BATCH
          && read_file(&trace->windows, 4, 1, file) && trace->windows && trace->windows <= 100000
          && read_file(&trace->period_ns, 8, 1, file) && trace->period_ns && trace->period_ns <= 10000000000ULL;
    if (ok) {
        size_t n = (size_t)trace->steps * trace->streams * trace->windows * AXES;
        ok = n <= 200000000;
        if (ok) {
            trace->data = malloc(n * sizeof(float));
            ok = trace->data && read_file(trace->data, 4, n, file) && fgetc(file) == EOF && !ferror(file);
        }
    }
    fclose(file);
    if (!ok) trace_free(trace);
    return ok;
}

void trace_free(trace_t *trace)
{
    free(trace->data);
    memset(trace, 0, sizeof(*trace));
}
