#include "detector.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int check_matmul(backend_t backend)
{
    const size_t shapes[][3] = {{1, 3, 3}, {4, 4, 8}, {7, 11, 13}, {12, 150, 100}, {64, 300, 50}};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(*shapes); ++s) {
        size_t m = shapes[s][0], n = shapes[s][1], k = shapes[s][2];
        int8_t a[m*k], b[k*n];
        int32_t expected[m*n], actual[m*n];
        uint32_t state = 971;
        for (size_t i = 0; i < m*k; ++i) {
            state = state * 1664525u + 1013904223u;
            a[i] = (int8_t)((int)(state >> 24) - 128);
        }
        for (size_t i = 0; i < k*n; ++i) {
            state = state * 1664525u + 1013904223u;
            b[i] = (int8_t)((int)(state >> 24) - 128);
        }
        matmul_scalar(a, b, expected, m, n, k);
        uint64_t packing = 0;
        if (backend == RVV) matmul_rvv(a, b, actual, m, n, k);
        else if (backend == IME) {
            int8_t *packed = ime_pack_weights(b, n, k);
            if (!packed) return 0;
            matmul_ime(a, packed, actual, m, n, k, &packing);
            free(packed);
        }
        else {
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < n; ++j) {
                    int64_t total = 0;
                    for (size_t p = 0; p < k; ++p) total += (int64_t)a[i*k+p] * b[p*n+j];
                    actual[i*n+j] = (int32_t)total;
                }
        }
        if (memcmp(expected, actual, m*n*sizeof(*actual))) {
            fprintf(stderr, "INT32 mismatch for backend %d, M=%zu N=%zu K=%zu\n", backend, m, n, k);
            return 0;
        }
    }
    return 1;
}

static int check_schedule(void)
{
    service_t cost = {0};
    cost.rvv[1] = 100;
    cost.ime[1] = 120;
    cost.rvv[2] = 190;
    cost.ime[2] = 205;
    cost.rvv[4] = 140;
    cost.ime[4] = 160;
    decision_t rvv = choose_dispatch(DISPATCH, 4, 4, 30, 0, 250, 50, &cost);
    cost.ime[4] = 130;
    decision_t ime = choose_dispatch(DISPATCH, 4, 4, 30, 0, 250, 50, &cost);
    decision_t short_budget = choose_dispatch(DISPATCH, 4, 4, 125, 0, 250, 50, &cost);
    decision_t wait = choose_dispatch(DISPATCH, 1, 4, 10, 0, 250, 50, &cost);
    decision_t fixed_rvv = choose_dispatch(FIXED_RVV, 2, 4, 51, 0, 250, 50, &cost);
    decision_t fixed_ime = choose_dispatch(FIXED_IME, 2, 4, 51, 0, 250, 50, &cost);
    return rvv.backend == RVV && rvv.count == 4 && ime.backend == IME && ime.count == 4
        && short_budget.backend == RVV && short_budget.count == 1
        && wait.count == 0 && wait.wake == 50
        && fixed_rvv.count == fixed_ime.count && fixed_rvv.count == 2
        && fixed_rvv.backend == RVV && fixed_ime.backend == IME;
}

static int check_trace(const char *model_file, const char *trace_file, const char *scores_file,
                       int has_rvv, int has_ime)
{
    model_t model = {0};
    trace_t trace = {0};
    scratch_t scratch = {0};
    FILE *golden = fopen(scores_file, "r");
    int ok = golden && model_load(&model, model_file) && trace_load(&trace, trace_file)
             && trace.steps == model.steps && scratch_init(&scratch, &model, trace.streams);
    size_t elements = trace.steps * AXES;
    float *inputs = ok ? malloc(trace.streams * elements * sizeof(float)) : NULL;
    float reference[MAX_BATCH], actual[MAX_BATCH];
    stages_t clock;
    ok = ok && inputs;
    for (size_t frame = 0; ok && frame < trace.windows; ++frame) {
        for (size_t stream = 0; stream < trace.streams; ++stream)
            memcpy(inputs + stream * elements, trace.data + (stream * trace.windows + frame) * elements,
                   elements * sizeof(float));
        ok = detect_batch(&model, &scratch, SCALAR, inputs, trace.streams, reference, &clock);
        for (size_t stream = 0; ok && stream < trace.streams; ++stream) {
            float expected;
            int alert;
            ok = fscanf(golden, "%f %d", &expected, &alert) == 2
                 && fabsf(reference[stream] - expected) <= 1e-4f * fmaxf(1, fabsf(expected))
                 && (reference[stream] >= model.threshold) == alert;
        }
        for (int candidate = RVV; ok && candidate <= IME; ++candidate) {
            if ((candidate == RVV && !has_rvv) || (candidate == IME && !has_ime)) continue;
            ok = detect_batch(&model, &scratch, (backend_t)candidate, inputs, trace.streams, actual, &clock)
                 && !memcmp(reference, actual, trace.streams * sizeof(float));
        }
    }
    if (golden) fclose(golden);
    free(inputs);
    model_free(&model);
    trace_free(&trace);
    scratch_free(&scratch);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc != 1 && argc != 4 && argc != 5) {
        fputs("Usage: test_backends [MODEL TRACE GOLDEN [--native]]\n", stderr);
        return EXIT_FAILURE;
    }
    int require = argc == 5 && !strcmp(argv[4], "--native");
    if (argc == 5 && !require) return EXIT_FAILURE;
    int rvv = rvv_compiled(), ime = ime_probe();
    if (require && (!rvv || !ime)) {
        fputs("Both native backends are required. Check build flags and CPU affinity.\n", stderr);
        return EXIT_FAILURE;
    }
    if (!check_schedule() || !check_matmul(SCALAR)
        || (rvv && !check_matmul(RVV)) || (ime && !check_matmul(IME))
        || (argc >= 4 && !check_trace(argv[1], argv[2], argv[3], rvv, ime))) {
        fputs("Backend correctness check failed.\n", stderr);
        return EXIT_FAILURE;
    }
    printf("PASS: scalar, dispatch policy, RVV=%s, IME=%s, golden trace=%s\n",
           rvv ? "verified" : "unavailable", ime ? "verified" : "unavailable",
           argc >= 4 ? "verified" : "not supplied");
    return EXIT_SUCCESS;
}
