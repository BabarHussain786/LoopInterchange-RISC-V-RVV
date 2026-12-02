#include "detector.h"
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint64_t ready, start, done;
    stages_t stages;
    size_t batch;
    backend_t backend;
    float score;
} result_t;

static int number(const char *text, uint64_t min, uint64_t max, uint64_t *value)
{
    char *end;
    errno = 0;
    *value = strtoull(text, &end, 10);
    return *text && *text != '-' && !errno && !*end && *value >= min && *value <= max;
}

static int get_mode(const char *text, dispatch_mode_t *mode)
{
    const char *names[] = {"scalar", "rvv", "ime", "dispatch"};
    for (size_t i = 0; i < 4; ++i)
        if (!strcmp(text, names[i])) {
            *mode = (dispatch_mode_t)i;
            return 1;
        }
    return 0;
}

static int require_mode(dispatch_mode_t mode)
{
    if (mode == IMMEDIATE_SCALAR) return 1;
    if (!rvv_compiled()) {
        fputs("RVV mode requires an RVV build on a compatible CPU.\n", stderr);
        return 0;
    }
    if ((mode == FIXED_IME || mode == DISPATCH) && !ime_probe()) {
        fputs("The IME1 arithmetic probe failed on the assigned CPU. Pin to a verified IME1 core.\n", stderr);
        return 0;
    }
    return 1;
}

static int read_service(const char *file, service_t *service)
{
    memset(service, 0, sizeof(*service));
    FILE *f = fopen(file, "r");
    if (!f) return 0;
    unsigned batch;
    uint64_t rvv, ime;
    int fields;
    while ((fields = fscanf(f, "%u %" SCNu64 " %" SCNu64, &batch, &rvv, &ime)) == 3) {
        if (!batch || batch > MAX_BATCH || !rvv || !ime || rvv > 10000000000ULL || ime > 10000000000ULL
            || service->rvv[batch]) {
            fclose(f);
            return 0;
        }
        service->rvv[batch] = rvv;
        service->ime[batch] = ime;
    }
    int ok = fields == EOF && service->rvv[1] && !ferror(f);
    fclose(f);
    return ok;
}

static uint64_t release_at(size_t index, size_t streams, uint64_t start, uint64_t period, int stagger)
{
    return start + (index / streams) * period + (stagger ? (index % streams) * period / streams : 0);
}

static const float *get_window(const trace_t *trace, size_t stream, size_t window)
{
    return trace->data + (stream * trace->windows + window) * trace->steps * AXES;
}

static int sleep_until(uint64_t when)
{
    struct timespec ts = {(time_t)(when / 1000000000), (long)(when % 1000000000)};
    int status;
    do { status = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL); } while (status == EINTR);
    return status == 0;
}

static int calibrate(const model_t *model, const trace_t *trace, dispatch_mode_t mode,
                     size_t batch, size_t reps)
{
    scratch_t scratch;
    if (!scratch_init(&scratch, model, batch)) return 0;
    size_t elements = model->steps * AXES;
    float *inputs = malloc(batch * elements * sizeof(float));
    uint64_t *times = malloc(reps * sizeof(uint64_t));
    float scores[MAX_BATCH];
    stages_t stages;
    int ok = inputs && times;
    backend_t backend = mode == FIXED_IME ? IME : mode == IMMEDIATE_RVV ? RVV : SCALAR;
    for (size_t i = 0; ok && i < reps + 3; ++i) {
        uint64_t start = now_ns();
        for (size_t row = 0; row < batch; ++row)
            memcpy(inputs + row * elements, get_window(trace, row, i % trace->windows), elements * sizeof(float));
        ok = detect_batch(model, &scratch, backend, inputs, batch, scores, &stages);
        if (i >= 3) times[i - 3] = now_ns() - start;
    }
    if (ok) {
        puts("service_ns");
        for (size_t i = 0; i < reps; ++i) printf("%" PRIu64 "\n", times[i]);
    }
    free(inputs);
    free(times);
    scratch_free(&scratch);
    return ok;
}

static int run_replay(const model_t *model, const trace_t *trace, dispatch_mode_t mode,
                      size_t streams, uint64_t deadline, uint64_t wait, size_t limit,
                      const service_t *service, int stagger)
{
    size_t count = streams * trace->windows;
    size_t elements = model->steps * AXES;
    scratch_t scratch;
    if (!scratch_init(&scratch, model, limit)) return 0;
    float *inputs = malloc(limit * elements * sizeof(float));
    result_t *results = malloc(count * sizeof(*results));
    int ok = inputs && results;
    float scores[MAX_BATCH];
    stages_t warmup;
    if (ok) {
        backend_t warm_backend = mode == IMMEDIATE_SCALAR ? SCALAR : RVV;
        if (mode == FIXED_IME) warm_backend = IME;
        ok = detect_batch(model, &scratch, warm_backend, get_window(trace, 0, 0), 1, scores, &warmup);
        if (ok && mode == DISPATCH)
            ok = detect_batch(model, &scratch, IME, get_window(trace, 0, 0), 1, scores, &warmup);
    }
    uint64_t epoch = now_ns() + 20000000;
    for (size_t head = 0; ok && head < count;) {
        uint64_t arrival = release_at(head, streams, epoch, trace->period_ns, stagger);
        uint64_t now = now_ns();
        if (now < arrival) {
            ok = sleep_until(arrival);
            continue;
        }
        size_t ready = 1;
        while (ready < limit && head + ready < count
               && release_at(head + ready, streams, epoch, trace->period_ns, stagger) <= now) ++ready;
        uint64_t allowed_wait = head + ready < count ? wait : 0;
        decision_t decision = choose_dispatch(mode, ready, limit, now, arrival, deadline, allowed_wait, service);
        if (!decision.count) {
            uint64_t next = release_at(head + ready, streams, epoch, trace->period_ns, stagger);
            ok = sleep_until(next < decision.wake ? next : decision.wake);
            continue;
        }
        uint64_t start = now_ns();
        for (size_t i = 0; i < decision.count; ++i) {
            size_t job = head + i;
            memcpy(inputs + i * elements, get_window(trace, job % streams, job / streams), elements * sizeof(float));
        }
        uint64_t copy_ns = now_ns() - start;
        stages_t stages;
        ok = detect_batch(model, &scratch, decision.backend, inputs, decision.count, scores, &stages);
        stages.packing_ns += copy_ns;
        uint64_t done = now_ns();
        if (!ok) break;
        for (size_t i = 0; i < decision.count; ++i) {
            size_t job = head + i;
            results[job] = (result_t){release_at(job, streams, epoch, trace->period_ns, stagger),
                                     start, done, stages, decision.count, decision.backend, scores[i]};
        }
        head += decision.count;
    }
    if (ok) {
        const char *backends[] = {"scalar", "rvv", "ime"};
        puts("stream,window,backend,batch,scheduled_ns,start_ns,done_ns,queue_ns,packing_ns,inference_ns,scoring_ns,latency_ns,deadline_ns,miss,score,alert");
        for (size_t i = 0; i < count; ++i) {
            result_t *r = &results[i];
            uint64_t latency = r->done - r->ready;
            printf("%zu,%zu,%s,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                   ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%d,%.9g,%d\n",
                   i % streams, i / streams, backends[r->backend], r->batch,
                   r->ready - epoch, r->start - epoch, r->done - epoch, r->start - r->ready,
                   r->stages.packing_ns, r->stages.inference_ns, r->stages.scoring_ns,
                   latency, deadline, latency > deadline, r->score, r->score >= model->threshold);
        }
        ok = !ferror(stdout);
    }
    free(inputs);
    free(results);
    scratch_free(&scratch);
    return ok;
}


static int score_trace(const model_t *model, const trace_t *trace, backend_t backend)
{
    scratch_t scratch;
    if (!scratch_init(&scratch, model, 1)) return 0;
    puts("stream,window,score,alert");
    int ok = 1;
    for (size_t stream = 0; ok && stream < trace->streams; ++stream) {
        for (size_t i = 0; ok && i < trace->windows; ++i) {
            stages_t stages;
            float score;
            ok = detect_batch(model, &scratch, backend, get_window(trace, stream, i), 1, &score, &stages);
            if (ok) printf("%zu,%zu,%.9g,%d\n", stream, i, score, score >= model->threshold);
        }
    }
    scratch_free(&scratch);
    return ok && !ferror(stdout);
}

int main(int argc, char **argv)
{
    int is_calibration = argc == 7 && !strcmp(argv[1], "calibrate");
    int is_replay = argc == 11 && !strcmp(argv[1], "replay");
    int is_scoring = argc == 5 && !strcmp(argv[1], "score");
    if (!is_calibration && !is_replay && !is_scoring) {
        fputs("Usage: detector calibrate MODEL TRACE MODE BATCH REPS\n"
              "       detector replay MODEL TRACE MODE STREAMS DEADLINE_NS WAIT_NS MAX_BATCH COSTS aligned|staggered\n", stderr);
        return EXIT_FAILURE;
    }
    dispatch_mode_t mode;
    uint64_t streams, deadline, wait, max_batch, reps;
    if (!get_mode(argv[4], &mode) || (!is_scoring && !number(argv[5], 1, MAX_BATCH, &streams)) || (is_scoring && mode == DISPATCH)
        || (is_calibration && (mode == DISPATCH || !number(argv[6], 1, 100000, &reps)))
        || (is_replay && (!number(argv[6], 1, 10000000000ULL, &deadline)
            || !number(argv[7], 0, deadline, &wait) || !number(argv[8], 1, MAX_BATCH, &max_batch)
            || (strcmp(argv[10], "aligned") && strcmp(argv[10], "staggered"))))
        || !require_mode(mode)) return EXIT_FAILURE;

    model_t model = {0};
    trace_t trace = {0};
    service_t service = {0};
    int ok = model_load(&model, argv[2]) && trace_load(&trace, argv[3])
             && model.steps == trace.steps && (is_scoring || streams <= trace.streams);
    if (ok && is_scoring)
        ok = score_trace(&model, &trace, mode == IMMEDIATE_RVV ? RVV : mode == FIXED_IME ? IME : SCALAR);
    if (ok && is_calibration)
        ok = calibrate(&model, &trace, mode, (size_t)streams, (size_t)reps);
    if (ok && is_replay) {
        ok = mode != DISPATCH || read_service(argv[9], &service);
        if (ok) ok = run_replay(&model, &trace, mode, (size_t)streams, deadline, wait, (size_t)max_batch,
                                &service, !strcmp(argv[10], "staggered"));
    }
    if (!ok) fputs("Replay failed. Check input files, shapes and detector mode.\n", stderr);
    model_free(&model);
    trace_free(&trace);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
