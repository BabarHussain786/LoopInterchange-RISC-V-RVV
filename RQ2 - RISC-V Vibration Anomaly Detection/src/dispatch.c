#include "detector.h"

static uint64_t fastest(const service_t *cost, size_t count, backend_t *backend)
{
    uint64_t rvv = cost->rvv[count], ime = cost->ime[count];
    *backend = ime && (!rvv || ime < rvv) ? IME : RVV;
    return *backend == IME ? ime : rvv;
}

decision_t choose_dispatch(dispatch_mode_t mode, size_t ready, size_t limit, uint64_t now,
                           uint64_t arrival, uint64_t deadline, uint64_t max_wait,
                           const service_t *cost)
{
    size_t n = ready < limit ? ready : limit;
    if (mode == IMMEDIATE_SCALAR) return (decision_t){1, SCALAR, now};
    if (mode == IMMEDIATE_RVV) return (decision_t){1, RVV, now};
    uint64_t age = now - arrival;
    if (mode == FIXED_RVV || mode == FIXED_IME) {
        backend_t backend = mode == FIXED_RVV ? RVV : IME;
        if (n < limit && age < max_wait)
            return (decision_t){0, backend, arrival + max_wait};
        return (decision_t){n, backend, now};
    }

    /* Compare both backends at the same batch size. Serve the largest
       ready batch that fits the deadline of its oldest window. */
    uint64_t remaining = age < deadline ? deadline - age : 0;
    backend_t backend;
    uint64_t single = fastest(cost, 1, &backend);
    decision_t immediate = {1, backend, now};
    for (size_t batch = n; batch > 1; --batch) {
        uint64_t service = fastest(cost, batch, &backend);
        if (service && service <= remaining)
            return (decision_t){batch, backend, now};
    }
    if (!single || age >= max_wait || single >= remaining) return immediate;

    /* When only a single window can run now, wait for a larger batch
       only if its measured per-window cost improves. Preserve enough
       time for either that batch or the single-window fallback. */
    uint64_t wait = 0;
    for (size_t batch = n + 1; batch <= limit; ++batch) {
        uint64_t service = fastest(cost, batch, &backend);
        if (service && service < remaining && service < single * batch) {
            uint64_t slack = remaining - service;
            if (slack > wait) wait = slack;
        }
    }
    if (wait) {
        uint64_t cap = max_wait - age;
        if (cap > remaining - single) cap = remaining - single;
        if (wait > cap) wait = cap;
        return (decision_t){0, immediate.backend, now + wait};
    }
    return immediate;
}
