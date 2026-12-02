#include "detector.h"

decision_t choose_dispatch(dispatch_mode_t mode, size_t ready, size_t limit, uint64_t now,
                           uint64_t arrival, uint64_t deadline, uint64_t max_wait,
                           const service_t *cost)
{
    size_t n = ready < limit ? ready : limit;
    if (mode == IMMEDIATE_SCALAR) return (decision_t){1, SCALAR, now};
    if (mode == IMMEDIATE_RVV) return (decision_t){1, RVV, now};
    uint64_t age = now - arrival;
    if (mode == FIXED_IME) {
        if (n < limit && age < max_wait)
            return (decision_t){0, IME, arrival + max_wait};
        return (decision_t){n, IME, now};
    }

    /* IME is selected only at a measured batch size that improves on
       sequential immediate RVV and fits the oldest window's budget. */
    uint64_t remaining = age < deadline ? deadline - age : 0;
    for (size_t batch = n; batch > 1; --batch) {
        if (cost->ime[batch] && cost->ime[batch] <= remaining
                && cost->ime[batch] < cost->rvv[1] * batch)
            return (decision_t){batch, IME, now};
    }
    uint64_t wait = 0;
    for (size_t batch = n + 1; batch <= limit; ++batch) {
        uint64_t service = cost->ime[batch];
        if (service && service < remaining && service < cost->rvv[1] * batch) {
            uint64_t slack = remaining - service;
            if (slack > wait) wait = slack;
        }
    }
    if (age < max_wait && wait) {
        uint64_t cap = max_wait - age;
        if (wait > cap) wait = cap;
        return (decision_t){0, RVV, now + wait};
    }
    return (decision_t){1, RVV, now};
}
