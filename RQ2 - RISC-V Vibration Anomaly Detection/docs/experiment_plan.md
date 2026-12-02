# Experiment plan

The systems question is whether deadline-aware RVV/IME selection serves more concurrent vibration streams within a fixed alert deadline. Fix the model, test window identities and scheduling configuration before board timing.

| ID | Experiment | Where | Primary output |
| --- | --- | --- | --- |
| E1 | FP32 GRU and RMS on profile-disjoint Jinan data | PC | Recall by fault state and false alerts on healthy recordings |
| E2 | 28 ramp-down recordings as unseen operating conditions | PC | Detection measures reported separately |
| E3 | FP32 and INT8 at the original threshold and after INT8 recalibration | PC and K1 | Paired scores, changes in alert decisions and threshold sensitivity |
| E4 | Scalar, RVV, IME and dispatch correctness gate | K1 and K3 | Exact INT32 accumulators, reference score check and replay alert agreement |
| E5 | Single-stream latency for each execution mode | K1 and K3 | Latency distribution at one offered stream |
| E6 | Offered loads of 1, 4, 8, 16, 32 and 64 streams | K1 and K3 | p99 alert latency, misses and time breakdown |
| E7 | Deadline-aware dispatch, immediate RVV and fixed-batch IME | K1 and K3 | Highest tested load meeting the deadline policy |
| E8 | Separately trained Paderborn detector with held-out bearing IDs | PC and K1 | Detection summary on a second rig and board score agreement |

E4 runs before timing and supplies method validation. E5, E6 and E7 use the same timed replay rows.

## Figures and tables

| ID | Content | Evidence |
| --- | --- | --- |
| F1 | Input windows, queue, dispatch, GRU and alarm | System design |
| F2 | GRU and RMS alert fractions by fault state and healthy state | E1 and E2 |
| F3 | Paired FP32 and INT8 scores and changed alerts | E3 |
| F4 | K1 and K3 p99 latency by stream count with the deadline marked | E5–E7 |
| F5 | Mean queue, packing, inference and scoring costs | E6 |
| F6 | Highest passing tested stream count | E7 |
| T1 | Dataset splits, recordings and nominal healthy duration | Split manifests |
| T2 | Assigned cores, cache information and native IME1 confirmation | K1 and K3 campaigns |
| T3 | Detection summaries for Jinan and Paderborn | E1–E3 and E8 |

## Controls

- Allocate the 64 shared Jinan profiles to 40 training, 12 validation and 12 test profiles by type. Train and calibrate on healthy recordings. Keep ramp-down recordings together in an independent stress test.
- Alarm thresholds use held-out healthy validation data. The matched test has roughly six minutes of healthy data. Report healthy window counts and the measured duration alongside false-alert counts.
- Select an alert deadline and accepted miss fraction before timing. The initial setting is one release period and zero misses in every repeated run. Capacity is the highest passing offered load in the set under test. Report the upper tested bound when it still passes.
- Replay distinct held-out recordings as separate streams at the cadence determined by acquisition rate and hop. Use the same model, windows, release phase and settings on each board. Measure from window release to alert, including queueing and packing.
- Disable scalar autovectorization for the reference. RVV and IME use identical INT8 weights, activation scaling, accumulators and floating-point gates. A native IME check guards against fallback being counted as matrix performance.
- Jinan uses one test rig and acquisition sessions tied to gear health states. Paderborn with held-out physical bearings is a separate validation of the method. Report each dataset's own results and sensor configuration.
