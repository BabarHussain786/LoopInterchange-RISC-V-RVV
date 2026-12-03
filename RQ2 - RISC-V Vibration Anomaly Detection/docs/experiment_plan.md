# Experiment plan

The systems question is whether deadline-aware RVV/IME selection serves more concurrent vibration streams within a fixed alert deadline. Fix the model, test window identities and scheduling configuration before board timing.

The recommended plan contains 11 experiments, including the E4 correctness gate and the E11 analysis of existing campaign rows. E12 and E13 are optional.

| ID | Experiment | Where | Primary output |
| --- | --- | --- | --- |
| E1 | FP32 GRU and RMS on profile-disjoint Jinan data | PC | Recall by fault state and false alerts on healthy recordings |
| E2 | 28 ramp-down recordings as unseen operating conditions | PC | Detection measures reported separately |
| E3 | FP32 and INT8 at the original threshold and after INT8 recalibration | PC and K1 | Paired scores, changes in alert decisions and threshold sensitivity |
| E4 | Scalar, immediate RVV, fixed-batch RVV, fixed-batch IME and dispatch correctness gate | K1 and K3 | Exact INT32 accumulators, reference score check and replay alert agreement |
| E5 | Single-stream latency for each execution mode | K1 and K3 | Latency distribution at one offered stream |
| E6 | Offered loads of 1, 4, 8, 16, 32 and 64 streams for the vector and matrix modes | K1 and K3 | p99 alert latency, misses and time breakdown |
| E7 | Deadline-aware dispatch, immediate RVV, fixed-batch RVV and fixed-batch IME | K1 and K3 | Highest tested load meeting the deadline policy |
| E8 | Separately trained Paderborn detector with held-out bearing IDs | PC and K1 | Detection summary on a second rig and board score agreement |
| E9 | GRU training and window-length ablation | PC | Validation detection quality and the settings selected for the final model |
| E10 | Alert persistence and false alarms per hour | PC | Fault recording detection, false alarm events per healthy hour and time to first alarm |
| E11 | Matrix and remaining detector time by mode and load | K1 and K3 | Attribution of end-to-end latency and RVV/IME differences |

E4 runs before timing and supplies method validation. E5, E6, E7 and E11 use the same timed replay rows.
Scalar C supplies a one-stream timing reference in E5 and remains the arithmetic and score reference in E4. Capacity is measured for the RVV, IME and dispatch modes.

## Detector and alarm studies

- **E9.** Keep the Jinan profile split and evaluation hop fixed. The pilot uses 8 epochs, up to 128 training windows per healthy recording and 64 recurrent steps. Proposed one-factor comparisons are 16 epochs, 512 training windows or 128 recurrent steps. Train and normalize using healthy training recordings. Use the validation study to score faulty validation recordings and calibrate only on healthy validation recordings. Compare against RMS at each window length. Keep the existing Jinan test numbers as pilot evidence and use the separately held-out Paderborn bearings to check the selected approach.
- **E10.** Compare an immediate flag with proposed persistence settings of three and five consecutive flags. For a persistence setting, emit one event when the required run of flags completes, rearm after a clear window and reset at recording boundaries. Select the threshold and persistence rule using validation only and compare both detectors at the same declared false-alarm budget. Report false alarm counts, healthy observation time, false alarms per hour, fault recording detection and time from the first eligible window to the first alarm. Jinan fault labels apply to whole recordings. The delay from fault onset requires onset annotations. Roughly six minutes of healthy matched test data gives limited evidence about rare alarms.
- **E11.** Compare time by stage at a common stream count and replay setting. Use the existing matrix counter and subtract it from inference time to obtain remaining inference. That remainder includes gates, dequantization and other inference work. The packing counter includes activation quantization and data movement. Idle wake-up delay is part of queue time. Separate timings for the gates or for quantization require additional counters. Report this breakdown with p99 latency and deadline misses.

With the architecture and model width fixed, the E9 comparison from 64 to 128 recurrent steps doubles recurrent work per window and increases the input duration from 51.2 to 102.4 ms. The 25.6 ms hop stays fixed. Freeze the selected window length and regenerate the trace before final board timing. Report input duration alongside latency measured after a window becomes ready.

The Jinan split has 12 healthy validation recordings with 360 seconds of nominal observation. At that exposure, each observed alarm changes the estimated rate by about 10 per hour. If no events are observed, the one-sided 95% Poisson upper bound is about 30 per hour. Report the measured exposure, event counts and rate for each pilot setting. Claims about rare alarms require more healthy data. Changing the rate unit to alarms per minute preserves the same statistical resolution.

## Optional measurements

| ID | Experiment | Condition |
| --- | --- | --- |
| E12 | Compare batch caps 8, 16 and 32 under a fixed release phase, then compare aligned and staggered releases at a fixed cap | Use the same cap and release settings for RVV and IME on both boards |
| E13 | Energy per processed window on K1 and K3 | Use a validated power measurement on each board and record the measurement boundary, idle baseline and run duration |

## Figures and tables

| ID | Content | Evidence |
| --- | --- | --- |
| F1 | Input windows, queue, dispatch, GRU and alarm | System design |
| F2 | GRU and RMS detection by fault state and false alarm events on healthy recordings | E1, E2, E9 and E10 |
| F3 | Paired FP32 and INT8 scores and changed alerts | E3 |
| F4 | K1 and K3 p99 latency by stream count with the deadline marked | E5–E7 |
| F5 | Mean queue, packing, matrix, remaining inference and scoring time | E6 and E11 |
| F6 | Highest passing tested stream count | E7 |
| T1 | Dataset splits, recordings and nominal healthy duration | Split manifests |
| T2 | Assigned cores, cache information and native IME1 confirmation | K1 and K3 campaigns |
| T3 | Detection summaries, selected settings and false alarm rates for Jinan and Paderborn | E1–E3 and E8–E10 |

## Controls

- Allocate the 64 shared Jinan profiles to 40 training, 12 validation and 12 test profiles by type. Train and calibrate on healthy recordings. Keep ramp-down recordings together in an independent stress test.
- Alarm thresholds use healthy validation data. Report window flags and alarm events with their respective denominators. Include any delay introduced by persistence when reporting time to alarm.
- Select an alert deadline and accepted miss fraction before timing. The initial setting is one release period and zero misses in every repeated run. Capacity is the highest passing offered load in the set under test. Report the upper tested bound when it still passes.
- Replay distinct held-out recordings as separate streams at the cadence determined by acquisition rate and hop. Use the same model, windows, release phase and settings on each board. Measure from window release to alert, including queueing and packing.
- Use the full common trace duration for the main timing results. Record the number of timed windows used to estimate p99. Include OS wake-up delay in release-to-alert latency and report idle wake-up separately as a component of queue time.
- Disable scalar autovectorization for the reference. RVV and IME use identical INT8 weights, activation scaling, accumulators and floating-point gates. Use the detector-specific kernels and record matrix time within inference. Pack fixed IME weights at model load. A native IME check guards against fallback being counted as matrix performance.
- Give fixed-batch RVV and IME the same batch cap and waiting limit. Compare dispatch with both. Run any larger-cap sensitivity with the same cap on the two backends.
- Jinan uses one test rig and acquisition sessions tied to gear health states. Paderborn with held-out physical bearings is a separate validation of the method. Report each dataset's own results and sensor configuration.
