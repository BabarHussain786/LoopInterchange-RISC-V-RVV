---
title: "ozbench: Experiment Application Guide"
subtitle: "Heterogeneous Ozaki-II GEMM on SpacemiT K1 and K3"
date: "Version 1, 1 December 2026"
geometry: margin=2.2cm
fontsize: 10pt
---

# 1. What this application does

One command line tool, `ozbench`, builds the Ozaki-II GEMM code, checks that every result is exact, runs the
experiments of the paper with a fixed protocol, and stores every measurement with the machine
state. The same settings are used on every board, so all plots compare like with like.

| Item | Where |
|---|---|
| Our Ozaki-II code (never changed by the app) | `src/` |
| GEMM kernels reused from the RVV/IME GEMM study (unchanged copies) | `kernels/` |
| This application | `benchmarks/` |
| OpenBLAS and OzBLAS sources and build scripts | `third_party/` |
| Board results after copying back | `results/<board>/` |
| Figures (only after approval) | `figures/` |

The application builds in a copy (`~/research/ozaki_gemm/work/<board>/build_tree`, holding `src` and `kernels`; the kernel checksums are verified first). Two documented changes are applied to
that copy only (`patches/apply_patches.sh`):

| Change | Why |
|---|---|
| `OZ_IME_CPUS`, `OZ_RVV_CPUS` | choose the cores of each worker group (needed on K3, where any core can be an IME or RVV worker). Without them the K1 defaults stay |
| `OZ_FORCE_IME` (K3 only) | the K3 X100 cores execute IME (probe, 1 Dec 2026) but have no `cpu-ai` marker; the RQ2 IME kernel otherwise refuses them |

# 2. The flow

```
PC: scripts/send_to_board.sh <ssh host>          copy src, kernels, benchmarks, third_party to the board
board: ./ozbench <board> build              copy, patch, build, record checksums
board: ./ozbench <board> gate               exp00: every result exact, else everything stops
board: ./ozbench <board> estimate all       dry run: settings and expected time
board: nohup ./ozbench <board> run all &    experiments, unattended, resumable
board: ./ozbench <board> status             progress
board: ./ozbench <board> pack               one .tar.gz of the campaign
PC: scripts/fetch_from_board.sh <host> <board> <file>   copy back into results
PC: ./ozbench host run 2                    accuracy (MPFR), once
PC: OZBENCH_BOARD_CAMPAIGN=<folder> ./ozbench host run 7    performance vs accuracy
PC: OZBENCH_BOARD_CAMPAIGN=<folder> ./ozbench host run 9    performance model
```

# 3. Setup once per machine

**PC (WSL).** Needs `gcc`, `make`, `python3` with `numpy`, and MPFR/GMP for exp02:

```
sudo apt install build-essential libmpfr-dev libgmp-dev python3-numpy
```

**K3 (cloud, no sudo).** OpenBLAS is in `~/research/libraries/openblas` and OzBLAS in `~/research/libraries/ozblas` (older location `~/opt/openblas`, `~/rq3_k3/ozblas` is used if the new one is missing).

**K1.** Build OpenBLAS 0.3.34 once from the archive in `third_party/` (about 30 to 60 minutes):

```
cd ~/ozbench_app && bash third_party/openblas/build_openblas.sh $HOME/research/libraries/openblas
```

OzBLAS is built by exp08 itself (`third_party/ozblas/build_ozblas.sh`, into `OZBLAS_DIR`).

**Copy to a board (run on the PC):**

```
R="/mnt/c/Users/HP 850 G7/Music/High Performance and Edge computing RISC V"
cd "$R/RQ3 - Higher-Precision GEMM (Ozaki Schemes)/benchmarks"
bash scripts/send_to_board.sh k3
```

Then on the board:

```
mkdir -p ~/ozbench_app && tar xzf ~/ozbench_app.tgz -C ~/ozbench_app && cd ~/ozbench_app/benchmarks
./ozbench k3 build && ./ozbench k3 gate
```

# 4. Commands

| Command | Does |
|---|---|
| `./ozbench <board> build` | copy, patch, build; writes `build_id` (checksum of all sources and build settings) |
| `./ozbench <board> gate` | exp00; must pass before any timing; a new build needs a new gate |
| `./ozbench <board> estimate <exp or all>` | lists every setting and the expected time |
| `./ozbench <board> run <exp or all>` | runs; finished settings are skipped, so a stopped run can simply be started again |
| `./ozbench <board> summarize <exp or all>` | rebuilds `clean/summary.csv` from the raw files |
| `./ozbench <board> status` | settings done, failed and pending per experiment |
| `./ozbench <board> new-campaign` | starts a new campaign folder (old campaigns are kept) |
| `./ozbench <board> pack` | `~/ozbench_<board>_<campaign>.tar.gz` and its checksum |

Boards: `k1`, `k3`, `host` (PC), `qemu` (flow test on the PC; timings under QEMU are not results).
An experiment can be given by number (`./ozbench k3 run 4`).

Unattended run that survives closing the terminal:

```
nohup ./ozbench k3 run all > ~/ozbench_run.log 2>&1 &
./ozbench k3 status
```

# 5. Experiments

| Exp | Title | Where | What is measured | Status |
|---|---|---|---|---|
| 00 | Correctness gate | all | bit-identical Scheme II results for every back-end and split; exact INT8 products | ready |
| 01 | Performance of IME and RVV GEMMs | K1, K3 | INT8 RVV and IME one core; groups alone and together; best RQ2 FP64/FP32 kernel; OpenBLAS | ready |
| 02 | Accuracy | PC | error vs MPFR, 5 input classes, 6 to 40 moduli, FP64 and double-double results, native FP64/FP32; OzBLAS (scheme I, FP64 and FP32 slices, fast 0/1) on the same inputs (`ACC_OZBLAS=1`, builds OpenBLAS + OzBLAS on the PC once, about 15 min); one job per class in parallel (`ACC_JOBS`, default all cores) | ready (2026-12-07) |
| 03 | Time Breakdown | K1, K3 | stage times per engine and for both together; class check | ready |
| 04 | Vector-Matrix Overlap | K1, K3 | static shares 0 to 1 and dynamic, per group size | ready |
| 05 | Pipeline Breakdown | K1, K3 | stage and per-product timeline (`--timeline`), before (`--stages rvv_v1 --stage-threads 1 --a-layout row`) and after (`--stages rvv`, threaded stages, transposed A) | ready (2026-12) |
| 06 | Throughput Performance | K1, K3 | GFLOPS vs size per accuracy level and configuration | ready |
| 07 | Performance vs. Accuracy | PC | time of every method joined with its error | ready (OpenBLAS error is a marked stand-in; OzBLAS error from the exp02 OzBLAS rows, 2026-12-07) |
| 08 | Performance Against Prior Implementations | K1, K3 | OzBLAS (FP64 and FP32 slices, normal and fast); double-double GEMM baseline `tools/dd_time.c` (QD arithmetic), 1 core and all cores | ready; MPLAPACK Rgemm_dd and the ten-GEMM cascade pending (no source / no reference yet) |
| 09 | Performance Modeling and Throughput Comparison | PC | stage model fitted to exp03 and exp06 | ready |
| 10 | Application-Level Integration | K3 (K1) | FP64 LU with partial pivoting (`tools/lu_time.c`, block `LU_NB` = 256) whose trailing update is our Ozaki-II GEMM (FP64 level) in the engine mixes `LU_CONFIGS`, against the same LU with an OpenBLAS dgemm update on all cores; panel, triangular solve and solve are the same plain FP64 code, so `t_update_s` is the fair comparison. Backward and forward error of A x = b. First a check: the LU factors of every engine mix must be the same bits as on the PC (`LU_REF_DIGEST`), else that mix is not timed. n = 1024, 2048, 4096; about 41 min on the K3 | ready (2026-12-07) |
| 11 | Beyond FP64 | K3 (K1) | Ozaki-II with a double-double result (`--dd`) at 20, 30, 40 moduli, engine mixes `HETERO_DD_CONFIGS`, n = 1024 to 4096; compare with the dd GEMM of exp08 | ready (2026-12-07) |
| 12 | Kernel sweep | K3 (K1) | all 36 RVV and 8 IME INT8 kernels inside the full Ozaki-II run (FP64 level): build each pair, gate (digest + `test_s6`), screen n = 1024 (3 runs), top 3 per engine with the full protocol at n = 1024, 2048, the 8x4 LMUL 1 pairs side by side (unroll 1 to 8), then the best RVV + best IME in the engine mixes `SWEEP_FINAL_CONFIGS` up to n = 4096. Output `clean/screen_ranking.csv`, `clean/winners.txt`; about 2.6 h on the K3 | ready (2026-12-07) |
| 13 | Ablation | K3 (K1) | where the speed-up of the new stage code comes from, n = 2048, FP64 level, `ABLATION_CONFIGS`: A old stages + row A, B old + transposed A, C new 1 thread + row, D new 1 thread + transposed, E new threads + row, F new threads + transposed (F = default). A to D use 1 stage thread (the old stage code is not thread-safe); about 8 min on the K3 | ready (2026-12-07) |

A pending experiment writes `PENDING.txt` with the reason and does nothing else.

## Revision 2026-12 (new options of oz2_time / oz2_gate)

| Option | Meaning | Default |
|---|---|---|
| `--stage-threads N` | threads for the O(n^2) stages (shifts, conversion, reduction, CRT) | hetero: all workers; else 1 |
| `--a-layout transposed\|row` | A residues written as A^T (no transpose per product) or row-major | transposed |
| `--stages rvv_v1` | the RVV stages before this revision (for exp05 "before") | - |
| `--timeline FILE` | one CSV row per stage and per INT8 product (exp05) | off |
| moduli 21..40 | more moduli; double-double output with `oz2_gemm_dd` / `oz2_accuracy --dd` | up to 40 |
| `oz2_time --dd` | time the double-double result (`oz2_gemm_dd`); CSV column `output` = dd; the digest covers both parts | off (fp64) |
| `oz2_accuracy --dd` | one `oz2_gemm_dd` call gives the FP64 row (its high part, bit-identical by test T11 for 2 to 40 moduli) and the dd row | off |

All of these give bit-identical results (gate exp00 checks each). Run the gate on **both K1 and K3** before any timing.
Compiler note: our sources are built with `-fno-optimize-sibling-calls` (GCC 14.2 RISC-V tail-call bug, see `src/Makefile`); RQ2 kernel flags are unchanged.

# 6. Protocol (fixed for every timing)

| Rule | Value (`settings/common.conf`) |
|---|---|
| Warm-up | 3 runs, not stored |
| Timed runs | at least 10 per setting |
| Reported value | median with its 95% confidence interval (rank method, SC'15 benchmarking rules) |
| More runs | if the interval is wider than 5% of the median and one run is shorter than 60 s: more batches, up to 30 runs |
| Accuracy levels | FP32 level 8 moduli, FP64 level 15 moduli. **Provisional**: after exp02, copy the class "all" values of `exp02_accuracy/clean/settings_selected.csv` into `settings/common.conf` |
| Input for timing | class uniform, seed 1 (exp03 checks once that time does not depend on the class) |
| Pinning | single-core runs on `TIMING_CPU_*`; groups on the cores of `settings/<board>.conf` |
| IME safety | on the boards `SPACEMIT_IME_FORCE_NATIVE=1`: an IME call never falls back to RVV silently |

# 7. Data kept

Each campaign: `~/research/ozaki_gemm/work/<board>/campaigns/<UTC time>_<board>/expNN_<name>/`

| Folder or file | Content |
|---|---|
| `raw/<setting>.bN.csv` | every timed run of batch N, one row per run, written immediately |
| `raw/<setting>.bN.cmd`, `.stdout`, `.meta.jsonl` | exact command, program output, program environment record |
| `raw/<setting>.done` | finished marker (resume) |
| `clean/summary.csv` | one row per setting: median, 95% interval, min, max, stage medians, GFLOPS, checksums, run counts, cores seen |
| `metadata/machine_before.txt`, `machine_after.txt` | date, kernel, compiler, cores, governor and frequency per core, temperatures, memory, load, ISA, perf access |
| `metadata/*.conf`, `build_id`, `build_sources.sha256` | the settings and the exact sources used |
| `log.txt`, `failed.txt` | full log; settings that failed |

Columns of the Scheme II rows (`oz2_time`): configuration (backend, stages, kernels, class, seed, m, n, k,
moduli, workers, share, schedule), times (`t_total_s`, `t_shift_s`, `t_convert_s`, `t_products_s`,
`t_layout_s`, `t_pack_s`, `t_kernel_s`, `t_execute_s`, `t_reduce_s`, `t_reconstruct_s`), busy time and
products per worker group, result checksum, status.

# 8. Checks built in

| Check | Effect |
|---|---|
| Gate (exp00) per build | timing experiments refuse to run until it passes |
| Checksum per run | `summary.csv` column `digests` must be 1; the summary also checks that the same input and number of moduli give identical checksums in every configuration and warns otherwise |
| INT8 spot check | `int8_time` compares 64 entries with exact INT64 dot products every run |
| BLAS spot check | `blas_time` checks 16 entries against the error bound of GEMM |
| Native kernels | RQ2 FP kernels that fail `s5_sweep --check` are excluded automatically |
| Status column | runs with a status other than `ok` are counted but never used in the median |

# 9. Problems

| Message | Meaning and fix |
|---|---|
| `the gate has not passed for this build` | run `./ozbench <board> gate`; read `exp00_gate/clean/gate_summary.txt` |
| `another run is in progress` | wait, or check `./ozbench <board> status` |
| `PENDING: OpenBLAS not found` | build OpenBLAS (section 3), then `build` again |
| a setting in `failed.txt` | see `raw/<setting>.bN.stdout`; start `run` again to retry only the missing settings |
| interval wider than 5% kept | long settings stay at 10 runs by design; noted in the summary |

# 10. Tested before delivery

Tested on 1 December 2026 on an x86-64 PC (profile `host`) and under QEMU with VLEN 256 (profile
`qemu`, cross-built): build, gate, estimate, exp01 to exp04, exp06 to exp09, resume, pack. The gate
passed in both. Not testable without the boards: native IME, OpenBLAS and OzBLAS runs; the K3
forced-IME build uses the same change that passed `test_s6` and `oz2_gate` on the K3 on 1 Dec 2026.

Revision 2026-12, tested on 3 December 2026 (x86-64 PC and QEMU, GCC 14.2): `make test` (host, incl. T10, T11),
`make test-rvv` (VLEN 128, 256, 512, 1024), `test_s6`, `test_s8`, 10 `oz2_gate` variants (threads, row/transposed
layout, `rvv_v1`, hetero static/dynamic/panel 7/1+3 workers) all equal to `reference_digests/oz2_digest.txt`; ozbench
`qemu` flow: build, gate, exp05 (before/after with timelines), exp08 (dd baseline, verify and timing). `dd_time` checked
against MPFR on the PC (n = 80, worst 2^-105.7 of sum|ab|). Still needs the boards: gate on K1 and K3, then timing.

Update 7 December 2026: exp11 (beyond FP64) added; exp02 extended to 40 moduli with the double-double result
and a "dd" level in `clean/settings_selected.csv` (bound of the dd GEMM baseline, 2 n 2^-104 sum|ab|).
Tested on the PC and under QEMU (build, gate, exp11): all pass, results bit-identical to the PC.
A new build ID means a new campaign: `new-campaign`, `build`, `gate`, then `run 11`.

Update 7 December 2026 (second): exp12 (kernel sweep), exp13 (ablation), OzBLAS accuracy rows in exp02
(`tools/ozblas_accuracy.cpp`), OzBLAS error in exp07 (it now reads the per-class exp02 files). Gate: two new
checks `g_hetero_v1_transposed` and `g_hetero_threads_row` (the ablation settings B and E). exp12 builds the other
kernel pairs next to the configured one (`build/<b>/s6/<rvv>__<ime>/`); the configured pair is unchanged.
Tested: host `make test` 0 failures; QEMU build, gate (incl. the 2 new checks), exp12 (5 kernels), exp13 (6 settings,
all the same digest); force-IME patch on all 8 IME kernels (twice, compiles); PC exp02 with OzBLAS (5 classes) and
exp07 joined with the 3 Dec K3 campaign; `estimate all` on k3, k1, qemu, host without errors.
On the K3: `new-campaign`, `build`, `gate`, then `run 12` and `run 13` (and `run 11` if not done).

Update 7 December 2026 (third): exp10 (FP64 LU with the Ozaki-II update) added: `tools/lu_time.c`, built by `build`
(with OpenBLAS where `OPENBLAS_DIR` has it). Tested: PC (check digest, LU timing), QEMU (both engine mixes give the
PC's LU bits `cbe517176175e0ff`, timing runs, one digest per setting); OpenBLAS update checked on the PC (same error
class as the Ozaki-II and plain updates, about 1e-15 backward error). On the K3 after `build` and `gate`: `run 10`.
