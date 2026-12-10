---
title: "K1 runs for the K1-vs-K3 comparison"
date: "10 December 2026"
geometry: margin=2.2cm
fontsize: 10pt
---

# What this is

The K3 paper experiments, repeated on the SpacemiT K1 with the same code, protocol and input
(uniform, seed 1, 15 moduli for FP64, 20/30/40 for double-double). Nothing in `ozbench`,
`src` or `kernels` is changed; only these files are added:

| File | Where it runs | Does |
|---|---|---|
| `benchmarks/settings/k1paper.conf` | K1 | `k1.conf` plus the paper sizes (exp04 and exp11 at n = 2048 only) |
| `benchmarks/k1_paper/run_k1_paper.sh` | K1 | board checks, OpenBLAS, build, gate, estimate, the six experiments, pack |
| `benchmarks/k1_paper/compare_digests.py` | PC | checks that every board result is bit-identical to the PC result (so the PC accuracy results hold on the board) |

| Exp | Paper use | K1 settings |
|---|---|---|
| exp01 | Fig. 4 OpenBLAS baseline, engine rates | sizes 256 to 2048 |
| exp06 | Fig. 4 throughput | 4 IME + 4 RVV, 4 IME, 8 RVV; 256 to 2048; FP32 and FP64 level |
| exp03 | Fig. S1 worker scaling (added 10 Dec) | 1 core (IME on core 0, RVV on core 4) vs 4 IME, 4 IME + 4 RVV and 8 RVV workers; n = 512 and 2048; input-class check at 1024 |
| exp04 | Fig. 5 work split | 4 IME + 4 RVV, 9 static shares and dynamic; references 4 IME, 8 RVV; n = 2048 |
| exp11 | Fig. 6 double-double | 20, 30, 40 moduli; 4 IME, 4 IME + 4 RVV, 8 RVV; n = 2048 |
| exp08 | Figs. 4 and 6 OzBLAS and double-double GEMM (QD arithmetic) baselines | 256 to 2048 |

The K1 has IME on cores 0-3 only, so its mixes are 4 IME, 4 IME + 4 RVV and 8 RVV (K3: up to 8 IME).

# Steps

**1. PC (WSL): copy the code to the K1** (`<k1>` = your ssh name of the K1)

```
R="/mnt/c/Users/HP 850 G7/Music/High Performance and Edge computing RISC V"
cd "$R/RQ3 - Higher-Precision GEMM (Ozaki Schemes)/benchmarks"
bash scripts/send_to_board.sh <k1>
```

**2. K1: unpack** (an older copy is kept, not deleted)

```
[ -d ~/ozbench_app ] && mv ~/ozbench_app ~/ozbench_app_before_$(date +%Y%m%d)
mkdir -p ~/ozbench_app && tar xzf ~/ozbench_app.tgz -C ~/ozbench_app
```

**3. K1: check** (board, OpenBLAS build if missing 30-60 min, build, gate, time estimate; no timing)

```
bash ~/ozbench_app/benchmarks/k1_paper/run_k1_paper.sh check
```

Expected last lines: `GATE PASSED (16 checks)`, the estimate per experiment, `CHECK DONE`.
If it stops, the line `STOPPED:` says why (for example the CPU governor; the command to fix it is printed).

**4. K1: run unattended**

```
nohup setsid bash ~/ozbench_app/benchmarks/k1_paper/run_k1_paper.sh run > ~/k1_paper_run/nohup.log 2>&1 &
bash ~/ozbench_app/benchmarks/k1_paper/run_k1_paper.sh status
```

One line per experiment goes to `~/k1_paper_run/progress.log`; the last line is `ALL DONE`, after the
packed file `~/ozbench_k1_<campaign>.tar.gz` and its checksum. Stopped runs resume where they were.
exp08 (OzBLAS) is the longest part and runs last.

**5. PC: bring the results back**

```
bash scripts/fetch_from_board.sh <k1> k1 ozbench_k1_<campaign>.tar.gz
```

**6. PC: accuracy on the boards = accuracy on the PC**

```
./ozbench host build
python3 k1_paper/compare_digests.py --oz2-time ~/research/ozaki_gemm/work/host/build_tree/src/build/host/oz2_time \
    --max-n 2048 --out ../results/k1/digest_check.csv ../results/k1/<campaign> ../results/k3/<K3 campaign>
```

Last line: `... identical to the PC, 0 different`. The double-double references at n = 2048 run long
on the PC (scalar code); `--output fp64` and `--output dd` check one part at a time.

# Checks built in

| Check | Effect |
|---|---|
| RISC-V, 8 cores, `cpu-ai` marker on cores 0-3 | stops on another machine |
| CPU governor `performance` on all cores | stops otherwise (fix command printed) |
| 3 GB free, tools present, load average | stops / warns |
| `blas_time`, `dd_time` built | stops (baselines of Figs. 4 and 6) |
| gate (16 checks, bits equal to the PC reference) | stops; nothing is timed |
| digest per run, failed settings per experiment | reported in `progress.log` |

# Tested (10 December 2026)

| Test | Result |
|---|---|
| `bash -n`, profile loads, `./ozbench k1paper estimate` for exp01/04/06/08/11 | ok (exp04: 24 settings, exp11: 9) |
| exp03 added 10 December: `bash -n`, `./ozbench k1paper estimate 3` | ok (21 settings, rough estimate 27 min); same run mechanism as the others, not re-run under QEMU |
| QEMU (VLEN 256) with a test copy of the profile: `check` | build ok, gate 12/12 PASS, estimate |
| QEMU: `run`, then `run` again | all five experiments, pack, `ALL DONE`; second run skipped every finished setting |
| `compare_digests.py` on the K3 campaign 20261207T124211Z_k3 | identical to the PC for every K3 run checked: FP64 n = 256 to 2048 at 8 moduli, n = 256 to 1024 at 15 moduli (all 5 input classes at 1024), double-double n = 1024 at 20, 30, 40 moduli |

Not testable without the K1: native IME, OpenBLAS, OzBLAS, the real times.
