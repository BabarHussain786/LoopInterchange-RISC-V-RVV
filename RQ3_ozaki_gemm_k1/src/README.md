# Kernel code

Code suites from the roadmap (§2), built in the order R1–R11 (roadmap §3).
Compile all floating-point stages with the same FMA setting (for example `-ffp-contract=off`) on the
host and on the K1, so that the K1 results are bit-identical to the host reference.

## Status

| Step | Suites | State | Check (roadmap "done when") |
|---|---|---|---|
| R1 | S0, S1, S2 + `docs/plan/numerical_requirements.md` | done | native FP64 and FP32 errors on all five classes are within the expected bounds (`test_reference`) |
| R2 | S4 Scheme II in C | done | the error falls with the number of moduli; CRT exact against GMP; FP64 level from 14–15 moduli on easy inputs (`test_oz2`) |
| R3 | S4 cross-check | done | moduli, log2P constants, effective bits and shift formula equal GEMMul8's; φ = 0.5 needs 15 moduli, where the paper reports 14–15 (`test_oz2_crosscheck`) |
| R4 | S5 native baselines | code done, timing on the K1 | sweep over the 64 RQ2 FP32/FP64 kernels; all pass the exact and γ-bound checks under QEMU (`s5_sweep --check`) |
| R5 | S6 RQ2 INT8 kernels as back-ends | code done; IME on the K1 | all 36 RVV variants bit-exact against INT64, and Scheme II with them bit-identical to the host (`test_s6`, QEMU); IME needs the K1 |
| R6 | S7 RVV stages | done (QEMU) | bit-identical to the scalar stages at VLEN 128–1024 with GCC 13/14 and Clang 17/18 (`test_oz2_rvv`) |
| R7 | S9 `oz2_time` | code done, timing on the K1 | per-stage timing, row panels for memory, a digest of every result; dry run under QEMU |
| R8 | S3 Scheme I | not started | starts only after Scheme II is validated on the K1 (plan) |
| R9 | S8 heterogeneous driver | code done; IME on the K1 | bit-identical for every split and schedule (`test_s8`, IME workers simulated with RVV under QEMU) |
| R10 | S9 campaign runner and figures | done (dry run) | one command per machine; host and QEMU dry runs complete; figures 2–8 are drawn from the clean files |
| R11 | freeze and full campaigns | to do | host accuracy campaign now; performance campaign on the K1 |

The test record is in `docs/verification/logs/` and in `docs/verification/code_verification_report.pdf`. The earlier report
`docs/verification/verification_report_steps_r1_r6.pdf` is kept.

## Build and test

```
make            # host programs (build/host/); needs MPFR and GMP for the tests
make test       # R1, R2, R3 tests on the host
make test-rvv   # RISC-V cross build, run under QEMU: host = RISC-V bits; RVV stages (R6) at VLEN 128..1024
make digests    # writes reference_digests/ (host results for the K1 comparison; shipped)
make k1 && make test-k1      # on the K1 itself (no MPFR needed): R6 test and comparison with reference_digests/
rvv_conversion/mutation_check.sh   # shows test_oz2_rvv detects 11 deliberate errors
make test-s5-rvv test-s6-rvv test-s8-rvv      # QEMU: S5 check of all 64 kernels, S6, S8
make test-s6-rvv-all                          # QEMU: all 36 RQ2 RVV INT8 variants
make s9-k1                                    # on the K1: every program of the performance campaign
python3 campaign_tools/run_campaign.py --machine host | k1 ...   # campaigns (S9 README)
```

Variables: `CC` (host / K1 compiler), `RVCC` (cross compiler, default `riscv64-linux-gnu-gcc-14`),
`QEMU`, `VLENS`. RVV intrinsics v1.0 need GCC ≥ 13 or Clang ≥ 17 (tested: GCC 13.3, 14.2; Clang 17, 18).
Flags everywhere: `-std=c11 -O2 -fno-optimize-sibling-calls -ffp-contract=off -frounding-math -fopenmp`
(`-fno-optimize-sibling-calls`: GCC 14.2 RISC-V tail-call bug, see the Makefile; the RQ2 kernels keep their own flags).

## Layout

| Folder | Content |
|---|---|
| `harness/` | timer, pinning, environment record, CSV writer, JSON lines, aligned allocation |
| `input_generators/` | five input classes, fixed seeds, exact zeros, platform-independent RNG and log |
| `mpfr_reference/` | exact reference (MPFR), error metrics, native FP64/FP32 GEMM |
| `ozaki_scheme2/` | Scheme II in C (`src/`), tests R2/R3 (`tests/`) |
| `native_fp_baselines/` | sweep of the RQ2 native FP32/FP64 kernels (unmodified copy in `kernels/rvv_fp32_fp64_gemm/`) |
| `int8_backends/` | RQ2 RVV and IME INT8 kernels (unmodified copy) as Scheme II back-ends |
| `rvv_conversion/` | RVV versions of the Scheme II O(n²) stages and their test |
| `heterogeneous_split/` | products shared between IME and RVV workers (OpenMP) |
| `campaign_tools/` | gate, timing and accuracy programs; campaign runner; summaries; model; figures |
| `reference_digests/` | host checksums of the inputs and of 105 Scheme II results |
| `ozaki_scheme1/` | placeholder (R8, after the K1 validation of Scheme II) |

## Revision 2026-12

Faster O(n^2) stages (threads, no per-product transpose, division-free residues/CRT), exp05 timeline,
40 moduli and double-double output. Every result for 2-20 moduli is bit-identical to the frozen baseline
(`archive/baseline_2026-12-03/`): the first 105 lines of `reference_digests/oz2_digest.txt` are unchanged;
75 new lines cover 30/40 moduli and the double-double output. Details in the README of each folder.
