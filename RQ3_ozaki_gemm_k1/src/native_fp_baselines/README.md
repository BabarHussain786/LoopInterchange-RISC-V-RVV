# native_fp_baselines

Re-tuned RVV FP64 and FP32 GEMM (tile, LMUL, unroll, packing), including the investigation of the FP64 vs FP32
anomaly (roadmap step R4). This is a re-tuning of the existing RQ2 kernels, not new kernel code.

## Files

| Path | Content |
|---|---|
| `../../kernels/...` | Unmodified copy of the RQ2 native kernels: FP32 8×4 (20 variants), FP32 8×8 (16), FP64 8×4 (12), FP64 8×8 (16), plus `openmp_kernel_dispatch.h` (RQ2's packing). |
| `kernels/<folder>/CHECKSUMS.sha256` | SHA-256 of every copied file. |
| `s5_gen_variants.py` | Generates `s5_variants.c` (the table of all 64 kernels) and `s5_kernel_sources.txt`. Both are committed. |
| `s5_pack.c` | RQ2's packing, compiled 4 times (FP32/FP64 × NR 4/8). Its final kernel call is suppressed, as in RQ2's `rvv_adapter.c`, so packing and kernel time are measured separately. |
| `s5_sweep.c` | Correctness check and timing sweep. |
| `s5.mk` | Build rules, included by `../Makefile`. The RQ2 units are compiled with RQ2's flags: `-O3 -std=c11 -march=rv64gcv_zvl256b`. |

The layout is the same as RQ2: A column-major, B row-major, C column-major, and the kernel computes `C += A·B`.
As in RQ2's OpenMP module, C is split into column strips of width `tile_n` (a multiple of 8). Each strip is packed
and multiplied by one thread, with a static schedule.

Packing is one of the tuning dimensions:

* `rq2`: every strip packs A and its part of B. This is RQ2's code.
* `once`: A is packed once and each strip packs only its part of B.

## Usage

```
s5_sweep --check [--prec fp32|fp64|all] [--filter TEXT] [--threads T]
s5_sweep --time  --sizes 256,512,1024 --threads 1 --packing both --warmup 2 --reps 7 \
                 --out runs.csv --meta environment.jsonl [--resume]
```

**`--check` tests every selected kernel** on 9 shapes (including all tile edge cases) × 3 strip widths ×
2 packings × 1 and T threads:

* **C1:** with integer inputs the result is exact, so it must equal the INT64 result bit for bit.
* **C2:** with random real inputs, |C − c| ≤ γ_{K+1}(u)·(|C0| + |A||B|), checked against a double-double
  reference. This is the worst-case bound for any summation order, with or without FMA.
* **C3:** both packings and every thread count give the same bits.

**`--time` timing:**

* writes one CSV row per timed run, immediately: total wall time, packing and kernel time summed over threads,
  and GFLOP/s;
* uses 2 warm-ups and 7 timed runs by default, as in roadmap stage P3;
* `--resume` appends to an existing file.

Every kernel runs in its own child process. A crashing kernel is therefore reported (`FAIL … crashed`, or a CSV
row with status `crashed`) and the sweep goes on.

## Results so far (QEMU 8.2, VLEN 256)

* All 64 kernels pass C1–C3 (`docs/verification/logs/qemu_s5_check_all_variants.txt`).
* **Finding (compiler):** with GCC 14.2 at `-O3` (RQ2's flag), 4 FP64 8×8 kernels crash:
  `dgemm_kernel_8x8_zvl256b_lmul2_unroll1`, `lmul4_unroll1`, `lmul8_unroll1` and `lmul8_unroll8`.
  * The crash is in the scalar edge path for a 2-column block with M mod 4 ≠ 0 (for example M = 1, N = 2).
  * The same sources work with GCC 13 `-O3`, Clang 18 `-O3`, GCC 14 `-O2`, and GCC 14
    `-O3 -fno-tree-loop-vectorize` (`docs/verification/logs/qemu_s5_gcc14_O3_finding.txt`).
  * QEMU cannot tell whether this is a GCC 14 miscompilation or a QEMU fault; a check on the K1 will tell.
  * For now the cross build compiles these kernels with GCC 13 (`RVKCC`). On the K1, run `--check` first as the
    gate, then `--time`.
* The timings under QEMU are only a dry run of the CSV path. Real timings come from the K1.

The native kernels use FMA (`vfmacc`). The native error lines in the accuracy figures come from S2 (FP64 and FP32
GEMM without FMA). Both are within the same γ bound.

On the K1:

```
make s5-k1
build/k1/s5/s5_sweep --check
build/k1/s5/s5_sweep --time --threads 1 --sizes 256,512,1024,2048 --out ...
```

The FP64 vs FP32 explanation is analysis of these measurements; it is not part of this code.
