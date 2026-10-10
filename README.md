# Loop-Interchange and Manual RVV GEMM Benchmarks

This repository studies how loop ordering and vectorization strategy affect dense matrix multiplication on RISC-V systems with the Vector extension (RVV). It contains compiler-autovectorized kernels and manually vectorized RVV kernels, together with scripts for collecting timing and hardware-counter measurements.

## Scope

The benchmark suite compares:

- scalar or compiler-generated vector code;
- manual RVV implementations;
- loop orders and their memory-access behavior;
- compiler optimization levels from O0 through O3;
- matrix sizes from 256 to 2048 where supported by the scripts.

The goal is to isolate the performance effect of loop order and vectorization under a documented, repeatable configuration.

## Loop-order variants

| Variant | Loop order | Purpose |
|---|---|---|
| `IKJ-step` | i → k → j | Reuses an element of A while traversing B/C |
| `IJK-step` | i → j → k | Conventional reference ordering |
| `JIK-step` | j → i → k | Interchanged outer loops |
| `JKI-step` | j → k → i | Interchanged ordering with different reuse |
| `KIJ-step` | k → i → j | Reuses a row of B across output updates |
| `KJI-step` | k → j → i | Alternative k-first ordering |

All variants implement GEMM-style arithmetic; the actual vectorization depends on the selected source and compiler flags.

## Measurements

The scripts collect execution time and, where supported by the target, cycles, retired instructions, and IPC through `perf`. Results must be interpreted with the matrix size, compiler, optimization level, vector length, core affinity, and counter availability recorded alongside them.

## Tools

- GCC and/or Clang
- Make
- Linux `perf`
- Bash
- A RISC-V RVV board or a compatible simulator
- `awk`, `bc`, `xargs`, and `sed`

## Reproduction workflow

1. Select a benchmark directory and inspect its README or script header.
2. Record the compiler, flags, target ISA, matrix dimensions, and core affinity.
3. Build the selected kernel with its provided Makefile or build script.
4. Run the corresponding benchmark script.
5. Preserve raw output together with the summarized results.

The main automation scripts are under `Autovectorization/` and `ManualVectorization/`. Autovectorized outputs are written under `Autovectorization/bench_full_results_optcomp/`; manual-vectorization support files are under `ManualVectorization/Manual_Benchmarking/`. Use the script-provided paths and arguments rather than assuming that every target exposes the same executable name.

## Results and provenance

The repository stores benchmark outputs with the relevant script families. Comparisons should use matched configurations and repeated observations; a single fastest run is not a substitute for a reported mean and variability.

## Licensing

This is research code. Refer to any license or usage notice included in the repository before redistribution.
