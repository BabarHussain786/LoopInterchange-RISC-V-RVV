#!/usr/bin/env bash
# ===============================================================
# bench_full_2comp.sh — GEMM Loop Interchange Benchmark Script
# Uses perf stat for all measurements (time, cycles, instructions, IPC)
# Tests: IKJ, JIK, JKI, KIJ, KJI
# Compilers: GCC & Clang | Optimizations: O0→O3
# Modes: scalar/vectorized (via -march flags)
# Output: Single TXT file with all loop orders
# ===============================================================

set -euo pipefail

# -------------------- Configuration --------------------
SIZES=(256 512 1024 2048)
OPT_LEVELS=(O0 O1 O2 O3)
COMPILERS=(gcc clang)
LOOPS=(IKJ-step JIK-step JKI-step KIJ-step KJI-step)
REPS=${REPS:-2}
PIN=${PIN:-0}
DATE=$(date +%F_%H%M%S)
OUTDIR="bench_full_results_optcomp"
OUTFILE="$OUTDIR/Benchmark_All_Loops_${DATE}.txt"

mkdir -p "$OUTDIR"

# -------------------- Helper Function --------------------
run_perf() {
  local exe=$1 size=$2 compiler=$3 opt=$4 march_flag=$5

  local cflags="-${opt} ${march_flag} -mabi=lp64d -std=c11 -Wall -Wextra"

  # Build executable
  make clean >/dev/null 2>&1
  make $exe CC=$compiler CFLAGS="$cflags" >/dev/null 2>&1

  best_time=9999
  best_cycles=0
  best_instr=0
  best_ipc=0

  for r in $(seq 1 $REPS); do
    # Run perf stat with comma-separated output
    perf_out=$(perf stat -e cycles,instructions,task-clock -x, -- taskset -c $PIN ./$exe $size $size $size 2>&1)

    # Extract values
    cycles=$(echo "$perf_out" | grep ",cycles," | cut -d',' -f1 | tr -d ' ')
    instr=$(echo "$perf_out" | grep ",instructions," | cut -d',' -f1 | tr -d ' ')
    time_ms=$(echo "$perf_out" | grep ",task-clock," | cut -d',' -f1 | tr -d ' ')
    time_sec=$(echo "scale=6; $time_ms / 1000" | bc -l)

    # Fallback
    [[ "$cycles" == "" ]] && cycles=0
    [[ "$instr" == "" ]] && instr=0
    [[ "$time_sec" == "" ]] && time_sec=0

    # IPC
    [[ "$cycles" != "0" ]] && ipc=$(echo "scale=3; $instr / $cycles" | bc -l) || ipc=0

    # Keep best
    if (( $(echo "$time_sec < $best_time" | bc -l) )); then
      best_time=$time_sec
      best_cycles=$cycles
      best_instr=$instr
      best_ipc=$ipc
    fi
  done

  echo "$best_time,$best_cycles,$best_instr,$best_ipc"
}

# -------------------- Write Header --------------------
{
  echo "=================================================================================================================="
  echo "GEMM Benchmark Results for All Loop Orders ($DATE)"
  echo "=================================================================================================================="
  printf "%-10s %-6s %-4s %-6s %-12s %-14s %-12s %-10s %-12s %-14s %-12s %-10s %-8s\n" \
    "Exe" "Comp" "Opt" "N" "ScalarTime" "ScalarCycles" "ScalarInstr" "ScalarIPC" "VectorTime" "VectorCycles" "VectorInstr" "VectorIPC" "Speedup"
  echo "------------------------------------------------------------------------------------------------------------------"
} > "$OUTFILE"

# -------------------- Main Benchmark Loop --------------------
declare -A scalar_time

for exe in "${LOOPS[@]}"; do
  for compiler in "${COMPILERS[@]}"; do
    for opt in "${OPT_LEVELS[@]}"; do
      for size in "${SIZES[@]}"; do

        # ----- Scalar build -----
        scalar_metrics=$(run_perf "$exe" "$size" "$compiler" "$opt" "-march=rv64gc -fno-tree-vectorize -fno-unroll-loops")
        scalar_time_val=$(echo "$scalar_metrics" | cut -d',' -f1)
        scalar_cycles=$(echo "$scalar_metrics" | cut -d',' -f2)
        scalar_instr=$(echo "$scalar_metrics" | cut -d',' -f3)
        scalar_ipc=$(echo "$scalar_metrics" | cut -d',' -f4)

        # ----- Vectorized build -----
        vector_metrics=$(run_perf "$exe" "$size" "$compiler" "$opt" "-march=rv64gcv -ftree-vectorize -funroll-loops")
        vector_time_val=$(echo "$vector_metrics" | cut -d',' -f1)
        vector_cycles=$(echo "$vector_metrics" | cut -d',' -f2)
        vector_instr=$(echo "$vector_metrics" | cut -d',' -f3)
        vector_ipc=$(echo "$vector_metrics" | cut -d',' -f4)

        # ----- Speedup -----
        speedup=$(echo "scale=2; $scalar_time_val / $vector_time_val" | bc -l 2>/dev/null || echo "NA")

        # ----- Print & save -----
        printf "%-10s %-6s %-4s %-6s %-12s %-14s %-12s %-10s %-12s %-14s %-12s %-10s %-8s\n" \
          "$exe" "$compiler" "$opt" "$size" "$scalar_time_val" "$scalar_cycles" "$scalar_instr" "$scalar_ipc" \
          "$vector_time_val" "$vector_cycles" "$vector_instr" "$vector_ipc" "$speedup" | tee -a "$OUTFILE"

        echo "------------------------------------------------------------------------------------------------------------------" >> "$OUTFILE"

      done
    done
  done
done

echo "✅ All benchmark results saved in $OUTFILE"

