#!/usr/bin/env bash
# ===============================================================
# Benchmark all manual RVV kernels from ../Manual/ and ../Manual2/
# Vector-only mode (-march=rv64gcv)
# ===============================================================

set -euo pipefail

# -------------------- Discover kernels from parent dirs --------------------
mapfile -t LOOPS < <(
  {
    ls ../Manual/*.c 2>/dev/null | xargs -r -n1 basename | sed 's/\.c$//'
    ls ../Manual2/*.c 2>/dev/null | xargs -r -n1 basename | sed 's/\.c$//'
  } | sort -u
)

if [ ${#LOOPS[@]} -eq 0 ]; then
  echo "❌ No .c files found in ../Manual/ or ../Manual2/" >&2
  exit 1
fi

# -------------------- Config --------------------
SIZES=(256 512 1024 2048)
OPT_LEVELS=(O0 O1 O2 O3)
COMPILERS=(gcc clang)
REPS=${REPS:-3}
PIN=${PIN:-0}

DATE=$(date +%F_%H%M%S)
OUTDIR="bench_all_manual_rvv_results"
OUTFILE="$OUTDIR/Benchmark_All_Manual_RVV_${DATE}.txt"
mkdir -p "$OUTDIR"

# -------------------- Run with perf --------------------
run_perf() {
  local exe=$1 size=$2 compiler=$3 opt=$4
  local cflags="-${opt} -march=rv64gcv -mabi=lp64d -std=c11 -Wall -Wextra"

  make clean >/dev/null 2>&1
  if ! make "$exe" CC="$compiler" CFLAGS="$cflags" >/dev/null 2>&1; then
    echo "BUILD_FAIL"
    return
  fi

  if [[ ! -x "./$exe" ]]; then
    echo "NO_BIN"
    return
  fi

  best_time=9999
  best_cycles=0 best_instr=0 best_ipc=0

  for r in $(seq 1 $REPS); do
    perf_out=$(perf stat -e cycles,instructions,task-clock -x, -- taskset -c $PIN ./$exe $size $size $size 2>&1)

    cycles=$(echo "$perf_out" | awk -F',' '/,cycles,/ {print $1; exit}' | tr -d ' ')
    instr=$(echo "$perf_out" | awk -F',' '/,instructions,/ {print $1; exit}' | tr -d ' ')
    time_ms=$(echo "$perf_out" | awk -F',' '/,task-clock,/ {print $1; exit}' | tr -d ' ')
    time_sec=$(echo "scale=6; $time_ms / 1000" | bc -l 2>/dev/null || echo 0)

    cycles=${cycles:-0}; instr=${instr:-0}; time_sec=${time_sec:-0}
    ipc=$(( $(echo "$cycles > 0" | bc -l) )) && ipc=$(echo "scale=3; $instr / $cycles" | bc -l) || ipc=0

    if (( $(echo "$time_sec < $best_time" | bc -l) )); then
      best_time=$time_sec; best_cycles=$cycles; best_instr=$instr; best_ipc=$ipc
    fi
  done

  echo "$best_time,$best_cycles,$best_instr,$best_ipc"
}

# -------------------- Header --------------------
{
  echo "========================================================================================================================"
  echo "RVV BENCHMARK: Kernels from ../Manual/ + ../Manual2/ — Vector Only"
  echo "Date: $DATE | Reps: $REPS | Sizes: ${SIZES[*]}"
  echo "========================================================================================================================"
  printf "%-22s %-6s %-4s %-6s %-12s %-14s %-12s %-10s\n" "Kernel" "Comp" "Opt" "N" "Time(s)" "Cycles" "Instr" "IPC"
  echo "------------------------------------------------------------------------------------------------------------------------"
} > "$OUTFILE"

# -------------------- Main loop --------------------
for exe in "${LOOPS[@]}"; do
  for compiler in "${COMPILERS[@]}"; do
    for opt in "${OPT_LEVELS[@]}"; do
      for size in "${SIZES[@]}"; do
        result=$(run_perf "$exe" "$size" "$compiler" "$opt")
        if [[ "$result" == "BUILD_FAIL" || "$result" == "NO_BIN" ]]; then
          printf "%-22s %-6s %-4s %-6s %-12s %-14s %-12s %-10s\n" "$exe" "$compiler" "$opt" "$size" "BUILD_FAIL" "—" "—" "—" | tee -a "$OUTFILE"
        else
          IFS=',' read -r t c i p <<< "$result"
          printf "%-22s %-6s %-4s %-6s %-12s %-14s %-12s %-10s\n" "$exe" "$compiler" "$opt" "$size" "$t" "$c" "$i" "$p" | tee -a "$OUTFILE"
        fi
      done
    done
  done
done

echo "✅ Done. Results: $OUTFILE"
