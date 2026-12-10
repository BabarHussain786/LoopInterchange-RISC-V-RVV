#!/bin/bash
# One CSV row per process run of an OzBLAS test program (each run reports the
# mean of OzBLAS's internal calls). Warm-up runs are discarded.
# Usage: ozblas_time.sh <OZBLAS_DIR> <dgemm|dsgemm> <n> <warmup> <reps> <out.csv> [fastmode 0|1]
set -uo pipefail
D="$1"; V="$2"; N="$3"; W="$4"; R="$5"; OUT="$6"; FAST="${7:-0}"
B="$D/testing/testing_ozblas_$V"
[ -x "$B" ] || { echo "missing $B"; exit 1; }
echo "library,variant,fastmode,threads,m,n,k,run,t_total_s,gflops,t_splitA_s,t_splitB_s,t_comp_s,t_sum_s,nsplitA,nsplitB,ngemms,status" > "$OUT"
for ((r = -W; r < R; r++)); do
    line=$("$B" --mode=p --mnk="$N" --fastmode="$FAST" 2>&1 | awk -v n="$N" '$1==n && $2==n && $3==n {print; exit}')
    [ "$r" -lt 0 ] && continue
    if [ -z "$line" ]; then
        echo "ozblas,$V,$FAST,${OMP_NUM_THREADS:-},$N,$N,$N,$r,,,,,,,,,,no_output" >> "$OUT"; continue; fi
    # columns: M N K Time GFlops GB/s itr tSpltA tSpltB tComp tSum tOther tTotal #sA #sB #GEMMs ...
    echo "$line" | awk -v v="$V" -v f="$FAST" -v t="${OMP_NUM_THREADS:-}" -v r="$r" \
        '{printf "ozblas,%s,%s,%s,%s,%s,%s,%d,%s,%s,%s,%s,%s,%s,%s,%s,%s,ok\n", v,f,t,$1,$2,$3,r,$4,$5,$8,$9,$10,$11,$14,$15,$16}' >> "$OUT"
done
