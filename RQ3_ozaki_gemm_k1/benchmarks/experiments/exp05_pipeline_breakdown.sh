# exp05 - Pipeline Breakdown. Per-core time line (start and end of every stage
# call and of every INT8 product) of one Scheme II product, before and after
# the 2026-12 revision, in the same binary:
#   before  --stages rvv_v1 --stage-threads 1 --a-layout row
#           (the stage code, the serial stages and the per-product transpose
#           of the build before the revision)
#   after   --stages rvv (threaded stages on the worker cores, A residues
#           written transposed once per GEMM)
# Both give the same bits (exp00 gate). Each run also writes the usual stage
# times (clean/summary.csv), so the two can be compared with the protocol.
# The time line rows go to raw/<label>.timeline.csv (one row per stage call and
# per product, seconds from the start of the run).

exp_main() {
    case "$PROFILE" in host) pending "exp05 runs on k1, k3 and qemu (no hetero back-end on the host)"; return;; esac
    local n lv lname mod cfg ni nr sch mode flags
    local sizes="${BREAKDOWN_SIZES##*,}"          # the largest breakdown size
    for lv in $LEVELS; do
        lname=${lv%%:*}; mod=${lv#*:}
        for n in $sizes; do
            for cfg in $THROUGHPUT_CONFIGS; do
                ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2); sch=${cfg##*:}
                for mode in before after; do
                    if [ "$mode" = before ]; then flags="--stages rvv_v1 --stage-threads 1 --a-layout row"
                    else flags="--stages rvv"; fi
                    local label="e05_${mode}_${ni}i${nr}r_${sch}_${lname}_n$n"
                    run_timed "$label" "oz2h:$n:$mod:$ni:$nr" -- \
                        "$(hetero_env "$ni" "$nr") $(oz2_base "$CLASS_SPEED" "$n" "$mod") $(hetero_flags "$ni" "$nr" "$sch" | sed 's/--stages rvv//') $flags --timeline $EXP_DIR/raw/$label.timeline.csv"
                done
            done
        done
    done
}
