# exp00 - Correctness gate. Must pass before any timing experiment.
# Required: bit-identical Scheme II results (oz2_gate vs reference_digests) for
# every back-end used later, exact INT8 products (test_s6, int8_time).
# Recorded but not blocking: s5_sweep --check of the 64 native RQ2 kernels
# (kernels that fail are excluded from exp01 automatically).

gate_cmp() {   # gate_cmp <label> <oz2_gate arguments> -- compare with the host digests
    local label="$1"; shift
    run_step "$label" "fixed:30" -- "$RUN_PREFIX $(bin_dir_v)/oz2_gate $* > $EXP_DIR/raw/$label.digest && cmp $EXP_DIR/raw/$label.digest $KERNEL/reference_digests/oz2_digest.txt"
}

exp_main() {
    local V; V=$(bin_dir_v)
    # a new build needs a new gate: earlier gate files are moved aside, never deleted
    if [ "${OZBENCH_MODE:-run}" = run ] && [ -f "$EXP_DIR/raw/build_id" ] && \
       [ "$(cat "$EXP_DIR/raw/build_id")" != "$(cat "$WORK/build_id")" ]; then
        mv "$EXP_DIR/raw" "$EXP_DIR/raw_build_$(cat "$EXP_DIR/raw/build_id")"; mkdir -p "$EXP_DIR/raw"
        mv "$EXP_DIR/failed.txt" "$EXP_DIR/raw_build_$(cat "$WORK/build_id")_failed_before.txt" 2>/dev/null
    fi
    [ "${OZBENCH_MODE:-run}" = run ] && cat "$WORK/build_id" > "$EXP_DIR/raw/build_id"
    case "$PROFILE" in
    host)
        run_step g_host_tests "fixed:60" -- "make -C $KERNEL test"
        run_step g_ref_scalar "fixed:10" -- "$KERNEL/build/host/oz2_gate --backend ref --stages scalar > $EXP_DIR/raw/g_ref_scalar.digest && cmp $EXP_DIR/raw/g_ref_scalar.digest $KERNEL/reference_digests/oz2_digest.txt"
        run_step g_inputs "fixed:5" -- "$KERNEL/build/host/gen_checksum > $EXP_DIR/raw/g_inputs.txt && cmp $EXP_DIR/raw/g_inputs.txt $KERNEL/reference_digests/gen_checksum.txt"
        REQUIRED="g_host_tests g_ref_scalar g_inputs" ;;
    qemu)
        gate_cmp g_ref_scalar --backend ref --stages scalar
        gate_cmp g_rvv_rvv --backend rvv --stages rvv
        gate_cmp g_hetero_dynamic $(hetero_flags 2 2 dynamic)
        gate_cmp g_hetero_static $(hetero_flags 2 2 0.5)
        # pipefail: the step fails when the test fails, not only when tail fails
        run_step g_test_s6 "fixed:30" -- "set -o pipefail; $RUN_PREFIX $V/test_s6 | tail -3"
        run_step g_test_s8 "fixed:30" -- "set -o pipefail; $RUN_PREFIX $V/test_s8 | tail -3"
        # revision 2026-12: threaded stages and both A layouts give the reference bits
        gate_cmp g_rvv_threads --backend rvv --stages rvv --stage-threads 3
        gate_cmp g_rvv_rowlayout --backend rvv --stages rvv --a-layout row
        gate_cmp g_hetero_rowlayout $(hetero_flags 2 2 dynamic) --a-layout row --stage-threads 1
        # revision 2026-12-07: the exp13 ablation settings B (v1 + transposed) and E (threads + row)
        gate_cmp g_hetero_v1_transposed $(hetero_flags 2 2 dynamic | sed 's/--stages rvv//') --stages rvv_v1 --stage-threads 1 --a-layout transposed
        gate_cmp g_hetero_threads_row $(hetero_flags 2 2 dynamic) --a-layout row
        run_step g_int8_rvv "fixed:5" -- "$RUN_PREFIX $WORK/tools/int8_time --backend rvv --sizes 32,61 --warmup 0 --reps 1 --out $EXP_DIR/raw/g_int8_rvv.csv"
        REQUIRED="g_ref_scalar g_rvv_rvv g_hetero_dynamic g_hetero_static g_test_s6 g_test_s8 g_int8_rvv g_rvv_threads g_rvv_rowlayout g_hetero_rowlayout g_hetero_v1_transposed g_hetero_threads_row" ;;
    k1|k3)
        local ni=${SPLIT_GROUPS%%:*} rest=${SPLIT_GROUPS#*:}; local nr=${rest%% *}
        run_step g_test_k1 "fixed:120" -- "make -C $KERNEL test-k1 CC=$CC"
        gate_cmp g_ref_scalar --backend ref --stages scalar
        gate_cmp g_rvv_rvv --backend rvv --stages rvv --cpu "$TIMING_CPU_RVV"
        gate_cmp g_ime_rvv --backend ime --stages rvv --cpu "$TIMING_CPU_IME"
        run_step g_hetero_dynamic "fixed:30" -- "$(hetero_env "$ni" "$nr") $V/oz2_gate $(hetero_flags "$ni" "$nr" dynamic) > $EXP_DIR/raw/g_hetero_dynamic.digest && cmp $EXP_DIR/raw/g_hetero_dynamic.digest $KERNEL/reference_digests/oz2_digest.txt"
        run_step g_hetero_static "fixed:30" -- "$(hetero_env "$ni" "$nr") $V/oz2_gate $(hetero_flags "$ni" "$nr" 0.5) > $EXP_DIR/raw/g_hetero_static.digest && cmp $EXP_DIR/raw/g_hetero_static.digest $KERNEL/reference_digests/oz2_digest.txt"
        run_step g_test_s6 "fixed:60" -- "taskset -c $TIMING_CPU_IME $V/test_s6 > $EXP_DIR/raw/g_test_s6.txt; tail -3 $EXP_DIR/raw/g_test_s6.txt; grep -q '0 failure(s), 0 skipped' $EXP_DIR/raw/g_test_s6.txt"
        # revision 2026-12: threaded stages and both A layouts give the reference bits
        gate_cmp g_rvv_threads --backend rvv --stages rvv --stage-threads 4
        gate_cmp g_rvv_rowlayout --backend rvv --stages rvv --cpu "$TIMING_CPU_RVV" --a-layout row
        gate_cmp g_ime_rowlayout --backend ime --stages rvv --cpu "$TIMING_CPU_IME" --a-layout row
        run_step g_hetero_threads "fixed:30" -- "$(hetero_env "$ni" "$nr") $V/oz2_gate $(hetero_flags "$ni" "$nr" dynamic) --stage-threads 3 > $EXP_DIR/raw/g_hetero_threads.digest && cmp $EXP_DIR/raw/g_hetero_threads.digest $KERNEL/reference_digests/oz2_digest.txt"
        run_step g_hetero_rowlayout "fixed:30" -- "$(hetero_env "$ni" "$nr") $V/oz2_gate $(hetero_flags "$ni" "$nr" 0.5) --a-layout row --stage-threads 1 > $EXP_DIR/raw/g_hetero_rowlayout.digest && cmp $EXP_DIR/raw/g_hetero_rowlayout.digest $KERNEL/reference_digests/oz2_digest.txt"
        # revision 2026-12-07: the exp13 ablation settings B (v1 + transposed) and E (threads + row)
        run_step g_hetero_v1_transposed "fixed:30" -- "$(hetero_env "$ni" "$nr") $V/oz2_gate $(hetero_flags "$ni" "$nr" dynamic | sed 's/--stages rvv//') --stages rvv_v1 --stage-threads 1 --a-layout transposed > $EXP_DIR/raw/g_hetero_v1_transposed.digest && cmp $EXP_DIR/raw/g_hetero_v1_transposed.digest $KERNEL/reference_digests/oz2_digest.txt"
        run_step g_hetero_threads_row "fixed:30" -- "$(hetero_env "$ni" "$nr") $V/oz2_gate $(hetero_flags "$ni" "$nr" dynamic) --a-layout row > $EXP_DIR/raw/g_hetero_threads_row.digest && cmp $EXP_DIR/raw/g_hetero_threads_row.digest $KERNEL/reference_digests/oz2_digest.txt"
        run_step g_int8_rvv "fixed:10" -- "$WORK/tools/int8_time --backend rvv --cpu $TIMING_CPU_RVV --sizes 64,250 --warmup 0 --reps 1 --out $EXP_DIR/raw/g_int8_rvv.csv"
        run_step g_int8_ime "fixed:10" -- "$WORK/tools/int8_time --backend ime --cpu $TIMING_CPU_IME --sizes 64,250 --warmup 0 --reps 1 --out $EXP_DIR/raw/g_int8_ime.csv"
        run_step g_s5_check "fixed:600" -- "taskset -c $ALL_CPUS $KERNEL/build/k1/s5/s5_sweep --check --threads 8; true"
        REQUIRED="g_test_k1 g_ref_scalar g_rvv_rvv g_ime_rvv g_hetero_dynamic g_hetero_static g_test_s6 g_int8_rvv g_int8_ime g_rvv_threads g_rvv_rowlayout g_ime_rowlayout g_hetero_threads g_hetero_rowlayout g_hetero_v1_transposed g_hetero_threads_row" ;;
    esac
}

exp_analysis() {
    local s="$EXP_DIR/clean/gate_summary.txt" all=1
    {
        echo "gate for build $(cat "$WORK/build_id") on $PROFILE, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        for g in $REQUIRED; do
            if [ -f "$EXP_DIR/raw/$g.done" ]; then echo "PASS $g"; else echo "FAIL $g"; all=0; fi
        done
        if [ -f "$EXP_DIR/raw/g_s5_check.stdout" ]; then
            echo "s5 native kernels: $(grep -c '^PASS' "$EXP_DIR/raw/g_s5_check.stdout") pass, $(grep -c '^FAIL [a-z]*_kernel_' "$EXP_DIR/raw/g_s5_check.stdout") fail (not blocking; failing kernels are excluded)"
            grep '^FAIL [a-z]*_kernel_' "$EXP_DIR/raw/g_s5_check.stdout" | awk '{print "  excluded: " $2}'
        fi
    } > "$s"
    cat "$s" | tee -a "$LOGFILE"
    if [ "$all" = 1 ]; then cat "$WORK/build_id" > "$WORK/gate_passed"; log "GATE PASSED"
    else rm -f "$WORK/gate_passed"; log "GATE FAILED: timing experiments stay blocked (failed steps run again on the next gate call)"
    fi
}
