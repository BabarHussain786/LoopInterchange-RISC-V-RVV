# exp08 - Performance Against Prior Implementations.
# (a) OzBLAS (Ozaki scheme I on OpenBLAS; FP64 slices "dgemm" and FP32 slices
#     "dsgemm"; normal and fast mode), all cores. K1/K3 only.
# (b) double-double GEMM baseline (revision 2026-12): tools/dd_time.c, the QD
#     arithmetic (TwoProd + accurate dd addition), FP64 inputs, dd result,
#     OpenMP over rows; one core and all cores. Checked against MPFR on the
#     host (2026-12-03: worst 2^-105.7 relative to sum|ab|, n = 80); each
#     timed run checks 16 entries against binary128.
# OpenBLAS itself is measured in exp01 (not repeated here).
# Still pending: MPLAPACK Rgemm_dd itself (source not in third_party) and the
# "ten-GEMM cascade" (no definition or reference in the project yet).

dd_taskset() { [ "$1" = -1 ] && echo "" || echo "taskset -c $1"; }
dd_ncpus() { [ "$ALL_CPUS" = -1 ] && echo 2 || echo "$ALL_CPUS" | tr , '\n' | wc -l; }

exp_main() {
    case "$PROFILE" in host) pending "exp08 runs on qemu (dd smoke test), k1, k3"; return;; esac
    # (b) double-double baseline
    if [ -x "$WORK/tools/dd_time" ]; then
        local n t; t=$(dd_ncpus)
        run_step e08_dd_verify "fixed:60" -- "$RUN_PREFIX $WORK/tools/dd_time --verify 64 --threads $t"
        for n in ${SIZES//,/ }; do
            # one core up to n = 2048 (plain loops: about an hour per size above that)
            if [ "$n" -le 2048 ]; then
                run_timed "e08_ddgemm_1core_n$n" "dd:$n:1" -- \
                    "$RUN_PREFIX $(dd_taskset "$TIMING_CPU_RVV") $WORK/tools/dd_time --sizes $n --threads 1 --warmup {WARMUP} --reps {REPS} --out {OUT}"
            fi
            run_timed "e08_ddgemm_all_n$n" "dd:$n:$t" -- \
                "$RUN_PREFIX $(dd_taskset "$ALL_CPUS") $WORK/tools/dd_time --sizes $n --threads $t --warmup {WARMUP} --reps {REPS} --out {OUT}"
        done
    else
        log "dd_time not built: run './ozbench $PROFILE build' again"
    fi
    [ "$PROFILE" = qemu ] && { pending "OzBLAS part of exp08 runs on k1, k3"; return; }
    # (a) OzBLAS
    if [ -z "${OPENBLAS_DIR:-}" ] || [ ! -f "$OPENBLAS_DIR/include/cblas.h" ]; then
        pending "OpenBLAS not found in OPENBLAS_DIR (GUIDE section 3)"; return; fi
    run_step e08_ozblas_setup "fixed:600" -- "bash $APP_DIR/../third_party/ozblas/build_ozblas.sh '$OZBLAS_DIR' '$OPENBLAS_DIR'"
    local v f; t=$(echo "$ALL_CPUS" | tr , '\n' | wc -l)
    for n in ${SIZES//,/ }; do
        for v in dgemm dsgemm; do
            for f in 0 1; do
                run_timed "e08_ozblas_${v}_fast${f}_all_n$n" "ozb:d:$n:$t" -- \
                    "OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t LD_LIBRARY_PATH=$OPENBLAS_DIR/lib taskset -c $ALL_CPUS bash $APP_DIR/tools/ozblas_time.sh '$OZBLAS_DIR' $v $n {WARMUP} {REPS} {OUT} $f"
            done
        done
    done
    pending "MPLAPACK Rgemm_dd itself and the ten-GEMM cascade: need a source/reference (see GUIDE)"
}
