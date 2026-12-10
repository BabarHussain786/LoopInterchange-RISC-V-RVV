# exp01 - Performance of IME and RVV GEMMs (engine study).
#  a) INT8 GEMM of the RQ2 kernels used by Scheme II, one core: RVV and IME
#  b) INT8 groups alone and running together (interference), one process per core
#  c) native RQ2 RVV FP64/FP32 kernels: tuning pass at 512 (1 thread), then the
#     best FP64 and FP32 kernel at all sizes, 1 thread and all cores
#  d) OpenBLAS DGEMM and SGEMM, 1 thread and all cores (if OpenBLAS is built)

group_cmd() {   # group_cmd <group name> <rvv|ime> <cpu list> <sizes> -> one int8_time per core, in parallel
    local grp="$1" eng="$2" cpus="$3" sizes="$4" c cmd="" i=0
    for c in ${cpus//,/ }; do
        i=$((i + 1))
        cmd+="$RUN_PREFIX $WORK/tools/int8_time --backend $eng $(cpu_flag "$c") --sizes $sizes --warmup {WARMUP} --reps {REPS} --tag ${grp}_${eng}_w${i}_cpu$c --out {OUT}.${grp}_w$i.csv & "
    done
    echo "$cmd wait"
}

exp_main() {
    if [ "$PROFILE" = host ]; then pending "exp01 runs on k1, k3 (qemu for a flow test)"; return; fi
    local n
    # a) one core
    for n in ${SIZES//,/ }; do
        run_timed "e01a_int8_rvv_1c_n$n" "int8:rvv:$n:1" -- \
            "$RUN_PREFIX $WORK/tools/int8_time --backend rvv $(cpu_flag "$TIMING_CPU_RVV") --sizes $n --warmup {WARMUP} --reps {REPS} --out {OUT}"
        [ "$IME_AS_RVV" = 1 ] && continue
        run_timed "e01a_int8_ime_1c_n$n" "int8:ime:$n:1" -- \
            "$RUN_PREFIX $WORK/tools/int8_time --backend ime $(cpu_flag "$TIMING_CPU_IME") --sizes $n --warmup {WARMUP} --reps {REPS} --out {OUT}"
    done
    # b) groups alone and together (IME workers on the first cores, RVV on the rest)
    local ni=${SPLIT_GROUPS%%:*} rest=${SPLIT_GROUPS#*:}; local nr=${rest%% *}
    local envs ime_cpus rvv_cpus ie="ime"
    envs=$(hetero_env "$ni" "$nr"); ime_cpus=$(echo "$envs" | sed -n 's/.*OZ_IME_CPUS=\([^ ]*\).*/\1/p')
    rvv_cpus=$(echo "$envs" | sed -n 's/.*OZ_RVV_CPUS=\([^ ]*\).*/\1/p')
    if [ -z "$ime_cpus" ]; then   # QEMU: no pinning
        ime_cpus=$(yes -- -1 | head -n "$ni" | paste -sd,); rvv_cpus=$(yes -- -1 | head -n "$nr" | paste -sd,); fi
    [ "$IME_AS_RVV" = 1 ] && ie=rvv
    for n in ${SPLIT_SIZES//,/ }; do
        run_timed "e01b_group_ime_alone_n$n" "int8:$ie:$n:1" -- "$(group_cmd imegroup "$ie" "$ime_cpus" "$n")"
        run_timed "e01b_group_rvv_alone_n$n" "int8:rvv:$n:1" -- "$(group_cmd rvvgroup rvv "$rvv_cpus" "$n")"
        run_timed "e01b_groups_together_n$n" "int8:rvv:$n:1" -- "$(group_cmd imegroup "$ie" "$ime_cpus" "$n" | sed 's/ wait$//') $(group_cmd rvvgroup rvv "$rvv_cpus" "$n")"
    done
    # c) native RQ2 FP kernels (s5_sweep)
    local S5="$KERNEL/build/k1/s5/s5_sweep"; [ "$PROFILE" = qemu ] && S5="$KERNEL/build/rvv/s5/s5_sweep"
    if [ -x "$S5" ]; then
        local tune=512; [ "$PROFILE" = qemu ] && tune=32
        run_step e01c_tune "s5:$tune:1" -- "$RUN_PREFIX $S5 --time --sizes $tune --threads 1 --warmup 1 --reps 3 --out $EXP_DIR/raw/e01c_tune.csv"
        local p best
        for p in fp64 fp32; do
            best=$(best_s5 "$p") || continue
            local kern=${best%%|*} pack=${best#*|} bp=d; [ "$p" = fp32 ] && bp=s
            log "best $p kernel at $tune: $kern packing $pack"
            echo "$p $kern $pack" >> "$EXP_DIR/metadata/best_native_kernels.txt"
            run_timed "e01c_${p}_best_1t" "blas:$bp:$(echo "$SIZES" | tr , '\n' | tail -1):1" -- \
                "$RUN_PREFIX $(taskset_prefix "$TIMING_CPU_RVV") $S5 --time --prec $p --filter $kern --packing $pack --sizes $SIZES --threads 1 --warmup {WARMUP} --reps {REPS} --out {OUT}"
            [ "$ALL_CPUS" = -1 ] && continue
            run_timed "e01c_${p}_best_all" "blas:$bp:$(echo "$SIZES" | tr , '\n' | tail -1):8" -- \
                "$(taskset_prefix "$ALL_CPUS") $S5 --time --prec $p --filter $kern --packing $pack --sizes $SIZES --threads $(ncpus) --warmup {WARMUP} --reps {REPS} --out {OUT}"
        done
    fi
    # d) OpenBLAS
    if [ -x "$WORK/tools/blas_time" ]; then
        for p in d s; do
            for n in ${SIZES//,/ }; do
                run_timed "e01d_openblas_${p}gemm_1t_n$n" "blas:$p:$n:1" -- \
                    "OPENBLAS_NUM_THREADS=1 $(taskset_prefix "$TIMING_CPU_RVV") $WORK/tools/blas_time --prec $p --sizes $n --warmup {WARMUP} --reps {REPS} --out {OUT}"
                run_timed "e01d_openblas_${p}gemm_all_n$n" "blas:$p:$n:$(ncpus)" -- \
                    "OPENBLAS_NUM_THREADS=$(ncpus) $(taskset_prefix "$ALL_CPUS") $WORK/tools/blas_time --prec $p --sizes $n --warmup {WARMUP} --reps {REPS} --out {OUT}"
            done
        done
    elif [ "$PROFILE" != qemu ]; then
        log "OpenBLAS timing skipped: build OpenBLAS (GUIDE section 3) and run './ozbench $PROFILE build' again"
    fi
}

taskset_prefix() { [ "$1" = -1 ] && echo "" || echo "taskset -c $1"; }
ncpus() { [ "$ALL_CPUS" = -1 ] && echo 2 || echo "$ALL_CPUS" | tr , '\n' | wc -l; }

best_s5() {   # best_s5 <fp64|fp32> -> "kernel|packing" of the fastest kernel that passed the gate check
    [ "${OZBENCH_MODE:-run}" = estimate ] && { echo "best|both"; return 0; }
    python3 - "$EXP_DIR/raw/e01c_tune.csv" "$(current_campaign)/exp00_gate/raw/g_s5_check.stdout" "$1" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
excluded = set()
try:
    excluded = {l.split()[1] for l in open(sys.argv[2]) if l.startswith("FAIL ") and "_kernel_" in l}
except OSError:
    pass
g = {}
for r in rows:
    if r["precision"] != sys.argv[3] or r["status"] != "ok" or r["kernel"] in excluded:
        continue
    g.setdefault((r["kernel"], r["packing"]), []).append(float(r["t_total_s"]))
if not g:
    sys.exit(1)
k = min(g, key=lambda x: statistics.median(g[x]))
print(f"{k[0]}|{k[1]}")
PY
}
