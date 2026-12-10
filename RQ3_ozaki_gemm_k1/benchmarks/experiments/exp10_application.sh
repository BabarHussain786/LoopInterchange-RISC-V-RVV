# exp10 - Application-Level Integration (revision 2026-12-07): FP64 LU with partial
# pivoting (tools/lu_time.c) whose trailing update A22 -= L21 U12 is our Ozaki-II GEMM
# at the FP64 level, in the engine mixes LU_CONFIGS, against the same LU with an
# OpenBLAS dgemm update (all cores). Panel, triangular solve and the solve of A x = b
# are the same plain FP64 code for every method, so the methods differ only in the
# update (t_update_s). Errors of the solution: backward and forward error.
#   1 check: n = 256, block 64, 15 moduli; the LU factors of every engine mix must be
#     the same bits as on the PC (LU_REF_DIGEST), else nothing is timed
#   2 timing: LU_SIZES, block LU_NB, timing protocol
NEEDS_GATE=1

e10_taskset() { [ "$1" = -1 ] && echo "" || echo "taskset -c $1"; }
e10_ncpus() { [ "$ALL_CPUS" = -1 ] && echo 2 || echo "$ALL_CPUS" | tr , '\n' | wc -l; }

e10_digest_ok() {   # e10_digest_ok <csv>: every run gives LU_REF_DIGEST and status ok
    echo "d=\$(awk -F, 'NR>1{print \$23\" \"\$24}' $1 | sort -u); echo \"digest: \$d\"; [ \"\$d\" = \"$LU_REF_DIGEST ok\" ]"
}

exp_main() {
    local tool="$WORK/tools/lu_time" n cfg ni nr sch mod="$LEVEL_FP64_MODULI"
    if [ "${OZBENCH_MODE:-run}" != estimate ] && [ ! -x "$tool" ]; then
        pending "lu_time was not built (see build.log)"; return; fi
    local chk="--update oz2 --sizes 256 --nb 64 --moduli 15 --class uniform --seed 1 --warmup 0 --reps 1"
    if [ "$PROFILE" = host ]; then
        run_step e10_check "fixed:10" -- "$tool $chk --out $EXP_DIR/raw/e10_check.csv && $(e10_digest_ok "$EXP_DIR/raw/e10_check.csv")"
        for n in ${LU_SIZES//,/ }; do
            run_timed "e10_lu_oz2_ref_n$n" "lu:$n:$mod:0:1" -- \
                "$tool --update oz2 --sizes $n --nb $LU_NB --moduli $mod --class $CLASS_SPEED --seed $SEED --warmup {WARMUP} --reps {REPS} --out {OUT}"
            run_timed "e10_lu_loop_n$n" "lub:$n:1" -- \
                "$tool --update loop --sizes $n --nb $LU_NB --class $CLASS_SPEED --seed $SEED --warmup {WARMUP} --reps {REPS} --out {OUT}"
        done
        return
    fi
    local ok_cfgs=""
    for cfg in $LU_CONFIGS; do
        ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2); sch=${cfg##*:}
        local f="$EXP_DIR/raw/e10_check_${ni}i${nr}r_$sch.csv"
        run_step "e10_check_${ni}i${nr}r_$sch" "fixed:30" -- \
            "$(hetero_env "$ni" "$nr") $RUN_PREFIX $tool $chk --out $f $(hetero_flags "$ni" "$nr" "$sch") && $(e10_digest_ok "$f")"
        if [ -f "$EXP_DIR/raw/e10_check_${ni}i${nr}r_$sch.done" ] || [ "${OZBENCH_MODE:-run}" = estimate ]; then
            ok_cfgs="$ok_cfgs $cfg"
        else
            log "exp10: $cfg gives other LU bits than the PC: not timed"
            echo "$cfg" >> "$EXP_DIR/clean/check_failed.txt"
        fi
    done
    for n in ${LU_SIZES//,/ }; do
        for cfg in $ok_cfgs; do
            ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2); sch=${cfg##*:}
            run_timed "e10_lu_oz2_${ni}i${nr}r_${sch}_n$n" "lu:$n:$mod:$ni:$nr" -- \
                "$(hetero_env "$ni" "$nr") $RUN_PREFIX $tool --update oz2 --sizes $n --nb $LU_NB --moduli $mod --class $CLASS_SPEED --seed $SEED --warmup {WARMUP} --reps {REPS} --out {OUT} $(hetero_flags "$ni" "$nr" "$sch")"
        done
        if [ "${OZBENCH_MODE:-run}" = estimate ] || "$tool" --update blas --sizes 8 --nb 4 --warmup 0 --reps 1 >/dev/null 2>&1; then
            run_timed "e10_lu_blas_all_n$n" "lub:$n:$(e10_ncpus)" -- \
                "OPENBLAS_NUM_THREADS=$(e10_ncpus) $(e10_taskset "$ALL_CPUS") $tool --update blas --sizes $n --nb $LU_NB --class $CLASS_SPEED --seed $SEED --warmup {WARMUP} --reps {REPS} --out {OUT}"
        else
            log "exp10: lu_time has no OpenBLAS (OPENBLAS_DIR): OpenBLAS update skipped"
        fi
    done
}
