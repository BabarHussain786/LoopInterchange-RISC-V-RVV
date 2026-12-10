# exp03 - Time Breakdown. Stage times (shift, convert, products with layout,
# pack and kernel, reduce, reconstruct) of Scheme II for each engine alone and
# for both together, at every accuracy level and the BREAKDOWN_SIZES.
# Also checks once that the time does not depend on the input class.

exp_main() {
    local n lv lname mod
    for n in ${BREAKDOWN_SIZES//,/ }; do
        for lv in $LEVELS; do
            lname=${lv%%:*}; mod=${lv#*:}
            if [ "$PROFILE" = host ]; then
                run_timed "e03_ref_1c_${lname}_n$n" "oz2:ref:$n:$mod:1" -- \
                    "$(oz2_base "$CLASS_SPEED" "$n" "$mod") --backend ref --stages scalar"
                continue
            fi
            run_timed "e03_rvv_1c_${lname}_n$n" "oz2:rvv:$n:$mod:1" -- \
                "$(oz2_base "$CLASS_SPEED" "$n" "$mod") --backend rvv --stages rvv $(cpu_flag "$TIMING_CPU_RVV")"
            if [ "$IME_AS_RVV" != 1 ]; then
                run_timed "e03_ime_1c_${lname}_n$n" "oz2:ime:$n:$mod:1" -- \
                    "$(oz2_base "$CLASS_SPEED" "$n" "$mod") --backend ime --stages rvv $(cpu_flag "$TIMING_CPU_IME")"
            fi
            local cfg ni nr sch
            for cfg in $THROUGHPUT_CONFIGS; do
                ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2); sch=${cfg##*:}
                run_timed "e03_hetero_${ni}i${nr}r_${sch}_${lname}_n$n" "oz2h:$n:$mod:$ni:$nr" -- \
                    "$(hetero_env "$ni" "$nr") $(oz2_base "$CLASS_SPEED" "$n" "$mod") $(hetero_flags "$ni" "$nr" "$sch")"
            done
        done
    done
    # class independence check (one engine, FP64 level, all five classes)
    local b=rvv st=rvv; [ "$PROFILE" = host ] && { b=ref; st=scalar; }
    run_timed "e03_classcheck_${b}_fp64_n$CLASS_CHECK_SIZE" "oz2:rvv:$CLASS_CHECK_SIZE:$LEVEL_FP64_MODULI:5" -- \
        "$(oz2_base all "$CLASS_CHECK_SIZE" "$LEVEL_FP64_MODULI") --backend $b --stages $st $(cpu_flag "$TIMING_CPU_RVV")"
}
