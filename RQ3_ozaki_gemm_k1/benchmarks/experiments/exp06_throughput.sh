# exp06 - Throughput Performance. Effective GFLOPS (2 m n k / time) against the
# matrix size, every accuracy level, for the configurations THROUGHPUT_CONFIGS
# (both engines, IME group only, RVV on all cores). Native baselines at the same
# sizes come from exp01 and exp08.

exp_main() {
    local n lv lname mod cfg ni nr sch
    for n in ${SIZES//,/ }; do
        for lv in $LEVELS; do
            lname=${lv%%:*}; mod=${lv#*:}
            if [ "$PROFILE" = host ]; then
                run_timed "e06_ref_1c_${lname}_n$n" "oz2:ref:$n:$mod:1" -- \
                    "$(oz2_base "$CLASS_SPEED" "$n" "$mod") --backend ref --stages scalar"
                continue
            fi
            for cfg in $THROUGHPUT_CONFIGS; do
                ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2); sch=${cfg##*:}
                run_timed "e06_${ni}i${nr}r_${sch}_${lname}_n$n" "oz2h:$n:$mod:$ni:$nr" -- \
                    "$(hetero_env "$ni" "$nr") $(oz2_base "$CLASS_SPEED" "$n" "$mod") $(hetero_flags "$ni" "$nr" "$sch")"
            done
        done
    done
}
