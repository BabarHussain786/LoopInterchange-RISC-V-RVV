# exp04 - Vector-Matrix Overlap. Split of the INT8 products between the IME
# worker group and the RVV worker group: static shares SPLIT_SHARES (0 = RVV
# workers only, 1 = IME workers only) and the dynamic schedule, for every
# group size in SPLIT_GROUPS, plus the single-engine group references REF_GROUPS.

exp_main() {
    if [ "$PROFILE" = host ]; then pending "exp04 runs on k1, k3 (qemu for a flow test)"; return; fi
    local n lv lname mod g ni nr sh
    for n in ${SPLIT_SIZES//,/ }; do
        for lv in $LEVELS; do
            lname=${lv%%:*}; mod=${lv#*:}
            for g in $SPLIT_GROUPS; do
                ni=${g%%:*}; nr=${g#*:}
                for sh in $SPLIT_SHARES dynamic; do
                    run_timed "e04_${ni}i${nr}r_share${sh}_${lname}_n$n" "oz2h:$n:$mod:$ni:$nr" -- \
                        "$(hetero_env "$ni" "$nr") $(oz2_base "$CLASS_SPEED" "$n" "$mod") $(hetero_flags "$ni" "$nr" "$sh")"
                done
            done
            for g in $REF_GROUPS; do
                ni=${g%%:*}; nr=${g#*:}
                run_timed "e04_ref_${ni}i${nr}r_dynamic_${lname}_n$n" "oz2h:$n:$mod:$ni:$nr" -- \
                    "$(hetero_env "$ni" "$nr") $(oz2_base "$CLASS_SPEED" "$n" "$mod") $(hetero_flags "$ni" "$nr" dynamic)"
            done
        done
    done
}
