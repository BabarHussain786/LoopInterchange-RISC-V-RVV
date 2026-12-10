# exp11 - Beyond FP64 (revision 2026-12). Ozaki-II with a double-double result
# (oz2_time --dd, i.e. oz2_gemm_dd) at 20, 30 and 40 moduli, for the engine mixes
# of HETERO_DD_CONFIGS, against the double-double GEMM baseline of exp08
# (tools/dd_time.c, same sizes, all cores). Which of these moduli reach
# double-double accuracy comes from exp02 (PC, oz2_accuracy --dd).
# With 20-40 independent INT8 products there is more work to share between IME
# and RVV workers than at 15 (exp04/exp06), so the engine mix is measured again.

exp_main() {
    case "$PROFILE" in host) pending "exp11 runs on qemu (smoke test), k1, k3"; return;; esac
    local n mod cfg ni nr sch
    for n in ${DD_SIZES//,/ }; do
        for mod in ${DD_MODULI//,/ }; do
            for cfg in $HETERO_DD_CONFIGS; do
                ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2); sch=${cfg##*:}
                run_timed "e11_${ni}i${nr}r_${sch}_m${mod}_dd_n$n" "oz2h:$n:$mod:$ni:$nr" -- \
                    "$(hetero_env "$ni" "$nr") $(oz2_base "$CLASS_SPEED" "$n" "$mod") $(hetero_flags "$ni" "$nr" "$sch") --dd"
            done
        done
    done
}
