# exp13 - Ablation of the 2026-12 revision (revision 2026-12-07). exp05 measures
# the three changes together (3.46x at n = 2048, FP64 level, 8 IME). Here each
# change is switched on alone and in combination, in the same binary:
#   stage code   rvv_v1 (before) or rvv (division-free residues and CRT, 40 moduli)
#   threads      1, or the worker count (--stage-threads left to the default)
#   A layout     row (transpose per product) or transposed (A^T written once)
# rvv_v1 is the stage code of the build before the revision, which was written
# for one thread (its table set-up is not thread-safe), so it runs with 1 thread
# only. The six settings:
#   A  v1, 1 thread, row          (= exp05 before)
#   B  v1, 1 thread, transposed   (layout alone)
#   C  rvv, 1 thread, row         (stage code alone)
#   D  rvv, 1 thread, transposed  (stage code + layout)
#   E  rvv, threads, row          (stage code + threads)
#   F  rvv, threads, transposed   (= exp05 after)
# All give the same bits (gate). Configurations: ABLATION_CONFIGS, at the FP64
# level, n = ABLATION_SIZE.

exp_main() {
    case "$PROFILE" in host) pending "exp13 runs on k1, k3 and qemu (no hetero back-end on the host)"; return;; esac
    local n="${ABLATION_SIZE:-2048}" mod="$LEVEL_FP64_MODULI" cfg ni nr sch s flags
    for cfg in ${ABLATION_CONFIGS:-$THROUGHPUT_CONFIGS}; do
        ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2); sch=${cfg##*:}
        for s in "A:--stages rvv_v1 --stage-threads 1 --a-layout row" \
                 "B:--stages rvv_v1 --stage-threads 1 --a-layout transposed" \
                 "C:--stages rvv --stage-threads 1 --a-layout row" \
                 "D:--stages rvv --stage-threads 1 --a-layout transposed" \
                 "E:--stages rvv --a-layout row" \
                 "F:--stages rvv --a-layout transposed"; do
            flags="${s#*:}"
            run_timed "e13_${s%%:*}_${ni}i${nr}r_${sch}_fp64_n$n" "oz2h:$n:$mod:$ni:$nr" -- \
                "$(hetero_env "$ni" "$nr") $(oz2_base "$CLASS_SPEED" "$n" "$mod") $(hetero_flags "$ni" "$nr" "$sch" | sed 's/--stages rvv//') $flags"
        done
    done
}
