# exp12 - Kernel sweep (revision 2026-12-07). Which INT8 kernels make Ozaki-II
# fastest on this board, measured in the full Ozaki-II run (packing, conversion,
# products, reconstruction), not kernel-only. The other experiments use the pair
# fixed in the settings (S6_RVV_KERNEL, S6_IME_KERNEL); this one builds the other
# pairs next to it (build/<b>/s6/<rvv>__<ime>/) and leaves that pair untouched.
#
# Candidates: SWEEP_RVV_KERNELS (all 36 RVV: 8x4 and 8x8, LMUL 1/8..2, unroll
# 1..8) and SWEEP_IME_KERNELS (the 8 IME kernels at LMUL 1, the only ones the
# build supports). An RVV candidate is paired with the configured IME kernel and
# timed with RVV workers only; an IME candidate with the configured RVV kernel
# and IME workers only. FP64 level (LEVEL_FP64_MODULI), class CLASS_SPEED.
#   1 build      the pair (the IME kernel gets the force-IME patch on the K3)
#   2 gate       oz2_gate with the candidate's engine = reference digests, and
#                test_s6 for the pair (INT8 products = INT64 reference; on the
#                boards "0 skipped", i.e. the IME instructions really ran)
#   3 screen     SWEEP_SCREEN_SIZE, 1 warm-up + 3 runs, every gated candidate
#   4 select     clean/screen_ranking.csv; the SWEEP_TOP fastest per engine
#   5 full       the selected ones with the timing protocol at SWEEP_SIZES
#   6 matched    8x4 LMUL 1 RVV vs IME at unroll 1, 2, 4, 8 (side result),
#                timing protocol at SWEEP_MATCHED_SIZE
#   7 final      the best RVV + the best IME together, and the configured pair,
#                in SWEEP_FINAL_CONFIGS at SWEEP_FINAL_SIZES (gated first)
# Settings that fail their gate are never timed (listed in clean/gate_failed.txt).

e12_make() {   # e12_make <rvv> <ime>
    local mv="CC=$CC S6_RVV_KERNEL=$1 S6_IME_KERNEL=$2"
    [ -n "${RVCC:-}" ] && mv="$mv RVCC=$RVCC"
    echo "bash $APP_DIR/patches/apply_patches.sh $KERNEL $FORCE_IME $2 && make -C $KERNEL -j$(nproc) $SWEEP_MAKE_TARGETS $mv"
}
e12_gate() {   # e12_gate <rvv> <ime> <engine rvv|ime|hetero>
    local d; d=$(bin_dir_pair "$1" "$2")
    local ref="$KERNEL/reference_digests/oz2_digest.txt" g t
    case "$3" in
        rvv) g="$RUN_PREFIX $d/oz2_gate --backend rvv --stages rvv $(cpu_flag "$TIMING_CPU_RVV")" ;;
        ime) g="$RUN_PREFIX $d/oz2_gate --backend ime --stages rvv $(cpu_flag "$TIMING_CPU_IME")" ;;
        hetero) g="$(hetero_env 2 2) $RUN_PREFIX $d/oz2_gate $(hetero_flags 2 2 dynamic)" ;;
    esac
    if [ "$PROFILE" = qemu ]; then
        [ "$3" = ime ] && g="$RUN_PREFIX $d/oz2_gate $(hetero_flags 2 0 dynamic)"   # IME as RVV under QEMU
        t="$RUN_PREFIX $d/test_s6 > \$O.s6; tail -2 \$O.s6; grep -q ' 0 failure(s)' \$O.s6"
    else
        t="taskset -c $TIMING_CPU_IME $d/test_s6 > \$O.s6; tail -2 \$O.s6; grep -q '0 failure(s), 0 skipped' \$O.s6"
    fi
    echo "O=$EXP_DIR/raw/gate_${1}__${2}_$3; $g > \$O.digest && cmp \$O.digest $ref && $t"
}
e12_time() {   # e12_time <rvv> <ime> <n> <cfg ni:nr:sch> [warmup reps out]  -> oz2_time command
    local d; d=$(bin_dir_pair "$1" "$2")
    local ni=${4%%:*} nr; nr=$(echo "$4" | cut -d: -f2); local sch=${4##*:}
    local w="${5:-{WARMUP\}}" r="${6:-{REPS\}}" o="${7:-{OUT\}}"
    echo "$(hetero_env "$ni" "$nr") $RUN_PREFIX $d/oz2_time --classes $CLASS_SPEED --sizes $3 --moduli $LEVEL_FP64_MODULI --seed $SEED --warmup $w --reps $r --out $o $(hetero_flags "$ni" "$nr" "$sch")"
}
e12_ok() { [ -f "$EXP_DIR/raw/e12_gate_${1}__${2}_$3.done" ]; }   # gate passed

exp_main() {
    case "$PROFILE" in host) pending "exp12 runs on qemu (smoke test), k1, k3"; return;; esac
    local R0="$S6_RVV_KERNEL" I0="$S6_IME_KERNEL" k n
    mkdir -p "$EXP_DIR/clean"
    # 1-3: build, gate, screen every candidate
    for k in $SWEEP_RVV_KERNELS; do
        run_step "e12_build_${k}__$I0" "fixed:60" -- "$(e12_make "$k" "$I0")"
        [ -f "$EXP_DIR/raw/e12_build_${k}__$I0.done" ] || [ "${OZBENCH_MODE:-run}" = estimate ] || continue
        run_step "e12_gate_${k}__${I0}_rvv" "fixed:30" -- "$(e12_gate "$k" "$I0" rvv)"
        e12_ok "$k" "$I0" rvv || [ "${OZBENCH_MODE:-run}" = estimate ] || { echo "$k (rvv)" >> "$EXP_DIR/clean/gate_failed.txt"; continue; }
        run_step "e12_screen_rvv_${k}" "oz2h:$SWEEP_SCREEN_SIZE:$LEVEL_FP64_MODULI:0:8:4" -- \
            "$(e12_time "$k" "$I0" "$SWEEP_SCREEN_SIZE" "$SWEEP_RVV_CFG" 1 3 "$EXP_DIR/raw/e12_screen_rvv_${k}.csv")"
    done
    for k in $SWEEP_IME_KERNELS; do
        run_step "e12_build_${R0}__$k" "fixed:60" -- "$(e12_make "$R0" "$k")"
        [ -f "$EXP_DIR/raw/e12_build_${R0}__$k.done" ] || [ "${OZBENCH_MODE:-run}" = estimate ] || continue
        run_step "e12_gate_${R0}__${k}_ime" "fixed:30" -- "$(e12_gate "$R0" "$k" ime)"
        e12_ok "$R0" "$k" ime || [ "${OZBENCH_MODE:-run}" = estimate ] || { echo "$k (ime)" >> "$EXP_DIR/clean/gate_failed.txt"; continue; }
        run_step "e12_screen_ime_${k}" "oz2h:$SWEEP_SCREEN_SIZE:$LEVEL_FP64_MODULI:8:0:4" -- \
            "$(e12_time "$R0" "$k" "$SWEEP_SCREEN_SIZE" "$SWEEP_IME_CFG" 1 3 "$EXP_DIR/raw/e12_screen_ime_${k}.csv")"
    done
    # 4: ranking from the screen runs (median of the 3 runs)
    local top_rvv top_ime
    if [ "${OZBENCH_MODE:-run}" = estimate ]; then
        top_rvv=$(echo $SWEEP_RVV_KERNELS | tr ' ' '\n' | head -"$SWEEP_TOP"); top_ime=$(echo $SWEEP_IME_KERNELS | tr ' ' '\n' | head -"$SWEEP_TOP")
    else
        python3 - "$EXP_DIR" "$SWEEP_TOP" <<'PY' | tee -a "$LOGFILE"
import csv, glob, os, statistics, sys
d, top = sys.argv[1], int(sys.argv[2])
rows = []
for f in sorted(glob.glob(d + "/raw/e12_screen_*_*.csv")):
    eng, kern = os.path.basename(f)[len("e12_screen_"):-4].split("_", 1)
    t = [float(r["t_total_s"]) for r in csv.DictReader(open(f)) if r["status"] == "ok" and r["t_total_s"]]
    if t:
        rows.append({"engine": eng, "kernel": kern, "runs": len(t), "median_s": statistics.median(t)})
rows.sort(key=lambda r: (r["engine"], r["median_s"]))
for e in ("rvv", "ime"):
    best = [r for r in rows if r["engine"] == e]
    for i, r in enumerate(best):
        r["rank"] = i + 1
        r["vs_best"] = r["median_s"] / best[0]["median_s"]
os.makedirs(d + "/clean", exist_ok=True)
with open(d + "/clean/screen_ranking.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["engine", "rank", "kernel", "runs", "median_s", "vs_best"]); w.writeheader(); w.writerows(rows)
for e in ("rvv", "ime"):
    sel = [r["kernel"] for r in rows if r["engine"] == e][:top]
    open(d + f"/clean/top_{e}.txt", "w").write("\n".join(sel) + "\n")
    print(f"screen {e}: " + ", ".join(f"{r['kernel']} {r['median_s']:.3f}s" for r in rows if r["engine"] == e and r["kernel"] in sel))
PY
        top_rvv=$(cat "$EXP_DIR/clean/top_rvv.txt" 2>/dev/null); top_ime=$(cat "$EXP_DIR/clean/top_ime.txt" 2>/dev/null)
    fi
    # 5: full protocol for the leaders
    for k in $top_rvv; do for n in ${SWEEP_SIZES//,/ }; do
        run_timed "e12_full_rvv_${k}_n$n" "oz2h:$n:$LEVEL_FP64_MODULI:0:8" -- "$(e12_time "$k" "$I0" "$n" "$SWEEP_RVV_CFG")"
    done; done
    for k in $top_ime; do for n in ${SWEEP_SIZES//,/ }; do
        run_timed "e12_full_ime_${k}_n$n" "oz2h:$n:$LEVEL_FP64_MODULI:8:0" -- "$(e12_time "$R0" "$k" "$n" "$SWEEP_IME_CFG")"
    done; done
    # 6: matched 8x4 LMUL 1 pairs (side result)
    local u
    for u in 1 2 4 8; do
        k=igemm_kernel_8x4_zvl256b_lmul1_unroll$u
        if e12_ok "$k" "$I0" rvv || [ "${OZBENCH_MODE:-run}" = estimate ]; then
            run_timed "e12_matched_rvv_u${u}_n$SWEEP_MATCHED_SIZE" "oz2h:$SWEEP_MATCHED_SIZE:$LEVEL_FP64_MODULI:0:8" -- \
                "$(e12_time "$k" "$I0" "$SWEEP_MATCHED_SIZE" "$SWEEP_RVV_CFG")"; fi
        k=ime_kernel_8x4_zvl256b_lmul1_unroll$u
        if e12_ok "$R0" "$k" ime || [ "${OZBENCH_MODE:-run}" = estimate ]; then
            run_timed "e12_matched_ime_u${u}_n$SWEEP_MATCHED_SIZE" "oz2h:$SWEEP_MATCHED_SIZE:$LEVEL_FP64_MODULI:8:0" -- \
                "$(e12_time "$R0" "$k" "$SWEEP_MATCHED_SIZE" "$SWEEP_IME_CFG")"; fi
    done
    # 7: best pair together, and the configured pair, in the engine mixes
    local br bi pair cfg ni nr
    br=$(echo "$top_rvv" | head -1); bi=$(echo "$top_ime" | head -1)
    [ -n "$br" ] && [ -n "$bi" ] || { log "exp12: no winner (screen failed?)"; return; }
    for pair in "$br:$bi:best" "$R0:$I0:configured"; do
        local r="${pair%%:*}" rest="${pair#*:}"; local i="${rest%%:*}" tag="${rest##*:}"
        [ "$tag" = best ] && [ "$r" = "$R0" ] && [ "$i" = "$I0" ] && continue   # winners = configured pair
        run_step "e12_build_${r}__$i" "fixed:60" -- "$(e12_make "$r" "$i")"
        run_step "e12_gate_${r}__${i}_hetero" "fixed:30" -- "$(e12_gate "$r" "$i" hetero)"
        e12_ok "$r" "$i" hetero || [ "${OZBENCH_MODE:-run}" = estimate ] || { echo "$r + $i (hetero)" >> "$EXP_DIR/clean/gate_failed.txt"; continue; }
        for cfg in $SWEEP_FINAL_CONFIGS; do
            ni=${cfg%%:*}; nr=$(echo "$cfg" | cut -d: -f2)
            for n in ${SWEEP_FINAL_SIZES//,/ }; do
                run_timed "e12_final_${tag}_${ni}i${nr}r_n$n" "oz2h:$n:$LEVEL_FP64_MODULI:$ni:$nr" -- "$(e12_time "$r" "$i" "$n" "$cfg")"
            done
        done
    done
    echo "best rvv: $br" > "$EXP_DIR/clean/winners.txt"; echo "best ime: $bi" >> "$EXP_DIR/clean/winners.txt"
}
