# exp02 - Accuracy. Scheme II error against the exact product (MPFR) for every
# input class, size, seed and number of moduli, with native FP64 and FP32 errors
# on the same inputs, and OzBLAS (scheme I, ACC_OZBLAS=1) on the same inputs. Runs on the PC: the boards give the same bits (exp00), so
# these errors hold for the boards too. Deterministic: no repetitions needed.
# Output clean/settings_selected.csv gives the moduli per accuracy level; copy
# the class "all" values into settings/common.conf (LEVEL_FP32_MODULI, LEVEL_FP64_MODULI).
NEEDS_GATE=1

exp_main() {
    if [ "$PROFILE" != host ]; then pending "exp02 runs on the PC (./ozbench host run 2)"; return; fi
    local classes="$ACC_CLASSES" nmod cls running=0
    [ "$classes" = all ] && classes="uniform,gaussian,outliers,cancellation,wide_exponent"
    nmod=$(echo "$ACC_MODULI" | tr , '\n' | wc -l)
    # one job per input class, ACC_JOBS at a time (revision 2026-12: 40 moduli and the
    # double-double result take several hours on one core); each class has its own file
    local jobs="${ACC_JOBS:-$(nproc 2>/dev/null || echo 1)}"
    for cls in ${classes//,/ }; do
        run_step "e02_accuracy_$cls" "acc:$ACC_SIZES:1:$ACC_SEEDS:$nmod" -- \
            "$KERNEL/build/host/oz2_accuracy --classes $cls --sizes $ACC_SIZES --seeds $ACC_SEEDS --moduli $ACC_MODULI $( [ "${ACC_DD:-0}" = 1 ] && echo --dd ) --out $EXP_DIR/raw/e02_accuracy_$cls.csv --meta $EXP_DIR/raw/e02_accuracy_$cls.meta.jsonl --resume" &
        running=$((running + 1))
        if [ "$running" -ge "$jobs" ]; then wait -n; running=$((running - 1)); fi
    done
    wait
    # OzBLAS (Ozaki scheme I) on the same inputs, reference and metrics (revision 2026-12-07):
    # OpenBLAS + OzBLAS built on the PC once (same OzBLAS commit and build changes as on the
    # boards), then tools/ozblas_accuracy.cpp. Rows ozblas_{dgemm,dsgemm}_fast{0,1}.
    [ "${ACC_OZBLAS:-0}" = 1 ] || return 0
    local T="$APP_DIR/../third_party" tool="$WORK/tools/ozblas_accuracy"
    run_step e02_ozblas_setup "fixed:1800" -- \
        "bash $T/openblas/build_openblas.sh '$ACC_OPENBLAS_DIR' && bash $T/ozblas/build_ozblas.sh '$ACC_OZBLAS_DIR' '$ACC_OPENBLAS_DIR'"
    run_step e02_ozblas_tool "fixed:60" -- \
        "mkdir -p $WORK/tools/ozb_obj && cd $KERNEL && for s in harness/harness.c input_generators/inputs.c mpfr_reference/mpfr_reference.c; do gcc -std=c11 -O2 -fno-optimize-sibling-calls -Iharness -Iinput_generators -Impfr_reference -c \$s -o $WORK/tools/ozb_obj/\$(basename \$s .c).o || exit 1; done && g++ -std=c++11 -O2 -Wall -fopenmp -DARM -DOpenBLAS -Iharness -Iinput_generators -Impfr_reference -I'$ACC_OZBLAS_DIR/include' $APP_DIR/tools/ozblas_accuracy.cpp $WORK/tools/ozb_obj/*.o -L'$ACC_OZBLAS_DIR/lib' -L'$ACC_OPENBLAS_DIR/lib' -lozblas -lopenblas -lmpfr -lgmp -lm -Wl,-rpath,'$ACC_OPENBLAS_DIR/lib' -o $tool"
    running=0
    for cls in ${classes//,/ }; do
        run_step "e02_accuracy_ozblas_$cls" "acc:$ACC_SIZES:1:$ACC_SEEDS:4" -- \
            "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $tool --classes $cls --sizes $ACC_SIZES --seeds $ACC_SEEDS --out $EXP_DIR/raw/e02_accuracy_ozblas_$cls.csv" &
        running=$((running + 1))
        if [ "$running" -ge "$jobs" ]; then wait -n; running=$((running - 1)); fi
    done
    wait
}

exp_analysis() {
    ls "$EXP_DIR"/raw/e02_accuracy*.csv >/dev/null 2>&1 || return 0
    python3 - "$KERNEL/campaign_tools" "$EXP_DIR" <<'PY' | tee -a "$LOGFILE"
import csv, glob, sys
sys.path.insert(0, sys.argv[1])
import summaries
rows = [r for f in sorted(glob.glob(sys.argv[2] + "/raw/e02_accuracy*.csv")) for r in csv.DictReader(open(f))]
n, s = summaries.accuracy_summary(rows, sys.argv[2] + "/clean")
print(f"accuracy summary: {n} rows; moduli per level: clean/settings_selected.csv ({s} rows)")
for r in csv.DictReader(open(sys.argv[2] + "/clean/settings_selected.csv")):
    if r["n"] == "all":
        print(f"  {r['class']:<14} {r['target']}: {r['moduli']} moduli {r['note']}")
PY
}
