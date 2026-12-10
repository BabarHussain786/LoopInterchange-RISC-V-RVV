# exp07 - Performance vs. Accuracy (analysis, on the PC). Joins the time of every
# method on a board (exp06 ours, exp01 OpenBLAS, exp08 OzBLAS) with its error.
# Our error comes from exp02 (bit-identical on the boards). Baseline errors:
# OpenBLAS uses the host native FP64/FP32 error as a stand-in (marked) until
# the reference-file step exists. OzBLAS error: the exp02 OzBLAS rows (same
# OzBLAS commit, exp02 inputs, MPFR reference; revision 2026-12-07).
# Usage on the PC: OZBENCH_BOARD_CAMPAIGN=<fetched board campaign> ./ozbench host run 7
NEEDS_GATE=0

exp_main() {
    if [ "$PROFILE" != host ]; then pending "exp07 is an analysis on the PC (./ozbench host run 7)"; return; fi
    [ "${OZBENCH_MODE:-run}" = estimate ] && { echo "e07_join|fixed:5|0|1" >> "$EST_FILE"; return; }
    [ -d "${OZBENCH_BOARD_CAMPAIGN:-}" ] || { pending "set OZBENCH_BOARD_CAMPAIGN to a board campaign folder copied to the PC"; return; }
    local acc; acc="$(current_campaign)/exp02_accuracy/raw"   # e02_accuracy_<class>.csv (revision 2026-12-07)
    ls "$acc"/e02_accuracy*.csv >/dev/null 2>&1 || { pending "run exp02 on the PC first"; return; }
    run_step e07_join "fixed:5" -- "python3 $APP_DIR/lib/join_accuracy.py '$OZBENCH_BOARD_CAMPAIGN' '$acc' '$EXP_DIR/clean/performance_vs_accuracy.csv'"
}
