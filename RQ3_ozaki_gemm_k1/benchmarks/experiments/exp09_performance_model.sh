# exp09 - Performance Modeling and Throughput Comparison (analysis, on the PC).
# Fits the stage model of campaign_tools/perf_model.py to the measured
# stage medians of exp03 and exp06 of a board campaign and reports predicted
# against measured time per configuration.
# Usage on the PC: OZBENCH_BOARD_CAMPAIGN=<fetched board campaign> ./ozbench host run 9
NEEDS_GATE=0

exp_main() {
    if [ "$PROFILE" != host ]; then pending "exp09 is an analysis on the PC (./ozbench host run 9)"; return; fi
    [ "${OZBENCH_MODE:-run}" = estimate ] && { echo "e09_model|fixed:5|0|1" >> "$EST_FILE"; return; }
    [ -d "${OZBENCH_BOARD_CAMPAIGN:-}" ] || { pending "set OZBENCH_BOARD_CAMPAIGN to a board campaign folder copied to the PC"; return; }
    run_step e09_model "fixed:5" -- "python3 $APP_DIR/lib/model_fit.py '$KERNEL/campaign_tools' '$OZBENCH_BOARD_CAMPAIGN' '$EXP_DIR/clean'"
}
