#!/bin/bash
# K1 runs for the K1-vs-K3 comparison of the Ozaki-II paper (added 2026-12-10).
# Run ON THE K1, from anywhere. Uses the ozbench application unchanged, with the
# profile settings/k1paper.conf (= k1.conf plus the paper sizes).
#
#   bash run_k1_paper.sh check     board checks, OpenBLAS, build, gate, time estimate; runs nothing else
#   nohup setsid bash run_k1_paper.sh run > ~/k1_paper_run/nohup.log 2>&1 &
#                                  everything: check steps, then exp01, exp06, exp03, exp04, exp11, exp08, pack
#   bash run_k1_paper.sh status    progress
#
# Resumable: starting "run" again skips every finished setting.
# Experiments (same protocol and input as the K3 campaign 20261207T124211Z_k3):
#   exp01 engines and OpenBLAS baseline (Fig. 4)    exp06 throughput 256-2048 (Fig. 4)
#   exp04 IME/RVV split, n = 2048 (Fig. 5)          exp11 double-double 20/30/40 moduli, n = 2048 (Fig. 6)
#   exp03 1 core vs all workers of one engine, n = 512 and 2048 (Fig. S1; added 2026-12-10)
#   exp08 OzBLAS and the double-double GEMM baseline with QD arithmetic (Figs. 4 and 6)
set -uo pipefail

APP="${OZBENCH_APP:-$HOME/ozbench_app/benchmarks}"
P="${K1P_PROFILE:-k1paper}"          # test only: another profile
OUT="$HOME/k1_paper_run"
LOG="$OUT/progress.log"
WORK="${OZBENCH_WORK:-$HOME/research/ozaki_gemm/work/${K1P_WORKNAME:-k1}}"
EXPS="1 6 3 4 11 8"
mkdir -p "$OUT"

say()  { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
stop() { say "STOPPED: $*"; exit 1; }
camp() { echo "$WORK/campaigns/$(cat "$WORK/current_campaign" 2>/dev/null)"; }

board_checks() {
    [ -x "$APP/ozbench" ] || stop "ozbench not found in $APP (unpack ozbench_app.tgz first, see README)"
    [ -f "$APP/settings/$P.conf" ] || stop "settings/$P.conf missing in $APP"
    [ "${OZBENCH_SKIP_BOARD_CHECKS:-0}" = 1 ] && { say "board checks skipped (test mode)"; return; }
    [ "$(uname -m)" = riscv64 ] || stop "this is not a RISC-V machine ($(uname -m)): run on the K1"
    [ "$(nproc)" -ge 8 ] || stop "8 cores expected, $(nproc) online"
    local c
    for c in 0 1 2 3; do
        [ -e "/sys/firmware/devicetree/base/cpus/cpu@$c/cpu-ai" ] || stop "no cpu-ai marker on cpu$c: not the K1 core layout (IME on 0-3)"
    done
    for c in 4 5 6 7; do
        [ -e "/sys/firmware/devicetree/base/cpus/cpu@$c/cpu-ai" ] && say "note: cpu$c also carries cpu-ai (k1.conf still uses it as an RVV core)"
    done
    local bad=""
    for c in /sys/devices/system/cpu/cpu[0-7]/cpufreq/scaling_governor; do
        [ -f "$c" ] && [ "$(cat "$c")" != performance ] && bad="$bad $(basename "$(dirname "$(dirname "$c")")")"
    done
    [ -z "$bad" ] || stop "governor is not 'performance' on:$bad. Set it, then start again:
  for g in /sys/devices/system/cpu/cpu[0-7]/cpufreq/scaling_governor; do echo performance | sudo tee \$g; done"
    local load; load=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$load" 'BEGIN{exit !(l > 1.0)}' && say "WARNING: load average $load (other programs running?)"
    local free_mb; free_mb=$(df -Pm "$HOME" | awk 'NR==2{print $4}')
    [ "$free_mb" -ge 3000 ] || stop "only ${free_mb} MB free in $HOME (3000 MB needed)"
    for t in gcc make python3 tar sha256sum taskset; do command -v "$t" >/dev/null || stop "$t not installed"; done
    say "board checks passed: $(uname -srm), $(nproc) cores, IME cores 0-3, governor performance, ${free_mb} MB free"
}

openblas() {
    local ob="$HOME/research/libraries/openblas"
    [ "${OZBENCH_SKIP_BOARD_CHECKS:-0}" = 1 ] && { say "OpenBLAS step skipped (test mode)"; return; }
    if [ -f "$ob/include/cblas.h" ]; then say "OpenBLAS present in $ob"; return; fi
    say "building OpenBLAS 0.3.34 into $ob (30-60 min)"
    bash "$APP/../third_party/openblas/build_openblas.sh" "$ob" >> "$OUT/openblas_build.log" 2>&1 \
        || stop "OpenBLAS build failed (see $OUT/openblas_build.log)"
    [ -f "$ob/include/cblas.h" ] || stop "OpenBLAS build ended without cblas.h"
    say "OpenBLAS built"
}

build_and_gate() {
    cd "$APP" || stop "cannot enter $APP"
    if [ ! -f "$OUT/campaign_started" ]; then
        ./ozbench "$P" new-campaign >> "$LOG" 2>&1 || stop "new-campaign failed"
        camp > "$OUT/campaign_started"
        say "new campaign $(camp)"
    else
        [ "$(camp)" = "$(cat "$OUT/campaign_started")" ] || stop "current K1 campaign is $(camp), this run started $(cat "$OUT/campaign_started")"
        say "resuming campaign $(camp)"
    fi
    if [ -s "$WORK/build_id" ] && [ -f "$OUT/build_done" ] && [ "$(cat "$OUT/build_done")" = "$(cat "$WORK/build_id")" ]; then
        say "build $(cat "$WORK/build_id") already done"
    else
        say "build (copy, patch, make)"
        ./ozbench "$P" build >> "$OUT/build.log" 2>&1 || stop "build failed (see $OUT/build.log and $WORK/build.log)"
        cat "$WORK/build_id" > "$OUT/build_done"
        say "build done, id $(cat "$WORK/build_id")"
    fi
    for t in tools/int8_time tools/dd_time tools/blas_time tools/lu_time; do
        [ -x "$WORK/$t" ] || say "WARNING: $t was not built (see $WORK/build.log)"
    done
    [ "${OZBENCH_SKIP_BOARD_CHECKS:-0}" = 1 ] || [ -x "$WORK/tools/blas_time" ] || stop "blas_time missing: the OpenBLAS baseline of Fig. 4 would be lost"
    [ -x "$WORK/tools/dd_time" ] || stop "dd_time missing: the QD baseline of Fig. 6 would be lost"
    if [ -f "$WORK/gate_passed" ] && [ "$(cat "$WORK/gate_passed")" = "$(cat "$WORK/build_id")" ]; then
        say "gate already passed for this build"
    else
        say "gate (exp00): every result must equal the PC reference bits"
        ./ozbench "$P" gate >> "$OUT/gate.log" 2>&1
        cp "$(camp)/exp00_gate/clean/gate_summary.txt" "$OUT/" 2>/dev/null
        [ -f "$WORK/gate_passed" ] && [ "$(cat "$WORK/gate_passed")" = "$(cat "$WORK/build_id")" ] \
            || stop "GATE FAILED, nothing is timed. See $OUT/gate_summary.txt and $(camp)/exp00_gate/raw/*.stdout"
        say "GATE PASSED ($(grep -c '^PASS' "$OUT/gate_summary.txt") checks)"
    fi
}

estimate() {
    cd "$APP" || stop "cannot enter $APP"
    local e
    : > "$OUT/estimate.txt"
    for e in $EXPS; do ./ozbench "$P" estimate "$e" >> "$OUT/estimate.txt" 2>&1; done
    say "time estimate written to $OUT/estimate.txt:"
    grep -i -E '^== |total|hours|expected' "$OUT/estimate.txt" | tee -a "$LOG"
}

run_all() {
    cd "$APP" || stop "cannot enter $APP"
    local e d nf
    for e in $EXPS; do
        say "exp$(printf %02d "$e") start"
        ./ozbench "$P" run "$e" >> "$OUT/run.log" 2>&1
        d=$(ls -d "$(camp)"/exp"$(printf %02d "$e")"_* 2>/dev/null | head -1)
        [ -n "$d" ] || stop "exp$e left no folder (see $OUT/run.log)"
        cp "$APP/settings/$P.conf" "$d/metadata/" 2>/dev/null
        nf=$( [ -f "$d/failed.txt" ] && wc -l < "$d/failed.txt" || echo 0 )
        [ -f "$d/PENDING.txt" ] && say "exp$(printf %02d "$e") $(cat "$d/PENDING.txt")"
        say "exp$(printf %02d "$e") end: $(find "$d/raw" -name '*.done' | wc -l) settings done, $nf failed$( [ "$nf" -gt 0 ] && echo " (see $d/failed.txt)")"
    done
}

pack() {
    cd "$APP" || stop "cannot enter $APP"
    cp "$LOG" "$OUT/estimate.txt" "$OUT/gate_summary.txt" "$(camp)/" 2>/dev/null
    ./ozbench "$P" pack 2>&1 | tee -a "$LOG"
}

case "${1:-}" in
    check)  say "== check"; board_checks; openblas; build_and_gate; estimate
            say "CHECK DONE. Start the runs with: nohup setsid bash $0 run > $OUT/nohup.log 2>&1 &" ;;
    run)    say "== run"; board_checks; openblas; build_and_gate; estimate; run_all; pack
            say "ALL DONE" ;;
    status) tail -5 "$LOG" 2>/dev/null; cd "$APP" && ./ozbench "$P" status ;;
    *)      sed -n 2,16p "$0"; exit 1 ;;
esac
