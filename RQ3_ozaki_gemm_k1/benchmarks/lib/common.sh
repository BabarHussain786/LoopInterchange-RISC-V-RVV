# Shared functions of the Ozaki-II GEMM experiment application (sourced by ozbench and exp/*.sh).
# Nothing here changes src: every build happens in a copy under $WORK.

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() { echo "ozbench: ERROR: $*" >&2; exit 1; }
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOGFILE:-/dev/null}"; }

load_profile() {
    local p="$1"
    [ -f "$APP_DIR/settings/$p.conf" ] || die "unknown board profile '$p' (k1, k3, host, qemu)"
    # shellcheck disable=SC1090
    source "$APP_DIR/settings/common.conf"
    # shellcheck disable=SC1090
    source "$APP_DIR/settings/$p.conf"
    LEVELS="fp32:${LEVEL_FP32_MODULI} fp64:${LEVEL_FP64_MODULI}"
    SRC_DIR="${SRC_DIR:-$APP_DIR/../src}"            # our code (never changed)
    KERNELS_DIR="${KERNELS_DIR:-$APP_DIR/../kernels}" # RQ2 kernel copies (never changed)
    WORK="${OZBENCH_WORK:-$HOME/research/ozaki_gemm/work/$PROFILE}"
    KERNEL="$WORK/build_tree/src"                    # build copy; kernels in $WORK/build_tree/kernels
    S6_RVV_KERNEL="${S6_RVV_KERNEL:-igemm_kernel_8x4_zvl256b_lmulmf8_unroll2}"
    S6_IME_KERNEL="${S6_IME_KERNEL:-ime_kernel_8x4_zvl256b_lmul1_unroll1}"
    mkdir -p "$WORK"
    export OZ_FORCE_IME_ENABLED="$FORCE_IME"
    if [ "$FORCE_IME" = 1 ]; then export OZ_FORCE_IME=1; else unset OZ_FORCE_IME; fi
    # on the boards an IME call must never fall back silently to RVV
    case "$PROFILE" in k1|k3) export SPACEMIT_IME_FORCE_NATIVE=1;; esac
}

# ---- build identity: checksum of every source file used
build_id() {
    ( cd "$KERNEL/.." && find src kernels -type f \( -name '*.c' -o -name '*.h' -o -name '*.mk' -o -name Makefile \) \
        -not -path 'src/build/*' | LC_ALL=C sort | xargs sha256sum
      cd "$APP_DIR" && find tools patches -type f | LC_ALL=C sort | xargs sha256sum
      echo "$PROFILE $CC ${RVCC:-} $BUILD_TARGETS $S6_RVV_KERNEL $S6_IME_KERNEL FORCE_IME=$FORCE_IME" ) \
      | sha256sum | cut -c1-16
}

# ---- binaries of the current profile
bin_dir_v() {   # directory of oz2_time / oz2_gate / test_s6 / test_s8 (RISC-V builds)
    # the configured kernel pair explicitly: exp12 builds other pairs next to it
    # (revision 2026-12-07; before, the first oz2_time found was taken)
    local b=k1; [ "$PROFILE" = qemu ] && b=rvv
    local d="$KERNEL/build/$b/s6/${S6_RVV_KERNEL}__${S6_IME_KERNEL}"
    [ -x "$d/oz2_time" ] && echo "$d"
}
bin_dir_pair() {   # bin_dir_pair <rvv kernel> <ime kernel>
    local b=k1; [ "$PROFILE" = qemu ] && b=rvv
    echo "$KERNEL/build/$b/s6/${1}__${2}"
}
oz2_time_bin() {
    if [ "$PROFILE" = host ]; then echo "$KERNEL/build/host/oz2_time"; else echo "$(bin_dir_v)/oz2_time"; fi
}

# ---- campaign folders
current_campaign() {
    if [ ! -s "$WORK/current_campaign" ]; then
        echo "$(date -u +%Y%m%dT%H%M%SZ)_${PROFILE}" > "$WORK/current_campaign"
    fi
    echo "$WORK/campaigns/$(cat "$WORK/current_campaign")"
}
exp_dir() {   # exp_dir <exp name>  -> creates raw, clean, metadata
    local d; d="$(current_campaign)/$1"
    mkdir -p "$d/raw" "$d/clean" "$d/metadata"
    echo "$d"
}

# ---- machine snapshot (written before and after every experiment)
snapshot_machine() {   # snapshot_machine <file>
    {
        echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "profile: $PROFILE"
        echo "host: $(hostname)"
        echo "kernel: $(uname -srm)"
        echo "build_id: $(cat "$WORK/build_id" 2>/dev/null)"
        echo "compiler: $($CC --version 2>/dev/null | head -1)"
        echo "cpus_online: $(cat /sys/devices/system/cpu/online 2>/dev/null)"
        echo "cpus_allowed: $(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
        for c in /sys/devices/system/cpu/cpu[0-9]*; do
            [ -d "$c/cpufreq" ] || continue
            echo "$(basename "$c"): governor=$(cat "$c/cpufreq/scaling_governor" 2>/dev/null) cur_khz=$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"
        done
        for z in /sys/class/thermal/thermal_zone*; do
            [ -f "$z/temp" ] && echo "thermal_$(basename "$z"): $(cat "$z/type" 2>/dev/null) $(cat "$z/temp" 2>/dev/null)"
        done
        echo "mem: $(free -m 2>/dev/null | awk '/Mem:/{print "total_mb=" $2 " free_mb=" $4 " avail_mb=" $7}')"
        echo "load: $(cat /proc/loadavg)"
        echo "isa_cpu0: $(awk '/^isa/{print $3; exit}' /proc/cpuinfo 2>/dev/null)"
        echo "perf_user_access: $(cat /proc/sys/kernel/perf_user_access 2>/dev/null)"
        echo "env: OZ_FORCE_IME=${OZ_FORCE_IME:-} OMP_NUM_THREADS=${OMP_NUM_THREADS:-}"
    } > "$1"
}

# ---- one timed setting with the fixed repetition protocol
# run_timed <label> <estimate spec> -- <command with {WARMUP} {REPS} {OUT} {META}>
#   * warm-up runs are not stored; REPS_MIN timed runs go to raw/<label>.b1.csv
#   * if the 95% interval of the median is wider than CI_REL_MAX and one run is
#     shorter than LONG_RUN_S, more batches are run until REPS_MAX runs
#   * a setting with a finished marker is skipped (resume)
run_timed() {
    local label="$1" spec="$2"; shift 2; [ "$1" = "--" ] && shift
    local raw="$EXP_DIR/raw" cmd="$*"
    if [ "${OZBENCH_MODE:-run}" = estimate ]; then
        echo "$label|$spec|$WARMUP|$REPS_MIN" >> "$EST_FILE"; return 0
    fi
    if [ -f "$raw/$label.done" ]; then log "skip (done): $label"; return 0; fi
    local batch=1 total=0 want=$REPS_MIN w=$WARMUP
    while :; do
        local out="$raw/$label.b$batch.csv" meta="$raw/$label.b$batch.meta.jsonl"
        local c="${cmd//\{WARMUP\}/$w}"; c="${c//\{REPS\}/$want}"; c="${c//\{OUT\}/$out}"; c="${c//\{META\}/$meta}"
        log "run $label batch $batch ($want runs): $c"
        echo "$c" > "$raw/$label.b$batch.cmd"
        rm -f "$out"
        if ! bash -c "$c" > "$raw/$label.b$batch.stdout" 2>&1; then
            log "FAILED: $label batch $batch (see raw/$label.b$batch.stdout)"
            echo "$label batch $batch" >> "$EXP_DIR/failed.txt"; return 0
        fi
        total=$((total + want))
        local more
        more=$(python3 "$APP_DIR/lib/stats.py" need "$raw" "$label" "$total" "$REPS_MAX" "$CI_REL_MAX" "$LONG_RUN_S") \
            || { log "stats check failed for $label"; more=0; }
        [ "$more" -gt 0 ] || break
        batch=$((batch + 1)); want=$more; w=1
        log "$label: interval too wide, $more more runs"
    done
    date -u +%Y-%m-%dT%H:%M:%SZ > "$raw/$label.done"
}

# ---- an untimed step (accuracy sweep, gate, analysis), resumable by marker
run_step() {   # run_step <label> <estimate spec> -- <command>
    local label="$1" spec="$2"; shift 2; [ "$1" = "--" ] && shift
    if [ "${OZBENCH_MODE:-run}" = estimate ]; then echo "$label|$spec|0|1" >> "$EST_FILE"; return 0; fi
    if [ -f "$EXP_DIR/raw/$label.done" ]; then log "skip (done): $label"; return 0; fi
    log "step $label: $*"
    echo "$*" > "$EXP_DIR/raw/$label.cmd"
    if bash -c "$*" > "$EXP_DIR/raw/$label.stdout" 2>&1; then
        date -u +%Y-%m-%dT%H:%M:%SZ > "$EXP_DIR/raw/$label.done"
    else
        log "FAILED: $label (see raw/$label.stdout)"; echo "$label" >> "$EXP_DIR/failed.txt"
    fi
}

# ---- helpers for the experiment scripts
oz2_base() {   # common oz2_time arguments for one configuration
    echo "$RUN_PREFIX $(oz2_time_bin) --classes $1 --sizes $2 --moduli $3 --seed $SEED --warmup {WARMUP} --reps {REPS} --out {OUT} --meta {META}"
}
hetero_env() {   # hetero_env <n_ime> <n_rvv>  -> env prefix with the CPU lists of the groups
    local ni="$1" nr="$2"
    if [ "$IME_AS_RVV" = 1 ] || [ "$ALL_CPUS" = -1 ]; then echo ""; return; fi
    local -a all; IFS=, read -r -a all <<< "$ALL_CPUS"
    # IME workers take the first cores of ALL_CPUS (K1: 0-3 are the IME cores),
    # RVV workers the following ones
    local ime rvv
    ime=$(IFS=,; echo "${all[*]:0:$ni}"); rvv=$(IFS=,; echo "${all[*]:$ni:$nr}")
    echo "OZ_IME_CPUS=$ime OZ_RVV_CPUS=$rvv"
}
hetero_flags() {   # hetero_flags <n_ime> <n_rvv> <share|dynamic>
    local f="--backend hetero --stages rvv --ime-workers $1 --rvv-workers $2"
    if [ "$3" = dynamic ]; then f="$f --dynamic"; else f="$f --ime-share $3"; fi
    [ "$IME_AS_RVV" = 1 ] && f="$f --ime-as-rvv"
    echo "$f"
}
cpu_flag() { [ "$1" = -1 ] && echo "" || echo "--cpu $1"; }
ime_backend() { [ "$IME_AS_RVV" = 1 ] && echo rvv || echo ime; }   # QEMU: IME runs as RVV
pending() {    # pending <what is missing>  -> recorded, exit code 3
    log "PENDING: $*"; echo "pending: $*" > "$EXP_DIR/PENDING.txt"
}
