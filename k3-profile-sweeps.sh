#!/usr/bin/env bash
# Llama-3.2-1B / standard-RVV A100; run from the patched llama.cpp checkout.
set -euo pipefail

case "${1:-}" in
    smoke|depth|frequency) EXP="$1" ;;
    *) echo "Usage: bash $0 {smoke|depth|frequency}" >&2; exit 2 ;;
esac
REPS=${REPS:-1}  # independent fresh processes; no depth snapshot restoration
[[ "$REPS" =~ ^[1-9][0-9]*$ ]] || { echo 'REPS must be a positive integer' >&2; exit 2; }
ROOT=${LLAMA_CPP:-$HOME/keyvan/source-llama/llama.cpp}
FG=${FG:-$HOME/keyvan/source-llama/fusion-gen}
MODEL=${LLAMA3:-$HOME/keyvan/swe-k3/models/fusion-eval/Llama-3.2-1B-Instruct-Q4_0.gguf}
PACKAGE8=${PACKAGE8:-$FG/packages/llama3}
POLICY=/sys/devices/system/cpu/cpufreq/policy8
cd "$ROOT"
BENCH=./build/bin/llama-bench
[[ -x "$BENCH" && -r "$MODEL" && -d "$PACKAGE8" && -d "$POLICY" ]] || {
    echo 'Missing benchmark, model, fusion package, or policy8.' >&2; exit 1;
}
LOGDIR=${LOGDIR:-$HOME/k3-profile-${EXP}-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$LOGDIR"
LOGDIR=$(cd "$LOGDIR" && pwd)

unset LLAMA_FUSION_PROFILE_DEPTH LLAMA_FUSION_PROFILE_FILE LLAMA_FUSION_REDUCE
export GGML_ATTN_PROFILE=1 LLAMA_RVV1024_GRAPH=0 LLAMA_FUSION_RESIDUAL=0 OMP_DYNAMIC=FALSE
COMMON=(-m "$MODEL" -ngl 0 -t 8 --cpu-mask 0xff00 --cpu-strict 1
        -n 0 -ub 64 -fa on -ctk f16 -ctv f16 --repack 1)

OLD_MIN=$(cat "$POLICY/scaling_min_freq")
OLD_MAX=$(cat "$POLICY/scaling_max_freq")
set_limits() {
    local lo="$1" hi="$2"
    # Maintain a valid min <= max throughout both locking and restoration.
    if (( $(cat "$POLICY/scaling_min_freq") > hi )); then
        printf '%s\n' "$lo" | sudo tee "$POLICY/scaling_min_freq" >/dev/null || return 1
        printf '%s\n' "$hi" | sudo tee "$POLICY/scaling_max_freq" >/dev/null || return 1
    else
        printf '%s\n' "$hi" | sudo tee "$POLICY/scaling_max_freq" >/dev/null || return 1
        printf '%s\n' "$lo" | sudo tee "$POLICY/scaling_min_freq" >/dev/null || return 1
    fi
}
restore_limits() {
    local rc=$?
    trap - EXIT
    if ! set_limits "$OLD_MIN" "$OLD_MAX"; then
        echo "WARNING: restore policy8 manually: min=$OLD_MIN max=$OLD_MAX" >&2
        exit 1
    fi
    echo "Restored policy8 limits: $(cat "$POLICY/scaling_min_freq") / $(cat "$POLICY/scaling_max_freq") kHz"
    echo "Logs: $LOGDIR"
    exit "$rc"
}
lock_freq() {
    local khz=$(( $1 * 1000 ))
    if [[ -r "$POLICY/scaling_available_frequencies" ]] && ! grep -qw "$khz" "$POLICY/scaling_available_frequencies"; then
        echo "Unsupported policy8 frequency: $khz kHz" >&2; return 1
    fi
    set_limits "$khz" "$khz"
    [[ $(cat "$POLICY/scaling_min_freq") == "$khz" && $(cat "$POLICY/scaling_max_freq") == "$khz" ]] || {
        echo 'Frequency limits did not lock' >&2; return 1;
    }
}

run_k3() (
    local mode="$1"; shift
    case "$mode" in
        standalone)
            export LLAMA_FUSION_PREFILL=0 GGML_FA_SCHEDULE=generated
            unset LLAMA_FUSION_DIR ;;
        fused)
            export LLAMA_FUSION_PREFILL=1 GGML_FA_SCHEDULE=original
            export LLAMA_FUSION_DIR="$PACKAGE8" ;;
        *) exit 2 ;;
    esac
    printf '%s\n' "$BASHPID" > /proc/set_ai_thread || exit 1
    exec taskset -c 8-15 "$BENCH" "${COMMON[@]}" "$@"
)

run_case() {
    local mode="$1" mhz="$2" p="$3" d="$4" rep="$5"
    local log="$LOGDIR/${mode}-f${mhz}-pp${p}-d${d}-r${rep}.log"
    echo "=== $mode ${mhz} MHz pp${p} @ d${d}, repeat $rep ==="
    {
        echo "freq_before_khz=$(cat "$POLICY/scaling_cur_freq")"
        run_k3 "$mode" -p "$p" -d "$d" -b "$p" -r 1
        echo "freq_after_khz=$(cat "$POLICY/scaling_cur_freq")"
    } 2>&1 | tee "$log"
    # Verify measured graph dispatch, not just model/package loading.
    local expected=$((16 * p / 64)) row observed
    if [[ "$mode" == standalone ]]; then
        row=FlashAttention
        grep -Fq '[FA schedule] generated standalone RVV1024' "$log" || {
            echo "ERROR: generated standalone dispatch not seen: $log" >&2; return 1;
        }
        if grep -Eq '^ATTN_PROFILE Fused_operator[[:space:]]' "$log"; then
            echo "ERROR: unexpected fused operator: $log" >&2; return 1
        fi
    else
        row=Fused_operator
        if grep -Eq '^ATTN_PROFILE FlashAttention[[:space:]]' "$log"; then
            echo "ERROR: fused graph fell back to ordinary FA: $log" >&2; return 1
        fi
    fi
    for row in "$row" FFN_up FFN_gate FFN_down FFN_SwiGLU; do
        observed=$(awk -v r="$row" '$1=="ATTN_PROFILE" && $2==r {print $3}' "$log")
        if [[ "$observed" != "$expected" ]]; then
            echo "ERROR: $row expected $expected calls, observed ${observed:-none}: $log" >&2; return 1
        fi
    done
    grep -Eq '^ATTN_PROFILE history_extent .*min_queries=64 max_queries=64$' "$log" || {
        echo "ERROR: missing expected 64-query history extent: $log" >&2; return 1;
    }
    if grep -Fq 'ATTN_PROFILE WARNING:' "$log"; then
        echo "ERROR: profile coverage warning: $log" >&2; return 1
    fi
}

pair() {
    local mhz="$1" p="$2" d="$3" order="$4" rep
    for ((rep=1; rep<=REPS; ++rep)); do
        if (((order + rep - 1) % 2 == 0)); then
            run_case standalone "$mhz" "$p" "$d" "$rep"
            run_case fused      "$mhz" "$p" "$d" "$rep"
        else
            run_case fused      "$mhz" "$p" "$d" "$rep"
            run_case standalone "$mhz" "$p" "$d" "$rep"
        fi
    done
}

# Only cpufreq limits are modified. No governor or memory-clock changes.
sudo -v
trap restore_limits EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
{
    echo "commit=$(git rev-parse HEAD)"
    echo "experiment=$EXP reps=$REPS model=$MODEL package=$PACKAGE8"
    echo "policy=$(cat "$POLICY/related_cpus")"
    echo "governor=$(cat "$POLICY/scaling_governor") old_min=$OLD_MIN old_max=$OLD_MAX"
    git diff --stat
} | tee "$LOGDIR/settings.txt"

case "$EXP" in
    smoke)
        lock_freq 1800
        pair 1800 64 0 0 ;;
    depth)
        lock_freq 1800
        i=0
        # All depths are multiples of 64: the fixed generated FA adapter
        # never receives an unsupported short final depth ubatch.
        for d in 0 192 448 704 960 1472 1984 4096; do
            pair 1800 64 "$d" "$i"
            i=$((i + 1))
        done ;;
    frequency)
        i=0
        for mhz in 1800 1700 1600 1500 1400; do
            lock_freq "$mhz"
            pair "$mhz" 64 192 "$i"
            pair "$mhz" 64 4096 "$((i + 1))"
            pair "$mhz" 2048 0 "$i"
            i=$((i + 1))
        done ;;
esac
