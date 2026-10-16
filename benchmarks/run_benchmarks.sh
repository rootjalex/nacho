#!/usr/bin/env bash
# Run a queue of benchmarks back to back, e.g. overnight in tmux:
#
#     tmux new -s bench 'benchmarks/run_benchmarks.sh'
#
# Add a benchmark by adding a line to JOBS: '<name>|<command>', run from the repository
# root. Each run gets its own directory, benchmark_results/runs/<time>-<pid>/, with the
# runner's log (summary.txt) and one directory per attempt of each job,
# <name>/attempt-<n>/, holding that attempt's output files and <name>.log.
#
# Before each attempt the runner waits until no process uses the GPU and its
# utilization stays low. While the attempt runs it checks for other GPU processes; if
# one appears (or nvidia-smi fails, so the GPU cannot be checked) the attempt is stopped
# and the job retried. The last attempt is never stopped: it runs to the end and is
# reported as CONTAMINATED.
#
# Settings, overridable from the environment:
#     CONDA_ENV=nacho_env      conda environment to run the jobs in
#     IDLE_UTIL_PERCENT=5      the GPU counts as idle at or below this utilization
#     IDLE_CHECKS=6            consecutive idle checks needed before starting an attempt
#     CHECK_SECONDS=5          seconds between checks
#     MAX_ATTEMPTS=3           attempts per job

set -u

# Single quotes, so a $VARIABLE in a command expands when the job runs, not here.
# Evaluation sweeps start at --start 1388, the first matrix with nnz(A) >= 10^6; smaller
# ones measure launch overhead rather than the GPU (see the benchmarks' docstrings).
JOBS=(
    'spmv_dense_x_occupancy|python benchmarks/spmv_dense_x.py --occupancy --start 1388'
    'spmv_sparse_x_occupancy|python benchmarks/spmv_sparse_x.py --occupancy --start 1388'
)

CONDA_ENV=${CONDA_ENV:-nacho_env}
IDLE_UTIL_PERCENT=${IDLE_UTIL_PERCENT:-5}
IDLE_CHECKS=${IDLE_CHECKS:-6}
CHECK_SECONDS=${CHECK_SECONDS:-5}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO" || exit 1
RUN_DIR="$REPO/benchmark_results/runs/$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$RUN_DIR" || exit 1

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUN_DIR/summary.txt"; }

# conda's activation hooks read unset variables, so relax set -u around them.
set +u
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV" || {
    echo "cannot activate conda environment $CONDA_ENV" >&2
    exit 1
}
set -u

# Prints "pid name" for each GPU process outside process group $1 (empty: all of them).
# Fails if nvidia-smi does, so a failed query is never mistaken for an idle GPU.
gpu_processes() {
    local listing pid name
    listing=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader) || return 1
    [[ $listing == "No running processes found"* ]] && return 0
    while IFS=', ' read -r pid name; do
        [ -z "$pid" ] && continue
        [ -n "${1:-}" ] && [ "$(ps -o pgid= -p "$pid" | tr -d ' ')" = "$1" ] && continue
        echo "$pid $name"
    done <<<"$listing"
}

# Waits until the GPU has no processes and low utilization for IDLE_CHECKS checks in a row.
# Says why it is waiting once, not on every check.
wait_for_idle_gpu() {
    local idle=0 others util reason said=""
    while [ "$idle" -lt "$IDLE_CHECKS" ]; do
        reason=""
        if ! others=$(gpu_processes) ||
            ! util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits); then
            reason="nvidia-smi failed"
        elif [ -n "$others" ]; then
            reason="GPU in use by: ${others//$'\n'/; }"
        elif [ "$util" -gt "$IDLE_UTIL_PERCENT" ]; then
            reason="GPU utilization above ${IDLE_UTIL_PERCENT}%"
        fi
        if [ -z "$reason" ]; then
            idle=$((idle + 1))
        else
            idle=0
            [ "$reason" = "$said" ] || log "  $reason; waiting"
            said=$reason
        fi
        sleep "$CHECK_SECONDS"
    done
}

# Stops process group $1: SIGTERM, then SIGKILL if anything is left after 30 seconds.
stop_group() {
    kill -TERM -- "-$1" 2>/dev/null || return 0
    for _ in $(seq 30); do
        kill -0 -- "-$1" 2>/dev/null || return 0
        sleep 1
    done
    kill -KILL -- "-$1" 2>/dev/null
    sleep 1 # SIGKILL is not instant; let the processes go before the next attempt
}

# Ctrl-C or kill stops the running job too: it is in its own session, out of reach of
# the terminal's signals.
JOB_GROUP=""
trap '[ -n "$JOB_GROUP" ] && stop_group "$JOB_GROUP"; log "interrupted"; exit 130' INT TERM HUP

log "run directory: $RUN_DIR (commit $(git rev-parse --short HEAD))"
RESULTS=()
for job in "${JOBS[@]}"; do
    name=${job%%|*}
    command=${job#*|}
    for attempt in $(seq "$MAX_ATTEMPTS"); do
        log "$name: attempt $attempt/$MAX_ATTEMPTS: waiting for an idle GPU"
        wait_for_idle_gpu

        dir="$RUN_DIR/$name/attempt-$attempt"
        mkdir -p "$dir"
        log "$name: attempt $attempt: starting: $command"
        started=$(date +%s)
        # setsid: its own process group (id = its pid), so its GPU processes can be told
        # from anyone else's and all of them stopped together.
        NACHO_RESULTS_DIR="$dir" setsid bash -c "$command" >"$dir/$name.log" 2>&1 &
        JOB_GROUP=$!

        # Checks until the job exits, plus once after, so its last seconds are covered.
        contamination=""
        while :; do
            running=$(kill -0 "$JOB_GROUP" 2>/dev/null && echo 1 || echo 0)
            others=$(gpu_processes "$JOB_GROUP") || others="nvidia-smi failed"
            if [ -n "$others" ]; then
                contamination=${others//$'\n'/; }
                echo "[$(date '+%F %T')] CONTAMINATION: $contamination" >>"$dir/$name.log"
                [ "$attempt" -lt "$MAX_ATTEMPTS" ] && break
            fi
            [ "$running" -eq 1 ] || break
            sleep "$CHECK_SECONDS"
        done
        stop_group "$JOB_GROUP" # the job if it is still running, or anything it left behind
        wait "$JOB_GROUP"
        status=$?
        JOB_GROUP=""
        minutes=$(( ($(date +%s) - started) / 60 ))

        if [ -n "$contamination" ] && [ "$attempt" -lt "$MAX_ATTEMPTS" ]; then
            log "$name: attempt $attempt: contaminated ($contamination); retrying"
            continue
        fi
        if [ -n "$contamination" ]; then
            verdict="CONTAMINATED ($contamination)"
        elif [ "$status" -eq 0 ]; then
            verdict="SUCCESS"
        else
            verdict="FAILED"
        fi
        result="$name: $verdict, exit $status, attempt $attempt, $minutes min"
        log "$result"
        RESULTS+=("$result")
        break
    done
done

log "summary:"
for result in "${RESULTS[@]}"; do
    log "  $result"
done
