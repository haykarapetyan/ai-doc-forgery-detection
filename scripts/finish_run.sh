#!/usr/bin/env bash
# Finish an experiment run on the pod: make sure results are pushed, then stop the pod.
#
#   bash scripts/finish_run.sh ok   <name> <log_dir>   # pipeline reached ALL_DONE
#   bash scripts/finish_run.sh fail <name> <log_dir>   # pipeline failed
#
# fail: the tail of every log of the run goes to results/<name>_failure_<time>.log,
#       which is committed and pushed.
# ok:   checks that HEAD is on origin (pushes again if not).
# Then: stop the pod via the RunPod API v2 (key in /workspace/.runpod_key), unless STOP_POD=0. /workspace is a persistent
# volume, so checkpoints and logs survive the stop even if the push failed.
set -uo pipefail

STATUS=$1
NAME=$2
LOG_DIR=$3
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
LOG="$LOG_DIR/finish.log"
say() { echo "$(date '+%F %T') [finish] $*" | tee -a "$LOG"; }

push_and_verify() {
    for i in 1 2 3 4 5; do
        # timeouts: a push waiting for credentials hung for 2.5 h on 2026-12-07
        GIT_TERMINAL_PROMPT=0 timeout 120 git push -q origin HEAD 2>>"$LOG" || true
        if GIT_TERMINAL_PROMPT=0 timeout 120 git fetch -q origin 2>>"$LOG" && [ "$(git rev-parse HEAD)" = "$(git rev-parse '@{u}')" ]; then
            say "push verified: origin is at $(git rev-parse --short HEAD)"; return 0
        fi
        say "push not verified (try $i), retrying in 20 s"; sleep 20
    done
    say "ERROR: push could not be verified; results stay on the /workspace volume"; return 1
}

say "status=$STATUS name=$NAME"
if [ "$STATUS" = fail ]; then
    F="results/${NAME}_failure_$(date '+%Y%m%d_%H%M').log"
    {
        for f in "$LOG_DIR"/pipeline.out "$LOG_DIR"/pipeline.log $(ls -tr "$LOG_DIR"/*.log 2>/dev/null | grep -v -e '/pipeline.log$' -e '/finish.log$'); do
            [ -f "$f" ] && { echo "===== $f (last 150 lines)"; tail -n 150 "$f"; echo; }
        done
    } > "$F"
    git add -f "$F"   # *.log is gitignored
    git commit -q -m "$NAME: pipeline failed, error log" -m "Tail of the run's logs in $F." && say "committed $F"
fi
push_and_verify

# Stop through the RunPod REST API v2 (POST /v2/pods/{id}/action {"action": "stop"}).
# The key (pods scope) is read from RUNPOD_KEY_FILE and never written to a log or argv:
# the header is passed through a here-string-like fd built by the printf builtin.
stop_pod() {
    local key_file=${RUNPOD_KEY_FILE:-/workspace/.runpod_key} tmp code
    [ -r "$key_file" ] || { say "ERROR: key file $key_file not readable"; return 1; }
    tmp=$(mktemp)
    for i in 1 2 3; do
        code=$(curl -sS -o "$tmp" -w '%{http_code}' -X POST \
            -H @<(printf 'Authorization: Bearer %s\n' "$(tr -d '\r\n' < "$key_file")") \
            -H 'Content-Type: application/json' -d '{"action":"stop"}' \
            "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" 2>>"$LOG")
        # log only the HTTP code and the pod status, never the body (it can carry env vars)
        say "stop: HTTP $code, $(grep -o '"status" *: *"[A-Z_]*"' "$tmp" | head -1)"
        [ "$code" = 200 ] && { rm -f "$tmp"; return 0; }
        sleep 20
    done
    rm -f "$tmp"; return 1
}

# $LOG_DIR/keep_pod: a follow-up job (scripts/run_srm.sh) still needs the GPU; it removes the file and
# calls this script itself when it is done. Checked here, at call time, so it also holds for a series
# that was started before this file existed.
if [ -e "$LOG_DIR/keep_pod" ]; then
    say "keep_pod set: pod left running for the follow-up job"; exit 0
fi

if [ "${STOP_POD:-1}" = 1 ]; then
    if [ -z "${RUNPOD_POD_ID:-}" ]; then
        say "ERROR: RUNPOD_POD_ID is not set; pod NOT stopped"; exit 1
    fi
    say "stopping pod $RUNPOD_POD_ID via API v2"
    if stop_pod; then
        say "stop accepted"
    else
        say "ERROR: stop failed; pod is STILL RUNNING"; exit 1
    fi
else
    say "STOP_POD=0: pod left running"
fi
