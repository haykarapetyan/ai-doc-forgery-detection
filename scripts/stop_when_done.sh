#!/usr/bin/env bash
# Watch a pipeline that is already running and finish the pod when it ends.
#
#   bash scripts/stop_when_done.sh <name> <log_dir>
#
# Waits for "[pipeline] ALL_DONE" (ok) or "[pipeline] ERROR" / "Traceback" (fail) in
# <log_dir>/pipeline.out; if the pipeline process disappears without ALL_DONE, that is a
# failure too (e.g. an eval step failed: set -e exits without a marker). Then it waits for
# the pipeline to exit and runs finish_run.sh. If scripts/run_pipeline.sh.next exists, it
# replaces run_pipeline.sh and is committed first: the running script is never edited.
set -uo pipefail

NAME=$1
LOG_DIR=$2
OUT="$LOG_DIR/pipeline.out"
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
say() { echo "$(date '+%F %T') [stopper] $*" | tee -a "$LOG_DIR/finish.log"; }
running() { pgrep -f "bash [s]cripts/run_pipeline.sh" >/dev/null; }

say "watching $OUT"
STATUS=""
while [ -z "$STATUS" ]; do
    if grep -q "\[pipeline\] ALL_DONE" "$OUT" 2>/dev/null; then STATUS=ok
    elif grep -qE "\[pipeline\] ERROR|Traceback" "$OUT" 2>/dev/null; then STATUS=fail
    elif ! running; then sleep 5; grep -q "\[pipeline\] ALL_DONE" "$OUT" && STATUS=ok || STATUS=fail
    else sleep 15
    fi
done
say "detected: $STATUS"

for _ in $(seq 60); do running || break; sleep 5; done   # let the pipeline exit (max 5 min)
running && say "WARNING: pipeline still running after 5 min"

if [ -f scripts/run_pipeline.sh.next ]; then
    mv scripts/run_pipeline.sh.next scripts/run_pipeline.sh
    git add scripts/run_pipeline.sh scripts/finish_run.sh scripts/stop_when_done.sh
    git commit -q -m "Pipeline: push check and pod stop at the end of every run" \
        -m "On success it verifies the push; on failure it commits the log tail to results/. Then the pod is stopped via the RunPod API v2 (STOP_POD=0 keeps it)." \
        && say "committed the new run_pipeline.sh"
fi

bash scripts/finish_run.sh "$STATUS" "$NAME" "$LOG_DIR"
