#!/usr/bin/env bash
# One experiment end to end: train -> evaluate best.pt on test_v1 and test_v2 -> write results/ -> commit + push.
#
#   bash scripts/run_pipeline.sh <config.yaml> "<results.md row name>" [extra eval.py flags]
#   bash scripts/run_pipeline.sh configs/segformer_b2.yaml "SegFormer-B2" --no-noise
#
# RESUME=1 continues training from last.pt (after a crash) instead of starting fresh.
# Every step logs to <log_dir>/pipeline.log; the script stops at the first failing step.
# At exit, scripts/finish_run.sh runs: on success it verifies the push, on failure it
# commits the log tail to results/ and pushes; then it stops the pod via the RunPod API v2 (STOP_POD=0 keeps it).
set -euo pipefail

CONFIG=$1
ROW=$2
shift 2
EVAL_FLAGS=("$@")

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
[ -f /workspace/venv/bin/activate ] && source /workspace/venv/bin/activate

NAME=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CONFIG")
LOG_DIR=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['out']['log_dir'])" "$CONFIG")
CKPT_DIR=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['out']['ckpt_dir'])" "$CONFIG")
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/pipeline.log"
step() { echo "$(date '+%F %T') [pipeline] $*" | tee -a "$LOG"; }

on_exit() {
    rc=$?
    [ $rc -ne 0 ] && step "ERROR: step failed (exit $rc)"
    bash scripts/finish_run.sh "$([ $rc -eq 0 ] && echo ok || echo fail)" "$NAME" "$LOG_DIR" || true
}
trap on_exit EXIT

step "start: config=$CONFIG name=$NAME row='$ROW' eval_flags='${EVAL_FLAGS[*]:-}'"

# 1. train
if [ "${RESUME:-0}" = 1 ]; then
    step "train (resume)"
    python src/train.py --config "$CONFIG" --resume
else
    if [ -e "$CKPT_DIR/last.pt" ]; then
        step "ERROR: $CKPT_DIR/last.pt exists; use RESUME=1 or move the old run away"; exit 1
    fi
    step "train"
    python src/train.py --config "$CONFIG"
fi
CK="$CKPT_DIR/best.pt"

# 2. evaluate (v2 also after 2x JPEG for the main-table column)
step "eval test_v1"
python src/eval.py --ckpt "$CK" "${EVAL_FLAGS[@]}" --split test_v1 --out "results/${NAME}_test_v1" \
    > "$LOG_DIR/eval_test_v1.log" 2>&1
step "eval test_v2 (jpeg 0, 2)"
python src/eval.py --ckpt "$CK" "${EVAL_FLAGS[@]}" --split test_v2 --jpeg 0 2 --out "results/${NAME}_test_v2" \
    > "$LOG_DIR/eval_test_v2.log" 2>&1

# 3. results/
step "update results"
cp "$LOG_DIR/history.jsonl" "results/${NAME}_history.jsonl"
python src/update_results.py --name "$NAME" --row "$ROW" --config "$CONFIG" | tee -a "$LOG"

# 4. commit + push (explicit paths only)
step "git commit"
git add "$CONFIG" results/results.md "results/${NAME}_"*
if git diff --cached --quiet; then
    step "nothing to commit"
else
    git commit -q -m "$ROW: train and evaluate on test_v1 / test_v2" \
        -m "Config $CONFIG; best checkpoint by val; metrics overall and per source in results/${NAME}_summary.md."
fi
for i in 1 2 3 4 5; do
    if git push -q origin HEAD 2>>"$LOG"; then step "pushed"; break; fi
    step "push failed (try $i), retrying in 20 s"; sleep 20
    [ "$i" = 5 ] && { step "ERROR: push failed"; exit 1; }
done
step "ALL_DONE"
