#!/usr/bin/env bash
# Follow-up to run_series.sh: make sure step 4 (SegFormer-B2 + SRM + degradation augmentations) runs today,
# even if the series skips it by its MAX_H_FOR_SRM time rule. Run inside tmux, next to the series:
#
#   touch /workspace/logs/series_20261207/keep_pod      # finish_run.sh of the series then leaves the pod up
#   bash scripts/run_srm.sh <series pid> 2>&1 | tee -a /workspace/logs/series_20261207/srm.out
#
# 1. waits until the series process has exited (its finish_run.sh pushes, but does not stop the pod);
# 2. if the series finished step 4 itself, does nothing more; otherwise trains SRM (resumes from last.pt if the
#    series started it and crashed), evaluates test_v1 / test_v2 clean and after 1/2/3 JPEG, writes results.md,
#    commits and pushes, exactly like step 4 of the series;
# 3. removes keep_pod and calls finish_run.sh (push check, pod stop via API v2), also on error.
set -euo pipefail

SERIES_PID=$1
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
source /workspace/venv/bin/activate
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1   # no HF Hub access at run time (see run_series.sh)
NAME=series_20261207
LOG_DIR=/workspace/logs/$NAME
LOG="$LOG_DIR/pipeline.log"
LOCK=/workspace/.git_results.lock
RUN_START=${RUN_START:-"2026-12-07 18:38:03"}   # start line of this run of the series in pipeline.log
step() { echo "$(date '+%F %T') [srm] $*" | tee -a "$LOG"; }

on_exit() {
    rc=$?
    [ $rc -ne 0 ] && step "ERROR: SRM follow-up failed (exit $rc)"
    rm -f "$LOG_DIR/keep_pod"
    bash scripts/finish_run.sh "$([ $rc -eq 0 ] && echo ok || echo fail)" "${NAME}_srm" "$LOG_DIR" || true
}
trap on_exit EXIT

step "waiting for the series (pid $SERIES_PID) to exit"
while kill -0 "$SERIES_PID" 2>/dev/null; do sleep 30; done
this_run() { sed -n "/^$RUN_START \[pipeline\] start/,\$p" "$LOG"; }
if this_run | grep -q '\[pipeline\] step 4 done'; then
    step "the series ran step 4 itself: nothing to do"; exit 0
fi
step "series exited without step 4: $(this_run | grep '\[pipeline\]' | tail -1 | cut -d' ' -f3-)"

N=segformer_b2_srm_aug; C=configs/$N.yaml
CK=/workspace/checkpoints/$N
flags=(); [ -e "$CK/last.pt" ] && flags=(--resume)   # the series may have started step 4 and crashed
step "train $C ${flags[*]:-}"
python src/train.py --config "$C" "${flags[@]}" >> "$LOG_DIR/${N}_train.log" 2>&1
for s in test_v1 test_v2; do
    step "eval $N $s --jpeg 0 1 2 3"
    python src/eval.py --ckpt "$CK/best.pt" --split $s --out "results/${N}_$s" --jpeg 0 1 2 3 > "$LOG_DIR/${N}_eval_$s.log" 2>&1
done
cp "/workspace/logs/$N/history.jsonl" "results/${N}_history.jsonl"

flock "$LOCK" bash -c "
    set -e
    # the series writes a 'not run' note when it skips step 4; it is replaced by the real section
    python - <<'EOF'
import re
p = 'results/results.md'
t = open(p).read()
t2 = re.sub(r'\n#### 4\. SegFormer-B2 \+ SRM \+ degradation augmentations: not run\n\n[^\n]*\n', '\n', t)
if t2 != t:
    open(p, 'w').write(t2)
    print('removed the not-run note of step 4')
EOF
    python src/update_results.py --name $N --row 'SegFormer-B2 + SRM + degradation aug' --config $C \
        --log-section '4. SegFormer-B2 + SRM + degradation augmentations' >> '$LOG'
    printf '\nRun after the series by scripts/run_srm.sh (the series skips this step by its time limit, or crashed in it).\n' >> results/results.md
    git add $C results/results.md results/${N}_*
    git diff --cached --quiet || git commit -q -m 'SegFormer-B2 + SRM + degradation augmentations: train, evaluate clean and after 1/2/3 JPEG' \
        -m 'Config $C; per-source metrics in results/${N}_summary.md. Run after the series by scripts/run_srm.sh.'"
for i in 1 2 3 4 5; do
    git push -q origin HEAD 2>>"$LOG" && { step "pushed"; break; }
    [ $i = 5 ] && { step "ERROR: push failed"; exit 1; }
    step "push failed (try $i), retrying in 20 s"; sleep 20
done
step "SRM_DONE"
