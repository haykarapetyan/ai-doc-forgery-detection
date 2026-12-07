#!/usr/bin/env bash
# Series of experiments, one step after another (run inside tmux):
#   1. segformer_b2_aug: SegFormer-B2 + degradation augmentations; eval test_v1 / test_v2 clean and after 1/2/3 JPEG
#   2. TruFor zero-shot on test_v2 after 1x and 2x JPEG (same per-image qualities as eval.py)
#   3. segformer_b2_unverified (ablation): no augmentations, unverified negatives; eval with verified and
#      unverified negatives (the baseline segformer_b2 is evaluated on the unverified negatives too)
#   4. only if less than MAX_H_FOR_SRM hours have passed since the start: segformer_b2_srm_aug, eval as in 1
# After every step: results/results.md (main table + section of the newest log entry), commit, push.
# At the end or on the first error: finish_run.sh (push check, error log on failure, pod stop via API v2).
# Before that it waits up to NOTES_WAIT s for $LOG_DIR/notes_done, so conclusions can be written into
# results.md by hand while the pod is still up.
#
#   bash scripts/run_series.sh 2>&1 | tee -a /workspace/logs/series_20261207/pipeline.out
#   RESUME=segformer_b2_aug bash scripts/run_series.sh ...   # continue step 1 from its last.pt
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
source /workspace/venv/bin/activate
# transformers otherwise fetches "hub kernels" (kernels-community/activation) from the HF Hub at run time;
# a 429 from the Hub killed the first run of this series. The plain PyTorch layers are used instead.
export USE_HUB_KERNELS=NO
NAME=series_20261207
LOG_DIR=/workspace/logs/$NAME
LOCK=/workspace/.git_results.lock     # results.md edits + git: also taken when editing by hand
MAX_H_FOR_SRM=${MAX_H_FOR_SRM:-2.5}
NOTES_WAIT=${NOTES_WAIT:-600}
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/pipeline.log"
T0=$(date +%s)
step() { echo "$(date '+%F %T') [pipeline] $*" | tee -a "$LOG"; }
elapsed_h() { python -c "print(f'{($(date +%s) - $T0) / 3600:.2f}')"; }

on_exit() {
    rc=$?
    [ $rc -ne 0 ] && step "ERROR: step failed (exit $rc)"
    step "waiting up to $NOTES_WAIT s for $LOG_DIR/notes_done"
    for _ in $(seq $((NOTES_WAIT / 10))); do [ -e "$LOG_DIR/notes_done" ] && break; sleep 10; done
    bash scripts/finish_run.sh "$([ $rc -eq 0 ] && echo ok || echo fail)" "$NAME" "$LOG_DIR" || true
}
trap on_exit EXIT

push() {
    for i in 1 2 3 4 5; do
        if git push -q origin HEAD 2>>"$LOG"; then step "pushed"; return 0; fi
        step "push failed (try $i), retrying in 20 s"; sleep 20
    done
    step "ERROR: push failed"; return 1
}

# commit <subject> <body> <paths...>   (explicit paths only)
commit() {
    local subj=$1 body=$2; shift 2
    git add "$@"
    if git diff --cached --quiet; then step "nothing to commit"; else git commit -q -m "$subj" -m "$body"; fi
}

train() {  # train <config>
    local cfg=$1 ck
    ck=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['out']['ckpt_dir'])" "$cfg")
    local flags=()
    if [ -e "$ck/last.pt" ]; then
        # RESUME=<config name> continues that run from last.pt (after a crash); any other run must start fresh
        if [ "${RESUME:-}" = "$(basename "$cfg" .yaml)" ]; then flags=(--resume)
        else step "ERROR: $ck/last.pt exists; set RESUME=$(basename "$cfg" .yaml) or move the old run away"; return 1; fi
    fi
    step "train $cfg ${flags[*]:-}"
    python src/train.py --config "$cfg" "${flags[@]}" >> "$LOG_DIR/$(basename "$cfg" .yaml)_train.log" 2>&1
}

evalm() {  # evalm <name> <split> <out suffix> [eval.py flags]
    local name=$1 split=$2 suf=$3; shift 3
    step "eval $name $split $*"
    python src/eval.py --ckpt "/workspace/checkpoints/$name/best.pt" --split "$split" --out "results/${name}_$suf" "$@" \
        > "$LOG_DIR/${name}_eval_${suf}.log" 2>&1
}

hist() { cp "/workspace/logs/$1/history.jsonl" "results/$1_history.jsonl"; }

step "start, MAX_H_FOR_SRM=$MAX_H_FOR_SRM"

# ---------- 1. SegFormer-B2 + degradation augmentations
N=segformer_b2_aug; C=configs/$N.yaml
train "$C"
evalm $N test_v1 test_v1 --no-noise --jpeg 0 1 2 3
evalm $N test_v2 test_v2 --no-noise --jpeg 0 1 2 3
hist $N
flock "$LOCK" bash -c "
    python src/update_results.py --name $N --row 'SegFormer-B2 + degradation aug' --config $C \
        --log-section '1. SegFormer-B2 + degradation augmentations' >> '$LOG' &&
    git add $C results/results.md results/${N}_* &&
    { git diff --cached --quiet || git commit -q -m 'SegFormer-B2 + degradation augmentations: train, evaluate clean and after 1/2/3 JPEG' \
        -m 'Config $C; per-source metrics in results/${N}_summary.md.'; }"
push
step "step 1 done ($(elapsed_h) h)"

# ---------- 2. TruFor zero-shot on test_v2 after 1x / 2x JPEG
W=third_party/TruFor/test_docker/weights/trufor.pth.tar
if [ ! -f "$W" ]; then
    step "TruFor weights missing: trying the official download"
    bash scripts/get_trufor.sh >> "$LOG_DIR/trufor_setup.log" 2>&1 || true
fi
if [ -f "$W" ]; then
    for n in 1 2; do
        step "TruFor test_v2 jpeg $n"
        python src/eval_trufor.py --split test_v2 --jpeg "$n" > "$LOG_DIR/trufor_test_v2_jpeg$n.log" 2>&1
    done
    flock "$LOCK" bash -c "
        python src/update_results_trufor.py --jpeg 1 2 --log-section '2. TruFor zero-shot after JPEG re-compression' >> '$LOG' &&
        git add results/results.md results/trufor_zero_shot_test_v2_jpeg* &&
        { git diff --cached --quiet || git commit -q -m 'TruFor zero-shot on test_v2 after 1x and 2x JPEG' \
            -m 'Same per-image JPEG qualities as eval.py (seed 0); per-source metrics in results/trufor_zero_shot_test_v2_jpeg*.json.'; }"
    push
    step "step 2 done ($(elapsed_h) h)"
else
    step "step 2 SKIPPED: TruFor weights not available (see $LOG_DIR/trufor_setup.log)"
    flock "$LOCK" bash -c "
        printf '\n#### 2. TruFor zero-shot after JPEG re-compression: not run\n\nThe official TruFor weights could not be downloaded on this pod (www.grip.unina.it unreachable, $(date '+%F %H:%M') UTC). Unofficial mirrors were not used: their weights cannot be checked against the published MD5.\n' >> results/results.md &&
        git add results/results.md && git commit -q -m 'TruFor after JPEG: not run, weights unavailable on this pod'"
    push
fi

# ---------- 3. ablation: unverified negatives, no augmentations
N=segformer_b2_unverified; C=configs/$N.yaml
train "$C"
evalm $N test_v1 test_v1 --no-noise
evalm $N test_v2 test_v2 --no-noise --jpeg 0 2
evalm $N test_v1 test_v1_official --no-noise --negatives authentic_official
evalm $N test_v2 test_v2_v1proxy --no-noise --negatives authentic_v1_proxy
B=segformer_b2   # baseline (verified pairs) on the same unverified negatives, for comparison
evalm $B test_v1 test_v1_official --no-noise --negatives authentic_official
evalm $B test_v2 test_v2_v1proxy --no-noise --negatives authentic_v1_proxy
hist $N
flock "$LOCK" bash -c "
    python src/update_results.py --name $N --row 'SegFormer-B2, unverified negatives (ablation)' --config $C \
        --extra 'test_v1, official negatives=results/${N}_test_v1_official.json' \
                'test_v2, v1-proxy negatives=results/${N}_test_v2_v1proxy.json' \
                'baseline¹: test_v1, official negatives=results/${B}_test_v1_official.json' \
                'baseline¹: test_v2, v1-proxy negatives=results/${B}_test_v2_v1proxy.json' \
        --log-section '3. Ablation: unverified negatives instead of verified pairs (no augmentations)' >> '$LOG' &&
    printf '\n¹ baseline = SegFormer-B2 of 2026-12-04 (verified pairs), evaluated on the same unverified negatives.\n' >> results/results.md &&
    git add $C results/results.md results/${N}_* results/${B}_test_v1_official* results/${B}_test_v2_v1proxy* &&
    { git diff --cached --quiet || git commit -q -m 'Ablation: SegFormer-B2 trained with unverified negatives' \
        -m 'Evaluated with verified and unverified negatives; the baseline is evaluated on the unverified ones too.'; }"
push
step "step 3 done ($(elapsed_h) h)"

# ---------- 4. SegFormer-B2 + SRM + degradation augmentations (only if time allows)
if python -c "import sys; sys.exit(0 if ($(date +%s) - $T0) / 3600 < $MAX_H_FOR_SRM else 1)"; then
    N=segformer_b2_srm_aug; C=configs/$N.yaml
    train "$C"
    evalm $N test_v1 test_v1 --jpeg 0 1 2 3
    evalm $N test_v2 test_v2 --jpeg 0 1 2 3
    hist $N
    flock "$LOCK" bash -c "
        python src/update_results.py --name $N --row 'SegFormer-B2 + SRM + degradation aug' --config $C \
            --log-section '4. SegFormer-B2 + SRM + degradation augmentations' >> '$LOG' &&
        git add $C results/results.md results/${N}_* &&
        { git diff --cached --quiet || git commit -q -m 'SegFormer-B2 + SRM + degradation augmentations: train, evaluate clean and after 1/2/3 JPEG' \
            -m 'Config $C; per-source metrics in results/${N}_summary.md.'; }"
    push
    step "step 4 done ($(elapsed_h) h)"
else
    step "step 4 SKIPPED: $(elapsed_h) h elapsed >= $MAX_H_FOR_SRM h"
    flock "$LOCK" bash -c "
        printf '\n#### 4. SegFormer-B2 + SRM + degradation augmentations: not run\n\nSkipped by the time rule of this series: $(elapsed_h) h had passed after steps 1–3 (limit $MAX_H_FOR_SRM h).\n' >> results/results.md &&
        git add results/results.md && git commit -q -m 'SRM run skipped by the time rule'"
    push
fi
step "ALL_DONE ($(elapsed_h) h)"
