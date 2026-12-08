#!/usr/bin/env bash
# Series of 2026-12-08 (run inside tmux), one step after another, commit + push after each:
#   a. TruFor zero-shot on test_v2 after 1x / 2x JPEG        (skipped if its results are already in results/)
#   b. ablation segformer_b2_unverified: no augmentations, unverified negatives
#   c. segformer_b2_srm_aug: SRM + degradation aug, eval clean and after 1/2/3 JPEG   (skipped if already done)
#   d. ensemble of segformer_b2 and segformer_b2_aug (max of maps / max of scores), test_v1 / test_v2, JPEG 0/1/2/3
# Each step runs under its own `timeout`; a failed or timed-out step is noted in results.md and the series goes on.
# At the end: finish_run.sh (push check, error log if any step failed, pod stop via API v2).
#
#   bash scripts/run_series_20261208.sh 2>&1 | tee -a /workspace/logs/series_20261208/pipeline.out
#
# Git credentials: `gh auth git-credential` (gh auth setup-git, in ~/.gitconfig), credential-cache as a fallback. VS Code askpass
# is switched off here: when the VS Code window disconnects it hangs every push (series of 2026-12-07).
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
source /workspace/venv/bin/activate
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1          # no HF Hub access at run time (see run_series.sh)
unset GIT_ASKPASS VSCODE_IPC_HOOK_CLI VSCODE_GIT_ASKPASS_NODE VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_ASKPASS_EXTRA_ARGS VSCODE_GIT_IPC_HANDLE
export GIT_TERMINAL_PROMPT=0                         # no credential -> fail at once, never wait for input
NAME=series_20261208
LOG_DIR=/workspace/logs/$NAME
LOG="$LOG_DIR/pipeline.log"
LOCK=/workspace/.git_results.lock
mkdir -p "$LOG_DIR"
step() { echo "$(date '+%F %T') [series] $*" | tee -a "$LOG"; }

# ---------- one step, run by the series as: timeout <limit> bash $0 --step <x>
push() {
    for i in 1 2 3; do
        timeout 120 git push -q origin HEAD 2>>"$LOG" && { step "pushed"; return 0; }
        step "push failed (try $i)"; sleep 20
    done
    return 1
}

evalm() {  # evalm <name> <split> <out suffix> [eval.py flags]
    local name=$1 split=$2 suf=$3; shift 3
    step "eval $name $split $*"
    python src/eval.py --ckpt "/workspace/checkpoints/$name/best.pt" --split "$split" --out "results/${name}_$suf" "$@" \
        > "$LOG_DIR/${name}_eval_${suf}.log" 2>&1
}

step_a() {
    if [ -f results/trufor_zero_shot_test_v2_jpeg1.json ] && [ -f results/trufor_zero_shot_test_v2_jpeg2.json ] \
        && git log --oneline -- results/trufor_zero_shot_test_v2_jpeg2.json | grep -q .; then
        step "a: TruFor after 1x/2x JPEG already computed and committed (963c920): skipped"; return 0
    fi
    for n in 1 2; do
        step "a: TruFor test_v2 jpeg $n"
        python src/eval_trufor.py --split test_v2 --jpeg "$n" > "$LOG_DIR/trufor_test_v2_jpeg$n.log" 2>&1 || return 1
    done
    flock "$LOCK" bash -c "set -e
        python src/update_results_trufor.py --jpeg 1 2 --log-section 'TruFor zero-shot after JPEG re-compression' >> '$LOG'
        git add results/results.md results/trufor_zero_shot_test_v2_jpeg*
        git diff --cached --quiet || git commit -q -m 'TruFor zero-shot on test_v2 after 1x and 2x JPEG'" || return 1
    push
}

step_b() {
    local N=segformer_b2_unverified C=configs/segformer_b2_unverified.yaml B=segformer_b2 flags=()
    [ -e "/workspace/checkpoints/$N/last.pt" ] && flags=(--resume)   # a timed-out earlier attempt
    step "b: train $C ${flags[*]:-}"
    python src/train.py --config "$C" "${flags[@]}" >> "$LOG_DIR/${N}_train.log" 2>&1 || return 1
    evalm $N test_v1 test_v1 --no-noise || return 1
    evalm $N test_v2 test_v2 --no-noise --jpeg 0 2 || return 1
    evalm $N test_v1 test_v1_official --no-noise --negatives authentic_official || return 1
    evalm $N test_v2 test_v2_v1proxy --no-noise --negatives authentic_v1_proxy || return 1
    # baseline (verified pairs) on the same unverified negatives, for comparison
    evalm $B test_v1 test_v1_official --no-noise --negatives authentic_official || return 1
    evalm $B test_v2 test_v2_v1proxy --no-noise --negatives authentic_v1_proxy || return 1
    cp "/workspace/logs/$N/history.jsonl" "results/${N}_history.jsonl"
    flock "$LOCK" bash -c "set -e
        python src/update_results.py --name $N --row 'SegFormer-B2, unverified negatives (ablation)' --config $C \
            --extra 'test_v1, official negatives=results/${N}_test_v1_official.json' \
                    'test_v2, v1-proxy negatives=results/${N}_test_v2_v1proxy.json' \
                    'baseline¹: test_v1, official negatives=results/${B}_test_v1_official.json' \
                    'baseline¹: test_v2, v1-proxy negatives=results/${B}_test_v2_v1proxy.json' \
            --log-section 'Ablation: unverified negatives instead of verified pairs (no augmentations)' >> '$LOG'
        printf '\n¹ baseline = SegFormer-B2 of 2026-12-04 (verified pairs), evaluated on the same unverified negatives.\n' >> results/results.md
        git add $C results/results.md results/${N}_* results/${B}_test_v1_official* results/${B}_test_v2_v1proxy*
        git diff --cached --quiet || git commit -q -m 'Ablation: SegFormer-B2 trained with unverified negatives' \
            -m 'Evaluated with verified and unverified negatives; the baseline is evaluated on the unverified ones too.'" || return 1
    push
}

step_c() {
    local N=segformer_b2_srm_aug C=configs/segformer_b2_srm_aug.yaml
    if python -c "import json,sys; sys.exit(0 if 'jpeg3' in json.load(open(sys.argv[1]))['results'] else 1)" \
            "results/${N}_test_v2.json" 2>/dev/null \
        && git log --oneline -- "results/${N}_test_v2.json" | grep -q .; then
        step "c: SRM + aug already trained, evaluated and committed (10200c3): skipped"; return 0
    fi
    local flags=(); [ -e "/workspace/checkpoints/$N/last.pt" ] && flags=(--resume)
    step "c: train $C ${flags[*]:-}"
    python src/train.py --config "$C" "${flags[@]}" >> "$LOG_DIR/${N}_train.log" 2>&1 || return 1
    evalm $N test_v1 test_v1 --jpeg 0 1 2 3 || return 1
    evalm $N test_v2 test_v2 --jpeg 0 1 2 3 || return 1
    cp "/workspace/logs/$N/history.jsonl" "results/${N}_history.jsonl"
    flock "$LOCK" bash -c "set -e
        python src/update_results.py --name $N --row 'SegFormer-B2 + SRM + degradation aug' --config $C \
            --log-section 'SegFormer-B2 + SRM + degradation augmentations' >> '$LOG'
        git add $C results/results.md results/${N}_*
        git diff --cached --quiet || git commit -q -m 'SegFormer-B2 + SRM + degradation augmentations: train, evaluate clean and after 1/2/3 JPEG'" || return 1
    push
}

step_d() {
    local N=ensemble_b2_b2aug
    for s in test_v1 test_v2; do
        step "d: ensemble segformer_b2 + segformer_b2_aug $s --jpeg 0 1 2 3"
        python src/eval_ensemble.py --ckpt-a /workspace/checkpoints/segformer_b2/best.pt \
            --ckpt-b /workspace/checkpoints/segformer_b2_aug/best.pt --split $s --jpeg 0 1 2 3 \
            --out "results/${N}_$s" > "$LOG_DIR/${N}_$s.log" 2>&1 || return 1
    done
    flock "$LOCK" bash -c "set -e
        python src/update_results_ensemble.py --name $N --row 'Ensemble SegFormer-B2 + B2-aug' \
            --log-section 'Ensemble of SegFormer-B2 and SegFormer-B2 + aug (max of maps / max of scores)' >> '$LOG'
        git add src/eval_ensemble.py src/update_results_ensemble.py results/results.md results/${N}_*
        git diff --cached --quiet || git commit -q -m 'Ensemble of SegFormer-B2 and SegFormer-B2 + aug: max of maps and max of scores' \
            -m 'test_v1 / test_v2, clean and after 1/2/3 JPEG, per source; no retraining.'" || return 1
    push
}

if [ "${1:-}" = --step ]; then "step_$2"; exit $?; fi

# ---------- the series
on_exit() {
    local st=ok; [ -s "$LOG_DIR/failed_steps" ] && st=fail
    step "series end, status=$st, failed: $(tr '\n' ' ' < "$LOG_DIR/failed_steps" 2>/dev/null)"
    bash scripts/finish_run.sh "$st" "$NAME" "$LOG_DIR" || true
}
trap on_exit EXIT
: > "$LOG_DIR/failed_steps"

T0=$(date +%s)
step "start, pod ${RUNPOD_POD_ID:-?}"
# step : time limit (expected time)   a: ~25 min if run; b: ~45 min; c: ~25 min if run; d: ~30 min
# `timeout` takes ONE number with one suffix (150m, not 2h30m: that fails at once with exit 125).
# STEPS selects the steps to run, e.g. STEPS="b d" (default: all).
declare -A LIMIT=([a]=60m [b]=150m [c]=90m [d]=90m)
for s in ${STEPS:-a b c d}; do
    lim=${LIMIT[$s]}
    t=$(date +%s)
    timeout -k 60 "$lim" bash "$0" --step "$s"; rc=$?
    dt=$(python -c "print(f'{($(date +%s) - $t) / 60:.0f}')")
    if [ $rc -eq 0 ]; then step "step $s done ($dt min)"; continue; fi
    why=$([ $rc -eq 124 ] || [ $rc -eq 137 ] && echo "timed out after $lim" || echo "failed (exit $rc)")
    step "ERROR: step $s $why"
    echo "$s" >> "$LOG_DIR/failed_steps"
    # note it in results.md, so the failure is visible on GitHub even if the error log push fails
    flock "$LOCK" bash -c "
        printf '\n#### Series 2026-12-08, step $s: $why\n\n$(date '+%F %H:%M') UTC, after $dt min. Log: /workspace/logs/$NAME/ (tail in results/${NAME}_failure_*.log).\n' >> results/results.md &&
        git add results/results.md && git commit -q -m 'Series 2026-12-08: step $s $why'"
    git reset -q   # drop anything a killed step left staged
    push || step "ERROR: push after step $s failed"
done
step "ALL_DONE ($(python -c "print(f'{($(date +%s) - $T0) / 3600:.2f}')") h)"
