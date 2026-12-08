"""Write the ensemble results (eval_ensemble.py) into results/results.md.

Reads results/<name>_test_v1.json and results/<name>_test_v2.json; fills (or adds, after the last SegFormer row)
the main-table rows "| <row>, max of maps |" and "| <row>, max of scores |" and appends a "#### <title>" section
with the overall and per-source tables of both variants, plus the single-model check.

Usage:
    python src/update_results_ensemble.py --name ensemble_b2_b2aug --row "Ensemble SegFormer-B2 + B2-aug" \\
        --log-section "Ensemble ..."
"""

import argparse
import json
from pathlib import Path

from update_results import f, jpeg_label, metric_tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--row", required=True)
    ap.add_argument("--log-section", required=True)
    ap.add_argument("--results-md", default="results/results.md")
    args = ap.parse_args()

    r = {s: json.load(open(f"results/{args.name}_{s}.json")) for s in ("test_v1", "test_v2")}
    md = Path(args.results_md).read_text().splitlines()
    variants = [("max_map", "max of maps"), ("max_scores", "max of scores")]

    for key, label in variants:
        v1, v2 = r["test_v1"]["results"][key]["jpeg0"], r["test_v2"]["results"][key]["jpeg0"]
        v2j = r["test_v2"]["results"][key].get("jpeg2")
        prefix = f"| {args.row}, {label} |"
        row = (f"{prefix} {f(v1['auc'])} | {f(v1['pixel_iou'])} | {f(v2['auc'])} | {f(v2['pixel_iou'])} | "
               f"{f(v2j['auc']) if v2j else ''} |")
        idx = [i for i, l in enumerate(md) if l.startswith(prefix)]
        if len(idx) > 1:
            raise SystemExit(f"more than one row starting with '{prefix}'")
        if idx:
            md[idx[0]] = row
        else:  # insert after the last SegFormer / ensemble row of the main table
            last = max(i for i, l in enumerate(md) if l.startswith(("| SegFormer-B2", f"| {args.row},")))
            md.insert(last + 1, row)

    a, b = r["test_v1"]["ckpt_a"], r["test_v1"]["ckpt_b"]
    sec = ["", f"#### {args.log_section}", "",
           f"Model a = `{a}`, model b = `{b}`, no retraining. Ensemble map = pixel-wise max of the two probability "
           "maps (same sliding window as eval.py). Image score: **max of maps** = top-0.1% mean of the max map; "
           "**max of scores** = max of the two models' own scores. Pixel F1 / IoU are from the max map at 0.5 in both "
           "variants, so they differ only in AUC / AP. Test negatives: verified pairs; JPEG passes: q 60–95 with the "
           "same per-image seed as eval.py. Per-image scores: `results/" + args.name + "_*_per_image.csv`.", ""]
    for key, label in variants:
        sets = [(f"{s} {jpeg_label(k)}", v) for s in ("test_v1", "test_v2") for k, v in r[s]["results"][key].items()]
        sec += [f"**{label}**", ""] + metric_tables(sets) + [""]
    sec += ["Single models on the same pass (check against their eval.py runs; AUC / IoU):", "",
            "| set | model a | model b |", "|---|---|---|"]
    for s in ("test_v1", "test_v2"):
        for k in r[s]["results"]["model_a"]:
            ma, mb = r[s]["results"]["model_a"][k], r[s]["results"]["model_b"][k]
            sec.append(f"| {s} {jpeg_label(k)} | {f(ma['auc'])} / {f(ma['pixel_iou'])} | {f(mb['auc'])} / {f(mb['pixel_iou'])} |")
    md += sec
    Path(args.results_md).write_text("\n".join(md).rstrip("\n") + "\n")
    print("\n".join(sec))


if __name__ == "__main__":
    main()
