"""Write a trained model's test metrics into results/: a summary file and its row in the main table.

Reads results/<name>_test_v1.json and results/<name>_test_v2.json (from eval.py) and the
training history (<log_dir>/history.jsonl), then
- writes results/<name>_summary.md (overall, per source, JPEG, training curve);
- fills the row "| <row> |" of the main table in results/results.md.
Conclusions are not generated: they are written by hand in the log.

Usage:
    python src/update_results.py --name segformer_b2 --row "SegFormer-B2" --config configs/segformer_b2.yaml
"""

import argparse
import json
from pathlib import Path

import yaml

SOURCES = ["cord", "xfund", "sroie", "wildreceipt", "png_sources (cord+xfund)"]


def f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--row", required=True, help="first cell of the main-table row to fill")
    ap.add_argument("--config", required=True)
    ap.add_argument("--results-md", default="results/results.md")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    r1 = json.load(open(f"results/{args.name}_test_v1.json"))["results"]
    r2 = json.load(open(f"results/{args.name}_test_v2.json"))["results"]
    v1, v2 = r1["jpeg0"], r2["jpeg0"]
    v2j = r2.get("jpeg2")
    hist_path = Path(cfg["out"]["log_dir"]) / "history.jsonl"
    hist = [json.loads(l) for l in open(hist_path)] if hist_path.exists() else []

    lines = [f"# {args.row} — test results", "",
             f"Config: `{args.config}`. Checkpoint: best by val {cfg['val']['select']}. "
             "Negatives: verified pairs (`authentic`), v1.0.1 removals applied.", "",
             "| set | images | AUC | AP | pixel F1 | pixel IoU |", "|---|---|---|---|---|---|"]
    for label, s in [("test_v1", v1), ("test_v2", v2)] + ([("test_v2 after 2× JPEG", v2j)] if v2j else []):
        lines.append(f"| {label} | {s['n_forged']} + {s['n_authentic']} | {f(s['auc'])} | {f(s['ap'])} | "
                     f"{f(s['pixel_f1'])} | {f(s['pixel_iou'])} |")
    lines += ["", "By source (image AUC / pixel IoU):", "",
              "| source | v1 AUC | v1 IoU | v2 AUC | v2 IoU |" + (" v2 2×JPEG AUC | v2 2×JPEG IoU |" if v2j else ""),
              "|---|---|---|---|---|" + ("---|---|" if v2j else "")]
    for src in SOURCES:
        a, b = v1["by_source"].get(src, {}), v2["by_source"].get(src, {})
        row = f"| {src} | {f(a.get('auc'))} | {f(a.get('pixel_iou'))} | {f(b.get('auc'))} | {f(b.get('pixel_iou'))} |"
        if v2j:
            c = v2j["by_source"].get(src, {})
            row += f" {f(c.get('auc'))} | {f(c.get('pixel_iou'))} |"
        lines.append(row)
    if hist:
        lines += ["", "Training (val = full images, sliding window):", "",
                  "| epoch | train loss | val AUC | val AP | val IoU | best |", "|---|---|---|---|---|---|"]
        for h in hist:
            lines.append(f"| {h['epoch']} | {f(h['train_loss'], 4)} | {f(h.get('val_auc'))} | {f(h.get('val_ap'))} | "
                         f"{f(h.get('val_pixel_iou'))} | {'✓' if h.get('best') else ''} |")
    Path(f"results/{args.name}_summary.md").write_text("\n".join(lines) + "\n")

    # main table: | Model | v1 AUC | v1 IoU | v2 AUC | v2 IoU | v2 after 2x JPEG AUC |
    md = Path(args.results_md).read_text().splitlines()
    prefix = f"| {args.row} |"
    idx = [i for i, l in enumerate(md) if l.startswith(prefix)]
    if len(idx) != 1:
        raise SystemExit(f"expected exactly one row starting with '{prefix}', found {len(idx)}")
    md[idx[0]] = (f"{prefix} {f(v1['auc'])} | {f(v1['pixel_iou'])} | {f(v2['auc'])} | {f(v2['pixel_iou'])} | "
                  f"{f(v2j['auc']) if v2j else ''} |")
    Path(args.results_md).write_text("\n".join(md) + "\n")
    print("\n".join(lines))
    print("main table:", md[idx[0]])


if __name__ == "__main__":
    main()
