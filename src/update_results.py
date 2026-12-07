"""Write a trained model's test metrics into results/: a summary file, its row in the main table
and (optionally) a section of the current log entry.

Reads results/<name>_test_v1.json and results/<name>_test_v2.json (from eval.py, any JPEG levels),
optional extra evaluations (--extra label=results/x.json, e.g. other negatives) and the training
history (<log_dir>/history.jsonl), then
- writes results/<name>_summary.md (overall, per source, every JPEG level, training curve);
- fills the row "| <row> |" of the main table in results/results.md;
- with --log-section TITLE: appends "#### TITLE" with the same tables to the end of results.md
  (the newest log entry is the last section of the file).
Conclusions are not generated: they are written by hand in the log.

Usage:
    python src/update_results.py --name segformer_b2 --row "SegFormer-B2" --config configs/segformer_b2.yaml
"""

import argparse
import json
from pathlib import Path

import yaml

SOURCES = ["cord", "xfund", "sroie", "wildreceipt", "png_sources (cord+xfund)"]
SRC_LABEL = {"cord": "CORD (PNG)", "xfund": "XFUND (PNG)", "sroie": "SROIE (JPEG)",
             "wildreceipt": "WildReceipt (JPEG)", "png_sources (cord+xfund)": "CORD + XFUND"}


def f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def jpeg_label(key):
    n = int(key.replace("jpeg", ""))
    return "clean" if n == 0 else f"{n}× JPEG"


def metric_tables(sets):
    """sets: list of (label, summary dict with by_source). Overall table + per-source AUC / IoU."""
    lines = ["| set | images | AUC | AP | pixel F1 | pixel IoU |", "|---|---|---|---|---|---|"]
    for label, s in sets:
        lines.append(f"| {label} | {s['n_forged']} + {s['n_authentic']} | {f(s['auc'])} | {f(s['ap'])} | "
                     f"{f(s['pixel_f1'])} | {f(s['pixel_iou'])} |")
    lines += ["", "By source (AUC / IoU):", "",
              "| source | " + " | ".join(l for l, _ in sets) + " |", "|---|" + "---|" * len(sets)]
    for src in SOURCES:
        cells = []
        for _, s in sets:
            b = s.get("by_source", {}).get(src, {})
            cells.append(f"{f(b.get('auc'))} / {f(b.get('pixel_iou'))}")
        lines.append(f"| {SRC_LABEL[src]} | " + " | ".join(cells) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--row", required=True, help="first cell of the main-table row to fill")
    ap.add_argument("--config", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="label=path.json (eval.py output, clean pass)")
    ap.add_argument("--log-section", default=None, help="append these tables to results.md as '#### <title>'")
    ap.add_argument("--results-md", default="results/results.md")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    r1 = json.load(open(f"results/{args.name}_test_v1.json"))["results"]
    r2 = json.load(open(f"results/{args.name}_test_v2.json"))["results"]
    v1, v2 = r1["jpeg0"], r2["jpeg0"]
    v2j = r2.get("jpeg2")
    sets = [(f"test_v1 {jpeg_label(k)}", s) for k, s in r1.items()] + \
           [(f"test_v2 {jpeg_label(k)}", s) for k, s in r2.items()]
    for e in args.extra:
        label, path = e.split("=", 1)
        sets.append((label, json.load(open(path))["results"]["jpeg0"]))
    hist_path = Path(cfg["out"]["log_dir"]) / "history.jsonl"
    hist = [json.loads(l) for l in open(hist_path)] if hist_path.exists() else []
    dc = cfg["data"]
    neg = dc.get("negatives") or "authentic"
    best = next((h for h in reversed(hist) if h.get("best")), None)

    head = (f"Config `{args.config}`: backbone {cfg['backbone']}, SRM branch {'on' if cfg['use_noise'] else 'off'}, "
            f"degradation augmentations {'on' if dc['degrade'] else 'off'}, train negatives `{neg}`"
            f"{' (verified pairs)' if neg == 'authentic' else ''}, val negatives `{dc.get('val_negatives') or 'authentic'}`. "
            f"{cfg['train']['epochs']} epochs, seed {cfg['seed']}. Best checkpoint by val {cfg['val']['select']}"
            + (f" = epoch {best['epoch']} (val AUC {f(best.get('val_auc'))}, IoU {f(best.get('val_pixel_iou'))})" if best else "")
            + ". Test negatives: verified pairs (`authentic`) unless the set name says otherwise. "
              "JPEG passes: q 60–95 with a per-image seed, the same for every model.")
    tables = metric_tables(sets)
    lines = [f"# {args.row} — test results", "", head, ""] + tables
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
    if args.log_section:
        md += ["", f"#### {args.log_section}", "", head,
               f"Per-image scores and the training curve: `results/{args.name}_*`, `results/{args.name}_summary.md`.", ""]
        md += tables
    Path(args.results_md).write_text("\n".join(md).rstrip("\n") + "\n")
    print("\n".join(lines))
    print("main table:", md[idx[0]])


if __name__ == "__main__":
    main()
