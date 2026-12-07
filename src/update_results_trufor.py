"""Write TruFor zero-shot after JPEG re-compression into results/results.md.

Reads results/trufor_zero_shot_test_v2_jpeg<n>.json (eval_trufor.py --jpeg n) and the clean
reference results/trufor_zero_shot_test_v2_v1errata.json; fills the "v2 after 2x JPEG AUC" cell of
the "TruFor zero-shot (reproduced" row and appends a "#### <title>" section with the tables.

    python src/update_results_trufor.py --jpeg 1 2 --log-section "2. TruFor zero-shot after JPEG"
"""

import argparse
import json
from pathlib import Path

from update_results import f, metric_tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jpeg", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--log-section", required=True)
    ap.add_argument("--results-md", default="results/results.md")
    args = ap.parse_args()

    clean = json.load(open("results/trufor_zero_shot_test_v2_v1errata.json"))["detection_score (det)"]
    sets = [("test_v2 clean", dict(clean["all"], by_source=clean))]
    meta = []
    for n in args.jpeg:
        r = json.load(open(f"results/trufor_zero_shot_test_v2_jpeg{n}.json"))
        sets.append((f"test_v2 {n}× JPEG", dict(r["all"], by_source=r["by_source (det)"])))
        meta.append(f"{n}×: {r['seconds'] / 60:.0f} min, tiled {r['n_tiled']['forged']} + {r['n_tiled']['authentic']}")

    md = Path(args.results_md).read_text().splitlines()
    idx = [i for i, l in enumerate(md) if l.startswith("| TruFor zero-shot (reproduced")]
    if len(idx) != 1:
        raise SystemExit(f"expected one TruFor reproduced row, found {len(idx)}")
    j2 = dict(sets).get("test_v2 2× JPEG")
    if j2:
        cells = md[idx[0]].rstrip().rstrip("|").split("|")
        cells[-1] = f" {f(j2['auc'])} "
        md[idx[0]] = "|".join(cells) + "|"
    md += ["", f"#### {args.log_section}", "",
           "TruFor zero-shot (official weights, same tiling as on 2026-11-30), test_v2 with verified negatives, "
           "re-compressed with the same per-image JPEG qualities as our models (`eval_trufor.py --jpeg n`, seed 0). "
           "AUC from TruFor's detection score, IoU at 0.5. Clean row = the 2026-12-03 numbers. "
           + "; ".join(meta) + ".", ""]
    md += metric_tables(sets)
    Path(args.results_md).write_text("\n".join(md).rstrip("\n") + "\n")
    print("\n".join(metric_tables(sets)))
    print("main table:", md[idx[0]])


if __name__ == "__main__":
    main()
