"""Recompute TruFor zero-shot metrics on the corrected test splits without re-running TruFor.

The per-image scores saved by eval_trufor.py (results/trufor_zero_shot_<split>_per_image.csv)
are filtered to the images that are still in data/splits.json (after apply_v1_errata.py)
and summarised overall, for non-tiled images and per source dataset.

Usage:
    python src/recompute_trufor.py            # writes results/trufor_zero_shot_<split>_v1errata.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import by_source  # noqa: E402
from dataset import load_split  # noqa: E402


def main():
    for split in ("test_v1", "test_v2"):
        df = pd.read_csv(f"results/trufor_zero_shot_{split}_per_image.csv")
        keep = {p for p, _ in load_split(split)}
        dropped = df[~df.path.isin(keep)]
        missing = keep - set(df.path)
        df = df[df.path.isin(keep)]
        report = {
            "split": split, "negatives": "authentic (verified pairs), v1.0.1 removals applied",
            "dropped": {"forged": int((dropped.label == 1).sum()), "authentic": int((dropped.label == 0).sum())},
            "missing_from_csv": len(missing),
            "detection_score (det)": by_source.table(df, "det"),
            "map_topk": by_source.table(df, "map_topk")["all"],
            "not_tiled (det)": by_source.metrics(df[df.n_tiles == 0], "det"),
        }
        out = f"results/trufor_zero_shot_{split}_v1errata.json"
        json.dump(report, open(out, "w"), indent=1)
        a = report["detection_score (det)"]
        print(f"{split}: dropped {report['dropped']}, missing {len(missing)} -> {out}")
        for k, v in a.items():
            if isinstance(v, dict):
                print(f"  {k:26s} n={v['n_forged']}+{v['n_authentic']} AUC {v['auc']:.3f} AP {v['ap']:.3f} "
                      f"IoU {v['pixel_iou']:.3f} F1 {v['pixel_f1']:.3f}")
            else:
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
