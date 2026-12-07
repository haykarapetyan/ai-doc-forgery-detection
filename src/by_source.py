"""Image-level and pixel-level metrics per source dataset (CORD, XFUND, SROIE, WildReceipt).

Source of a forgery: metadata.jsonl of its version. Source of a negative: the source of
the forgery it is paired with in data/pairs.csv (a verified negative is the same page),
so every image of a test split gets a source without joining on index.csv.

Library:  add_source(df) -> df with a "source" column; table(df, score_col) -> per-source metrics
CLI:      python src/by_source.py results/trufor_zero_shot_test_v2_per_image.csv --score det
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOTS = {"v1": "data/raw/aiforge_v1", "v2": "data/raw/aiforge_v2"}
SOURCES = ["cord", "xfund", "sroie", "wildreceipt"]


def forged_sources() -> dict:
    out = {}
    for root in ROOTS.values():
        for line in open(Path(root) / "metadata.jsonl", encoding="utf8"):
            r = json.loads(line)
            out[f"{root}/{r['image']}"] = r["source_dataset"].lower()
    return out


def add_source(df: pd.DataFrame, pairs_csv: str = "data/pairs.csv") -> pd.DataFrame:
    src = forged_sources()
    pairs = pd.read_csv(pairs_csv)
    for f, a in zip(pairs.forged, pairs.authentic):
        if f in src:
            src.setdefault(a, src[f])
    df = df.copy()
    df["source"] = df["path"].map(src)
    # unverified v1 authentics are not in pairs.csv, but their file name starts with the source
    prefix = df["path"].map(lambda p: Path(p).name.split("_")[0].lower())
    df["source"] = df["source"].fillna(prefix.where(prefix.isin(SOURCES)))
    return df


def metrics(d: pd.DataFrame, score_col: str, iou_col: str = "iou", f1_col: str = "f1") -> dict:
    two = d.label.nunique() == 2
    fo = d[d.label == 1]
    return {
        "n_forged": int(len(fo)), "n_authentic": int((d.label == 0).sum()),
        "auc": float(roc_auc_score(d.label, d[score_col])) if two else None,
        "ap": float(average_precision_score(d.label, d[score_col])) if two else None,
        "pixel_f1": float(fo[f1_col].mean()) if len(fo) else None,
        "pixel_iou": float(fo[iou_col].mean()) if len(fo) else None,
    }


def table(df: pd.DataFrame, score_col: str, **kw) -> dict:
    df = df if "source" in df else add_source(df)
    out = {"all": metrics(df, score_col, **kw)}
    for s in SOURCES:
        d = df[df.source == s]
        if len(d):
            out[s] = metrics(d, score_col, **kw)
    out["png_sources (cord+xfund)"] = metrics(df[df.source.isin(["cord", "xfund"])], score_col, **kw)
    out["unknown_source"] = int(df.source.isna().sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("per_image_csv")
    ap.add_argument("--score", default="score")
    args = ap.parse_args()
    t = table(pd.read_csv(args.per_image_csv), args.score)
    for k, v in t.items():
        print(k, v if not isinstance(v, dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
