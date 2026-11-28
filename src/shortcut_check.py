"""Shortcut check: can forged vs authentic be told apart from metadata alone?

A logistic regression sees only file-level properties (size, resolution, PNG mode,
PNG metadata chunks, bytes per pixel) and, as a second feature set, a global JPEG
blockiness statistic. If AUC > 0.7 the benchmark leaks the label through the file
container, and a CNN would happily learn that instead of the forgery traces.

Run after build_splits.py:
    python src/shortcut_check.py
Writes results/shortcut_check.json and prints a markdown table.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
META = ["width", "height", "aspect", "log_pixels", "log_file_size", "bytes_per_pixel",
        "mode_rgb", "mode_rgba", "mode_l", "has_png_info"]
META_BLOCK = META + ["blockiness"]


def features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["width"], f["height"] = df["width"], df["height"]
    f["aspect"] = df["width"] / df["height"]
    f["log_pixels"] = np.log(df["width"] * df["height"])
    f["log_file_size"] = np.log(df["file_size"])
    f["bytes_per_pixel"] = df["file_size"] / (df["width"] * df["height"])
    for m in ("RGB", "RGBA", "L"):
        f[f"mode_{m.lower()}"] = (df["mode"] == m).astype(float)
    f["has_png_info"] = df["png_info_keys"].fillna("").ne("").astype(float)
    f["blockiness"] = df["blockiness"]
    return f


def models():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        # sensitivity check: a non-linear model finds threshold-type shortcuts logreg misses
        "gbm": lambda: HistGradientBoostingClassifier(random_state=SEED),
    }


def eval_set(df, paths_pos, paths_neg):
    sub = df.set_index("path")
    pos = sub.loc[sorted(set(paths_pos))].assign(y=1)
    neg = sub.loc[sorted(set(paths_neg))].assign(y=0)
    return pd.concat([pos, neg])


def grouped_cv_auc(d, cols, make):
    """AUC from 5-fold CV inside one set, folds grouped by document."""
    X, y, g = features(d)[cols].to_numpy(), d["y"].to_numpy(), d["doc_id"].to_numpy()
    pred = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(X, y, g):
        pred[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pred)


def main():
    df = pd.read_csv("data/index.csv")
    splits = json.load(open("data/splits.json"))

    s = splits
    # "authentic" = verified pairs (negatives of trained models); the rest is for comparison
    train = eval_set(df, s["train"]["forged"], s["train"]["authentic"])
    tests = {
        "v1_test": eval_set(df, s["test_v1"]["forged"], s["test_v1"]["authentic"]),
        "v1_test_official": eval_set(df, s["test_v1"]["forged"], s["test_v1"]["authentic_official"]),
        "v2_test": eval_set(df, s["test_v2"]["forged"], s["test_v2"]["authentic"]),
        "v2_test_v1_proxy": eval_set(df, s["test_v2"]["forged"], s["test_v2"]["authentic_v1_proxy"]),
        "v2_all_zero_shot": eval_set(df, s["v2_all_zero_shot"]["forged"], s["v2_all_zero_shot"]["authentic"]),
        "train_unverified": eval_set(df, s["train"]["forged"], s["train"]["authentic_unverified"]),
    }

    results = []
    for fs_name, cols in (("meta", META), ("meta+blockiness", META_BLOCK)):
        for m_name, make in models().items():
            clf = make().fit(features(train)[cols].to_numpy(), train["y"].to_numpy())
            row = {"features": fs_name, "model": m_name,
                   "train_cv": grouped_cv_auc(train, cols, make)}
            for t_name, t in tests.items():
                p = clf.predict_proba(features(t)[cols].to_numpy())[:, 1]
                row[f"{t_name}"] = roc_auc_score(t["y"], p)
                row[f"{t_name}_cv"] = grouped_cv_auc(t, cols, make)  # shortcut inside the test set itself
            results.append(row)

    # single-feature AUCs (direction-free: max(auc, 1-auc)) on each test set
    single = {}
    for t_name, t in {"train": train, **tests}.items():
        f = features(t)
        single[t_name] = {c: round(max(a, 1 - a), 3) for c in META_BLOCK
                          if f[c].nunique() > 1 for a in [roc_auc_score(t["y"], f[c])]}

    sizes = {k: {"forged": int(v.y.sum()), "authentic": int((1 - v.y).sum())} for k, v in {"train": train, **tests}.items()}
    out = {"seed": SEED, "sizes": sizes, "results": results, "single_feature_auc": single}
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/shortcut_check.json", "w"), indent=1)

    print("sizes:", sizes)
    cols = ["features", "model", "train_cv"] + [k for k in results[0] if k.startswith(("v1", "v2", "train_unv"))]
    print(pd.DataFrame(results)[cols].round(3).to_markdown(index=False))
    print("\nsingle-feature AUC:")
    print(pd.DataFrame(single).round(3).to_markdown())


if __name__ == "__main__":
    main()
