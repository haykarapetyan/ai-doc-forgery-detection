"""Paired bootstrap over source documents: 95% intervals for AUC and pixel IoU, and for model differences.

Only the saved per-image CSVs are used (no inference). One resample = draw the test documents (doc_id from
data/index.csv) with replacement; every image of a drawn document enters with the multiplicity of that
document (forgeries and their verified negatives belong to the same document, so they stay together).
The same 1000 resamples are used for every model, split and JPEG level, so differences are paired.

Point estimate = the full test set; interval = 2.5 / 97.5 percentiles of the resamples. AUC is computed
with the multiplicities as sample weights, IoU is the weighted mean over forged images.
This captures test-set sampling noise only: training-seed variance is not included (one run per model).

    python src/bootstrap.py           # results/final/bootstrap.md, bootstrap_ci.csv, main_table.md with CI columns

Needs data/pairs.csv and the metadata.jsonl of both versions (sources), not the images.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import final_report as fr  # noqa: E402

N_BOOT = 1000
SEED = 0
JPEGS = (0, 2)
NAME = {"trufor": "TruFor zero-shot", "b2": "A = SegFormer-B2", "b2_aug": "B = B2 + aug",
        "b2_srm_aug": "B2 + SRM + aug", "ensemble": "ensemble (max of A and B maps)"}
DIFFS = [("b2_aug", "trufor"), ("ensemble", "b2_aug"), ("b2", "b2_aug")]  # (x, y): x − y


def doc_ids(runs: pd.DataFrame) -> pd.Series:
    """path -> doc_id for the test images. data/index.csv (from build_splits.py) is not in git, so the
    test subset is saved to results/final/test_doc_ids.csv and used when the index is absent."""
    saved = fr.OUT / "test_doc_ids.csv"
    if Path("data/index.csv").exists():
        idx = pd.read_csv("data/index.csv", usecols=["path", "doc_id"])
        idx[idx.path.isin(runs.path)].sort_values("path").to_csv(saved, index=False)
    return pd.read_csv(saved).set_index("path").doc_id


def metrics(label, score, iou, w):
    keep = w > 0
    auc = roc_auc_score(label[keep], score[keep], sample_weight=w[keep])
    f = keep & (label == 1)
    return auc, np.average(iou[f], weights=w[f])


def run(runs: pd.DataFrame, docs_of: pd.Series):
    rng = np.random.default_rng(SEED)
    point, boot = {}, {}
    for split in ("test_v1", "test_v2"):
        d = runs[runs.split == split]
        docs = np.sort(d.path.map(docs_of).unique())
        # one count vector per resample, shared by all models and JPEG levels of this split
        counts = np.stack([np.bincount(rng.integers(0, len(docs), len(docs)), minlength=len(docs)) for _ in range(N_BOOT)])
        for (m, n), g in d[d.jpeg.isin(JPEGS)].groupby(["model", "jpeg"]):
            g = g.sort_values("path")
            di = np.searchsorted(docs, g.path.map(docs_of).values)
            lab, sc, iou = g.label.values, g.score.values, g.iou.fillna(0).values
            point[(split, m, n)] = metrics(lab, sc, iou, np.ones(len(g)))
            boot[(split, m, n)] = np.array([metrics(lab, sc, iou, c[di]) for c in counts])
            assert (g.path.values == np.sort(d[(d.model == "b2") & (d.jpeg == n)].path.values)).all(), "unpaired image sets"
    return point, boot


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return lo, hi


def write(point, boot, n_docs):
    rows = []
    for (split, m, n), (auc, iou) in point.items():
        b = boot[(split, m, n)]
        rows.append({"kind": "model", "split": split, "jpeg": n, "model": m, "auc": auc, "auc_lo": ci(b[:, 0])[0],
                     "auc_hi": ci(b[:, 0])[1], "iou": iou, "iou_lo": ci(b[:, 1])[0], "iou_hi": ci(b[:, 1])[1]})
    for split in ("test_v1", "test_v2"):
        for n in JPEGS:
            for x, y in DIFFS:
                if (split, x, n) not in point or (split, y, n) not in point:
                    continue
                dp = np.subtract(point[(split, x, n)], point[(split, y, n)])
                db = boot[(split, x, n)] - boot[(split, y, n)]
                rows.append({"kind": "diff", "split": split, "jpeg": n, "model": f"{x} - {y}",
                             "auc": dp[0], "auc_lo": ci(db[:, 0])[0], "auc_hi": ci(db[:, 0])[1], "p_auc_le0": (db[:, 0] <= 0).mean(),
                             "iou": dp[1], "iou_lo": ci(db[:, 1])[0], "iou_hi": ci(db[:, 1])[1], "p_iou_le0": (db[:, 1] <= 0).mean()})
    t = pd.DataFrame(rows)
    t.to_csv(fr.OUT / "bootstrap_ci.csv", index=False, float_format="%.6f")

    def fmt(r, k):
        return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"

    def sig(r, k):
        return "" if r[k + "_lo"] > 0 or r[k + "_hi"] < 0 else " (CI contains 0)"

    md = ["# Paired bootstrap over documents: 95% intervals", "",
          f"{N_BOOT} resamples of the test **documents** (not images) with replacement, seed {SEED}; "
          f"test_v1: {n_docs['test_v1']} documents, test_v2: {n_docs['test_v2']}. Every image of a drawn document enters "
          "with that document's multiplicity, so a forgery and its verified negative stay together. The same resamples are "
          "used for all models and JPEG levels (paired). Interval = 2.5 / 97.5 percentiles; point = full test set. "
          "JPEG: 2 passes, q 60–95, the same per-image qualities for all models.", "",
          "**Only test-set noise is covered.** Each model was trained once (one seed): the spread over training seeds was not "
          "estimated and can be of the same order or larger, especially after JPEG.", ""]
    for split in ("test_v1", "test_v2"):
        md += [f"## {split}: AUC and pixel IoU, 95% CI", "", "| model | AUC clean | AUC 2× JPEG | IoU clean | IoU 2× JPEG |", "|---|---|---|---|---|"]
        for m in fr.MODELS:
            cells = []
            for k in ("auc", "iou"):
                for n in JPEGS:
                    r = t[(t.kind == "model") & (t.split == split) & (t.model == m) & (t.jpeg == n)]
                    cells.append(fmt(r.iloc[0], k) if len(r) else "not run")
            md.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["## Differences (paired), 95% CI", "",
           "x − y; `P(≤0)` = share of resamples where x is not better than y (one-sided bootstrap p-value).", "",
           "| set | JPEG | difference | ΔAUC [95% CI] | P(ΔAUC≤0) | ΔIoU [95% CI] | P(ΔIoU≤0) |", "|---|---|---|---|---|---|---|"]
    lbl = {"b2_aug - trufor": "B − TruFor", "ensemble - b2_aug": "ensemble − B", "b2 - b2_aug": "A − B"}
    for _, r in t[t.kind == "diff"].iterrows():
        md.append(f"| {r.split} | {'clean' if r.jpeg == 0 else '2×'} | {lbl[r.model]} | {fmt(r, 'auc')}{sig(r, 'auc')} | "
                  f"{r.p_auc_le0:.3f} | {fmt(r, 'iou')}{sig(r, 'iou')} | {r.p_iou_le0:.3f} |")
    md += ["", "B − TruFor on test_v1 exists only for clean images: TruFor was not run on test_v1 after JPEG.", ""]
    (fr.OUT / "bootstrap.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return t


if __name__ == "__main__":
    runs = fr.load_runs()
    doc = doc_ids(runs)
    assert runs.path.map(doc).notna().all(), "test image without doc_id"
    n_docs = {s: runs[runs.split == s].path.map(doc).nunique() for s in ("test_v1", "test_v2")}
    point, boot = run(runs, doc)
    write(point, boot, n_docs)
    fr.main_table(runs)  # re-writes main_table.md with the CI columns from bootstrap_ci.csv
    print((fr.OUT / "bootstrap.md").read_text(encoding="utf-8"))
