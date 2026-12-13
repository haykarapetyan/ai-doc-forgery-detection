"""Final tables, figures and error analysis from the saved per-image CSVs (no inference, no training).

Writes to results/final/:
  main_table.md / main_table.csv      AUC and IoU, test_v1 / test_v2, clean and after 1/2/3 JPEG passes
  degradation_test_v2.png             AUC and IoU on test_v2 vs number of JPEG passes
  by_source_test_v2.png               IoU on test_v2 per source, clean and after 2x JPEG
  ablation_unverified.md              short summary of the unverified-negatives ablation
  error_analysis.md + err_*.png/.csv  WildReceipt error analysis (model B = B2 + aug, and the ensemble)
  test_forgeries_features.csv         mask area, bbox height, resolution, generator of every test forgery

    python src/final_report.py
"""

import json
import warnings
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="An input array is constant")
import matplotlib.pyplot as plt  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).parent))
import by_source  # noqa: E402

R = Path("results")
OUT = R / "final"
SOURCES = ["cord", "xfund", "sroie", "wildreceipt"]
SRC_NAME = {"cord": "CORD", "xfund": "XFUND", "sroie": "SROIE", "wildreceipt": "WildReceipt"}

# model key -> (display name, colour, marker). TruFor is the external baseline: neutral grey.
MODELS = {
    "trufor": ("TruFor zero-shot", "#7f7f7f", "s"),
    "b2": ("SegFormer-B2", "#257de0", "o"),
    "b2_aug": ("B2 + aug", "#f47230", "^"),
    "b2_srm_aug": ("B2 + SRM + aug", "#00b894", "D"),
    "ensemble": ("Ensemble B2 + B2-aug", "#ee7fac", "v"),
}
HIGH_SCORE = 0.5  # image score threshold for "the model says forged"
LOW_IOU = 0.1     # IoU below this = the field is not localised


def load_runs() -> pd.DataFrame:
    """Long table: model, split, jpeg, path, label, score, iou (iou only for forgeries).

    B2 and B2 + aug are taken from the ensemble pass (columns *_a / *_b): it covers all four JPEG levels
    on both test sets, and its single-model numbers match the eval.py runs (results.md, 2026-12-08).
    """
    parts = []
    for split in ("test_v1", "test_v2"):
        for n in range(4):
            e = pd.read_csv(R / f"ensemble_b2_b2aug_{split}_jpeg{n}_per_image.csv")
            for key, s, i in (("b2", "score_a", "iou_a"), ("b2_aug", "score_b", "iou_b"), ("ensemble", "score_max_map", "iou")):
                parts.append(e[["path", "label"]].assign(model=key, split=split, jpeg=n, score=e[s], iou=e[i]))
            s = pd.read_csv(R / f"segformer_b2_srm_aug_{split}_jpeg{n}_per_image.csv")
            parts.append(s[["path", "label", "score", "iou"]].assign(model="b2_srm_aug", split=split, jpeg=n))
            f = R / (f"trufor_zero_shot_{split}" + (f"_jpeg{n}" if n else "") + "_per_image.csv")
            if f.exists():  # TruFor: test_v1 clean, test_v2 clean / 1x / 2x only
                t = pd.read_csv(f)
                t = t[t.path.isin(e.path)]  # same image set as our models (test_v1: after the v1.0.1 removals)
                parts.append(t[["path", "label", "iou"]].assign(model="trufor", split=split, jpeg=n, score=t["det"]))
    d = pd.concat(parts, ignore_index=True)
    d.loc[d.label == 0, "iou"] = np.nan
    return by_source.add_source(d)


def summary(d: pd.DataFrame) -> pd.Series:
    fo = d[d.label == 1]
    return pd.Series({"auc": roc_auc_score(d.label, d.score), "iou": fo.iou.mean(),
                      "n_forged": len(fo), "n_authentic": int((d.label == 0).sum())})


# ---------------------------------------------------------------- 1a: main table
def main_table(runs):
    t = runs.groupby(["model", "split", "jpeg"]).apply(summary, include_groups=False).reset_index()
    t.to_csv(OUT / "main_table.csv", index=False, float_format="%.4f")
    # 95% intervals from the document bootstrap (src/bootstrap.py), if it has been run
    ci_file = OUT / "bootstrap_ci.csv"
    ci = pd.read_csv(ci_file) if ci_file.exists() else None
    ci_cols = (0, 2) if ci is not None else ()
    lines = ["# Main table: AUC / pixel IoU, clean and after n JPEG passes (q 60–95, same per-image qualities for all models)", ""]
    for split, n_txt in (("test_v1", "781 forged + 623 verified authentic"), ("test_v2", "613 forged + 613 verified authentic")):
        head = ["model", "clean", "1× JPEG", "2× JPEG", "3× JPEG"] + [f"95% CI {'clean' if n == 0 else '2× JPEG'}" for n in ci_cols]
        lines += [f"## {split} ({n_txt})", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for m, (name, *_ ) in MODELS.items():
            cells = []
            for n in range(4):
                r = t[(t.model == m) & (t.split == split) & (t.jpeg == n)]
                cells.append(f"{r.auc.iloc[0]:.3f} / {r.iou.iloc[0]:.3f}" if len(r) else "not run")
            for n in ci_cols:
                r = ci[(ci.kind == "model") & (ci.model == m) & (ci.split == split) & (ci.jpeg == n)]
                cells.append(f"[{r.auc_lo.iloc[0]:.3f}, {r.auc_hi.iloc[0]:.3f}] / [{r.iou_lo.iloc[0]:.3f}, {r.iou_hi.iloc[0]:.3f}]"
                             if len(r) else "—")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Ensemble = pixel-wise max of the B2 and B2 + aug maps, image score = top-0.1% mean of the max map.",
              "TruFor was not run on test_v1 after JPEG, nor on test_v2 after 3× JPEG.",
              "TruFor is restricted to the same images as our models (test_v1 after the v1.0.1 removals). "
              "All numbers are recomputed from the per-image CSVs."]
    if ci is not None:
        lines += ["", "95% CI: paired bootstrap over test documents (1000 resamples, seed 0), AUC / IoU; see bootstrap.md. "
                  "Test-set noise only: each model was trained once, training-seed variance is not included."]
    (OUT / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return t


# ---------------------------------------------------------------- 1b: degradation curve
def plot_degradation(t):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, label in ((axes[0], "auc", "image-level AUC"), (axes[1], "iou", "pixel IoU (forged images, threshold 0.5)")):
        for m, (name, c, mk) in MODELS.items():
            r = t[(t.model == m) & (t.split == "test_v2")].sort_values("jpeg")
            ax.plot(r.jpeg, r[metric], color=c, marker=mk, lw=2, ms=7, label=name)
        ax.set_xticks(range(4))
        ax.set_xlabel("number of JPEG re-compressions (q 60–95)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].axhline(0.5, color="black", lw=0.8, ls=":")
    axes[0].text(3, 0.505, "chance", ha="right", va="bottom", fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("test_v2 (unseen generator GPT-Image-2): metrics vs JPEG re-compression. TruFor: 0–2 passes only", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "degradation_test_v2.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 1c: per-source IoU
def plot_by_source(runs):
    models = ["trufor", "b2", "b2_aug", "ensemble"]
    d = runs[(runs.split == "test_v2") & (runs.label == 1) & runs.jpeg.isin([0, 2]) & runs.model.isin(models)]
    g = d.groupby(["model", "jpeg", "source"]).iou.mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    w = 0.2
    for ax, n in zip(axes, (0, 2)):
        for k, m in enumerate(models):
            name, c, _ = MODELS[m]
            vals = [g.get((m, n, s), np.nan) for s in SOURCES]
            bars = ax.bar(np.arange(4) + (k - 1.5) * w, vals, w * 0.9, color=c, label=name)
            ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
        ax.set_xticks(range(4), [SRC_NAME[s] + ("\n(PNG)" if s in ("cord", "xfund") else "\n(JPEG)") for s in SOURCES])
        ax.set_title("clean" if n == 0 else "after 2× JPEG", fontsize=10)
        ax.set_xlabel("source dataset")
        ax.grid(axis="y", alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("mean pixel IoU on forged images")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    n = d[(d.model == "b2") & (d.jpeg == 0)].groupby("source").size()
    fig.suptitle("test_v2: pixel IoU by source (forged images: " + ", ".join(f"{SRC_NAME[s]} {n[s]}" for s in SOURCES) + ")", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "by_source_test_v2.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 1d: ablation summary
def ablation():
    def cell(name, jpeg="jpeg0"):
        r = json.load(open(R / f"{name}.json"))["results"][jpeg]
        return f"{r['auc']:.3f} / {r['pixel_iou']:.3f}"

    rows = [(f"B2, {neg}", [cell(f"{p}_test_v1"), cell(f"{p}_test_v2"), cell(f"{p}_test_v2", "jpeg2"),
                             cell(f"{p}_test_v1_official"), cell(f"{p}_test_v2_v1proxy")])
            for neg, p in (("verified pairs", "segformer_b2"), ("unverified negatives", "segformer_b2_unverified"))]
    lines = ["# Ablation: unverified negatives instead of verified pairs (SegFormer-B2, no augmentations)", "",
             "Question: with v1 authentic files as negatives (for SROIE / WildReceipt they come from another JPEG decoder than the "
             "forgery), does the model learn the decoder shortcut instead of the edit?", "",
             "| model (train negatives) | test_v1 clean | test_v2 clean | test_v2 2× JPEG | test_v1, official negatives | test_v2, v1-proxy negatives |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {name} | " + " | ".join(c) + " |" for name, c in rows]
    lines += ["", "AUC / IoU, from results/segformer_b2[_unverified]_test_*.json. Test negatives are verified pairs unless the column says otherwise.", "",
              "**Conclusion.** The two models are within 0.01 AUC and 0.006 IoU on every test set, including the unverified-negative "
              "test sets where a decoder shortcut would show up as a higher AUC. So with mask supervision on 512² patches the model "
              "did not learn the decoder shortcut: the loss on the field makes it look at the edited region, and the decoder "
              "difference is spread over the whole page. Verified pairs remain the cleaner protocol (they rule the shortcut out by "
              "construction), but they are not what makes the model work. Neither variant survives JPEG re-compression "
              "(2× JPEG: AUC ~0.55); only the degradation augmentations fix that."]
    (OUT / "ablation_unverified.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 2: error analysis
def forgery_features() -> pd.DataFrame:
    """Mask area, bbox height and resolution of every test forgery (read from the mask files)."""
    f = OUT / "test_forgeries_features.csv"
    if f.exists():
        return pd.read_csv(f)
    rows = []
    for v in ("v1", "v2"):
        root = Path(f"data/raw/aiforge_{v}")
        for line in open(root / "metadata.jsonl", encoding="utf8"):
            r = json.loads(line)
            if r["split"] != "testing":
                continue
            m = cv2.imread(str(root / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127
            ys, xs = np.nonzero(m)
            h, w = m.shape
            rows.append({"path": f"{root}/{r['image']}", "version": v, "spec_id": r["spec_id"], "generator": r["assigned_tool"],
                         "field": r["field_name"], "img_h": h, "img_w": w, "mp": h * w / 1e6, "mask_px": int(m.sum()),
                         "mask_frac": m.sum() / (h * w), "bbox_h": int(np.ptp(ys) + 1) if len(ys) else 0,
                         "bbox_w": int(np.ptp(xs) + 1) if len(xs) else 0,
                         "bbox_meta": json.dumps(r["bbox_xyxy"])})
    d = pd.DataFrame(rows)
    d.to_csv(f, index=False)
    return d


BINS = {  # chosen from the quantiles of the test forgeries (WildReceipt fields are 12–35 px high, images 0.1–0.8 MP)
    "bbox_h": ([0, 15, 20, 30, 45, 1e9], ["<15", "15–20", "20–30", "30–45", "≥45"], "bbox height, px"),
    "mask_frac": ([0, 0.003, 0.008, 0.015, 0.03, 1], ["<0.3%", "0.3–0.8%", "0.8–1.5%", "1.5–3%", "≥3%"], "mask area, % of image"),
    "mp": ([0, 0.15, 0.3, 1, 3, 1e9], ["<0.15", "0.15–0.3", "0.3–1", "1–3", "≥3"], "image size, MP"),
}


def rho(d, c):
    r = d.iou.corr(d[c], method="spearman")
    return "— (constant)" if pd.isna(r) else f"{r:+.2f}"


def pct(x):
    return "—" if pd.isna(x) else f"{x:.0%}"


def binned(d, col):
    edges, labels, _ = BINS[col]
    b = pd.cut(d[col], edges, labels=labels, right=False)
    g = d.groupby(b, observed=False).iou
    return pd.DataFrame({"n": g.size(), "iou": g.mean(), "miss": d.assign(m=d.iou < LOW_IOU).groupby(b, observed=False).m.mean()})


def error_analysis(runs, feat):
    fo = runs[(runs.label == 1) & runs.model.isin(["b2_aug", "ensemble", "trufor", "b2"])].merge(feat, on="path")
    md = ["# Error analysis: why WildReceipt is the weakest source on test_v2", "",
          f"Models: **B** = SegFormer-B2 + degradation aug, **ensemble** = max of B2 and B2 + aug maps. "
          f"Clean and after 2× JPEG. IoU at threshold 0.5. A field counts as *not localised* when IoU < {LOW_IOU}; "
          f"the document counts as *flagged* when its image score ≥ {HIGH_SCORE}. All numbers from the saved per-image CSVs.", ""]

    # 2a: IoU vs size and resolution, WildReceipt and CORD, test_v2
    md += ["## a) IoU vs field size and image resolution (test_v2)", ""]
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for i, src in enumerate(["wildreceipt", "cord"]):
        for j, col in enumerate(["bbox_h", "mask_frac", "mp"]):
            ax = axes[i, j]
            for m, ls in (("b2_aug", "-"), ("ensemble", "--")):
                for n, alpha in ((0, 1.0), (2, 0.5)):
                    d = fo[(fo.split == "test_v2") & (fo.source == src) & (fo.model == m) & (fo.jpeg == n)]
                    b = binned(d, col)
                    for lab, r in b.iterrows():
                        rows.append({"source": src, "feature": col, "bin": lab, "model": m, "jpeg": n, "n": r.n, "iou": r.iou, "share_iou_lt_0.1": r.miss})
                    ok = b.n >= 5
                    name, c, mk = MODELS[m]
                    ax.plot(np.arange(len(b))[ok], b.iou[ok], ls=ls, marker=mk, color=c, alpha=alpha, lw=2,
                            label=f"{'B' if m == 'b2_aug' else 'ensemble'}, {'clean' if n == 0 else '2× JPEG'}")
            n_bin = binned(fo[(fo.split == "test_v2") & (fo.source == src) & (fo.model == "b2") & (fo.jpeg == 0)], col).n
            ax.set_xticks(range(len(n_bin)), [f"{lab}\nn={k}" for lab, k in n_bin.items()], fontsize=7)
            ax.set_xlabel(BINS[col][2])
            ax.set_title(f"{SRC_NAME[src]}", fontsize=9)
            ax.grid(alpha=0.3)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[i, 0].set_ylabel("mean pixel IoU")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("test_v2: IoU vs field size and resolution (bins with n < 5 not drawn)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "err_iou_vs_size_test_v2.png", dpi=120)
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "err_iou_vs_size_test_v2.csv", index=False, float_format="%.3f")
    for src in ["wildreceipt", "cord"]:
        md += [f"**{SRC_NAME[src]}**, IoU of B / ensemble (clean → 2× JPEG):", "",
               "| feature | bin | n | B clean | B 2× JPEG | ens clean | ens 2× JPEG |", "|---|---|---|---|---|---|---|"]
        for col in ["bbox_h", "mask_frac", "mp"]:
            s = t[(t.source == src) & (t.feature == col)]
            for lab in BINS[col][1]:
                v = s[s.bin == lab].set_index(["model", "jpeg"])
                if not len(v) or v.n.iloc[0] == 0:
                    continue
                md.append(f"| {BINS[col][2]} | {lab} | {int(v.n.iloc[0])} | " + " | ".join(
                    f"{v.loc[(m, n), 'iou']:.2f}" for m in ("b2_aug", "ensemble") for n in (0, 2)) + " |")
        md.append("")
    # correlation of IoU with size, within source
    md += ["Spearman correlation of IoU with log size inside each source (test_v2, clean):", "",
           "| source | model | ρ(IoU, bbox height) | ρ(IoU, mask area %) | ρ(IoU, MP) |", "|---|---|---|---|---|"]
    for src in SOURCES:
        for m in ("b2_aug", "ensemble"):
            d = fo[(fo.split == "test_v2") & (fo.source == src) & (fo.model == m) & (fo.jpeg == 0)]
            # XFUND: every page is 8.7 MP, so rho with MP is undefined (nan)
            md.append(f"| {SRC_NAME[src]} | {'B' if m == 'b2_aug' else 'ensemble'} | " +
                      " | ".join(rho(d, c) for c in ("bbox_h", "mask_frac", "mp")) + " |")
    md.append("")
    md += ["Typical size by source (median over test forgeries):", "", "| set | source | n | bbox height px | mask % | MP |", "|---|---|---|---|---|---|"]
    base = fo[(fo.model == "b2") & (fo.jpeg == 0)]
    for split in ("test_v1", "test_v2"):
        for src in SOURCES:
            d = base[(base.split == split) & (base.source == src)]
            md.append(f"| {split} | {SRC_NAME[src]} | {len(d)} | {d.bbox_h.median():.0f} | {100 * d.mask_frac.median():.2f} | {d.mp.median():.2f} |")
    md.append("")

    # 2b: imprecise vs not found
    md += ["## b) Imprecise or not found at all", "",
           f"Forgeries with IoU < {LOW_IOU}, split by the document score: *flagged but not localised* (score ≥ {HIGH_SCORE}) vs "
           f"*missed* (score < {HIGH_SCORE}). Share of all forgeries of that source. `IoU≥0.1 & low score` = localised but under-confident.", "",
           "| split | source | model | JPEG | n | IoU < 0.1, flagged | IoU < 0.1, missed | IoU ≥ 0.1, low score | IoU ≥ 0.1, flagged | P(IoU<0.1 \\| flagged) | P(IoU<0.1 \\| not flagged) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for split in ("test_v2", "test_v1"):
        for src in SOURCES + ["all"]:
            for m in ("b2_aug", "ensemble"):
                for n in (0, 2):
                    d = fo[(fo.split == split) & (fo.model == m) & (fo.jpeg == n)]
                    d = d if src == "all" else d[d.source == src]
                    hi, lo = d.score >= HIGH_SCORE, d.iou < LOW_IOU
                    r = {"split": split, "source": src, "model": m, "jpeg": n, "n": len(d),
                         "lowiou_flagged": (lo & hi).mean(), "lowiou_missed": (lo & ~hi).mean(),
                         "hiiou_lowscore": (~lo & ~hi).mean(), "hiiou_flagged": (~lo & hi).mean(),
                         "p_lowiou_given_flagged": lo[hi].mean() if hi.any() else np.nan,
                         "p_lowiou_given_notflagged": lo[~hi].mean() if (~hi).any() else np.nan}
                    rows.append(r)
                    if split == "test_v2" or src in ("wildreceipt", "all"):
                        md.append(f"| {split} | {SRC_NAME.get(src, 'all')} | {'B' if m == 'b2_aug' else 'ensemble'} | {n}× | {len(d)} | "
                                  f"{r['lowiou_flagged']:.0%} | {r['lowiou_missed']:.0%} | {r['hiiou_lowscore']:.0%} | {r['hiiou_flagged']:.0%} | "
                                  f"{pct(r['p_lowiou_given_flagged'])} | {pct(r['p_lowiou_given_notflagged'])} |")
    pd.DataFrame(rows).to_csv(OUT / "err_found_vs_missed.csv", index=False, float_format="%.3f")
    md.append("")

    # 2c: WildReceipt v1 vs v2 at similar field size
    md += ["## c) WildReceipt: test_v1 vs test_v2 — generator or size?", ""]
    wr = fo[fo.source == "wildreceipt"]
    rows = []
    md += ["**Stratified by bbox height** (mean IoU, n in brackets):", "",
           "| model | JPEG | bbox height | test_v1 (Gemini) | test_v2 (GPT-Image-2) |", "|---|---|---|---|---|"]
    edges, labels, _ = BINS["bbox_h"]
    for m in ("b2_aug", "ensemble"):
        for n in (0, 2):
            for split in ("test_v1", "test_v2"):
                d = wr[(wr.model == m) & (wr.jpeg == n) & (wr.split == split)]
                g = d.groupby(pd.cut(d.bbox_h, edges, labels=labels, right=False), observed=False).iou.agg(["mean", "size"])
                for lab, r in g.iterrows():
                    rows.append({"model": m, "jpeg": n, "split": split, "bbox_h": lab, "iou": r["mean"], "n": r["size"]})
    t = pd.DataFrame(rows)
    for m in ("b2_aug", "ensemble"):
        for n in (0, 2):
            for lab in labels:
                v = t[(t.model == m) & (t.jpeg == n) & (t.bbox_h == lab)].set_index("split")
                md.append(f"| {'B' if m == 'b2_aug' else 'ensemble'} | {n}× | {lab} | " + " | ".join(
                    f"{v.loc[s, 'iou']:.2f} ({int(v.loc[s, 'n'])})" if v.loc[s, "n"] else "—" for s in ("test_v1", "test_v2")) + " |")
    # size-matched comparison: reweight v1 to the v2 joint (bbox height x MP) bin distribution
    md += ["", "**Size-matched means.** test_v1 WildReceipt forgeries reweighted so that their joint distribution of "
           "(bbox-height bin × MP bin) equals that of test_v2; cells without v1 examples are dropped from both.", "",
           "| model | JPEG | test_v1 raw | test_v1 size-matched to v2 | test_v2 | gap explained by size |", "|---|---|---|---|---|---|"]
    for m in ("b2_aug", "ensemble"):
        for n in (0, 2):
            d1 = wr[(wr.model == m) & (wr.jpeg == n) & (wr.split == "test_v1")].copy()
            d2 = wr[(wr.model == m) & (wr.jpeg == n) & (wr.split == "test_v2")].copy()
            for d in (d1, d2):
                d["cell"] = (pd.cut(d.bbox_h, BINS["bbox_h"][0], labels=False, right=False).astype(str) + "_" +
                             pd.cut(d.mp, BINS["mp"][0], labels=False, right=False).astype(str))
            c1, c2 = d1.groupby("cell").iou.mean(), d2.groupby("cell").size()
            common = c2.index.intersection(c1.index)
            matched = (c1[common] * c2[common]).sum() / c2[common].sum()
            v2m = d2[d2.cell.isin(common)].iou.mean()
            raw1 = d1.iou.mean()
            expl = (raw1 - matched) / (raw1 - v2m) if raw1 != v2m else np.nan
            md.append(f"| {'B' if m == 'b2_aug' else 'ensemble'} | {n}× | {raw1:.3f} | {matched:.3f} | {v2m:.3f} "
                      f"(n={d2.cell.isin(common).sum()}/{len(d2)}) | {expl:.0%} |")
    # same spec in both test sets: same document, same field, same new value, different generator
    md += ["", "**Same field, other generator.** test_v1 and test_v2 share spec_ids: the same source document, the same field and "
           "the same replacement string, edited by Gemini (v1) and by GPT-Image-2 (v2). Pairs kept only if the metadata bboxes are "
           "equal, so the size is identical by construction.", "",
           "| source | model | JPEG | pairs | IoU test_v1 | IoU test_v2 | v2 worse by > 0.3 | v2 better by > 0.3 |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    f1, f2 = feat[feat.version == "v1"], feat[feat.version == "v2"]
    sp = f1.merge(f2, on="spec_id", suffixes=("_1", "_2"))
    sp = sp[sp.bbox_meta_1 == sp.bbox_meta_2]
    for src in SOURCES + ["all"]:
        for m in ("b2_aug", "ensemble"):
            for n in (0, 2):
                i1 = fo[(fo.split == "test_v1") & (fo.model == m) & (fo.jpeg == n)].set_index("path")
                i2 = fo[(fo.split == "test_v2") & (fo.model == m) & (fo.jpeg == n)].set_index("path")
                p = sp[sp.path_1.isin(i1.index) & sp.path_2.isin(i2.index)]
                a, b = i1.loc[p.path_1, "iou"].values, i2.loc[p.path_2, "iou"].values
                srcs = i2.loc[p.path_2, "source"].values
                if src != "all":
                    a, b = a[srcs == src], b[srcs == src]
                if not len(a):
                    continue
                rows.append({"source": src, "model": m, "jpeg": n, "pairs": len(a), "iou_v1": a.mean(), "iou_v2": b.mean()})
                md.append(f"| {SRC_NAME.get(src, 'all')} | {'B' if m == 'b2_aug' else 'ensemble'} | {n}× | {len(a)} | {a.mean():.3f} | "
                          f"{b.mean():.3f} | {(a - b > 0.3).mean():.0%} | {(b - a > 0.3).mean():.0%} |")
    pd.DataFrame(rows).to_csv(OUT / "err_same_spec_v1_v2.csv", index=False, float_format="%.3f")
    md.append("")

    # field type, WildReceipt test_v2
    md += ["## Field type, WildReceipt test_v2 (ensemble, clean; types with n ≥ 10)", "", "| field | n | IoU | share IoU < 0.1 | median bbox h |", "|---|---|---|---|---|"]
    d = wr[(wr.split == "test_v2") & (wr.model == "ensemble") & (wr.jpeg == 0)]
    g = d.groupby("field").agg(n=("iou", "size"), iou=("iou", "mean"), miss=("iou", lambda x: (x < LOW_IOU).mean()), h=("bbox_h", "median"))
    for f, r in g[g.n >= 10].sort_values("iou").iterrows():
        md.append(f"| {f} | {int(r.n)} | {r.iou:.2f} | {r.miss:.0%} | {r.h:.0f} |")
    md.append("")
    # TruFor on the same WildReceipt bins: is it size-independent?
    md += ["## TruFor on WildReceipt test_v2 by bbox height (clean)", "", "| bbox height | n | TruFor IoU | B IoU | ensemble IoU |", "|---|---|---|---|---|"]
    for lab in labels:
        vals = []
        for m in ("trufor", "b2_aug", "ensemble"):
            d = wr[(wr.split == "test_v2") & (wr.model == m) & (wr.jpeg == 0)]
            d = d[pd.cut(d.bbox_h, edges, labels=labels, right=False) == lab]
            vals.append((len(d), d.iou.mean()))
        md.append(f"| {lab} | {vals[0][0]} | " + " | ".join(f"{v[1]:.2f}" for v in vals) + " |")
    md.append("")
    (OUT / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    assert runs.source.isna().sum() == 0, "image without a source"
    t = main_table(runs)
    plot_degradation(t)
    plot_by_source(runs)
    ablation()
    error_analysis(runs, forgery_features())
    print((OUT / "main_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
