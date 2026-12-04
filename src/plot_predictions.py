"""Save example predictions: crop around the forged field, ground-truth contour, predicted mask.

Picks from the per-image CSVs of eval.py: forged images per source (a typical one and the
worst one by IoU) and the authentic images with the highest score (the false-positive side).

    python src/plot_predictions.py --ckpt /workspace/checkpoints/segformer_b2/best.pt --no-noise \
        --name segformer_b2 --out results/figures/segformer_b2
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import by_source  # noqa: E402
from dataset import read_mask, read_rgb  # noqa: E402
from eval import load_model, predict_full  # noqa: E402
from model import image_score  # noqa: E402

CROP = 768  # px around the field, at native resolution


def pick(name):
    v1 = by_source.add_source(pd.read_csv(f"results/{name}_test_v1_jpeg0_per_image.csv")).assign(split="test_v1")
    v2 = by_source.add_source(pd.read_csv(f"results/{name}_test_v2_jpeg0_per_image.csv")).assign(split="test_v2")
    rows = []
    for src in ["cord", "xfund", "sroie", "wildreceipt"]:
        f = v2[(v2.label == 1) & (v2.source == src)].sort_values("iou")
        rows.append(f.iloc[len(f) // 2].to_dict() | {"why": "v2 typical (median IoU)"})
        if src != "sroie":  # worst case too (SROIE has only 66 v2 forgeries; its typical is shown)
            rows.append(f.iloc[0].to_dict() | {"why": "v2 worst IoU"})
    f1 = v1[v1.label == 1].sort_values("iou")
    rows.append(f1.iloc[len(f1) // 2].to_dict() | {"why": "v1 typical (median IoU)"})
    for d in (v1, v2):
        a = d[d.label == 0].sort_values("score", ascending=False)
        rows.append(a.iloc[0].to_dict() | {"why": "highest-scoring authentic"})
    return rows[:10]


def crop_box(mask, shape, pair_mask=None):
    m = mask if mask is not None and mask.any() else pair_mask
    h, w = shape[:2]
    if m is None or not m.any():
        cy, cx = h // 2, w // 2
    else:
        ys, xs = np.nonzero(m)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0 = int(np.clip(cy - CROP // 2, 0, max(h - CROP, 0)))
    x0 = int(np.clip(cx - CROP // 2, 0, max(w - CROP, 0)))
    return y0, x0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, device, use_noise=not args.no_noise)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv("data/pairs.csv")
    forged_of = dict(zip(pairs.authentic, pairs.forged))
    index = []
    for k, r in enumerate(pick(args.name)):
        img = read_rgb(r["path"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            prob = predict_full(model, img, batch=16, device=device)
        gt = read_mask(r["path"].replace("/images/", "/masks/"), img.shape) if r["label"] else None
        pair_gt = None
        if not r["label"] and r["path"] in forged_of:  # authentic: centre on where its forgery's field is
            fp = forged_of[r["path"]]
            pair_gt = read_mask(fp.replace("/images/", "/masks/"), img.shape)
        y0, x0 = crop_box(gt, img.shape, pair_gt)
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        fig, ax = plt.subplots(1, 2, figsize=(10, 5.2))
        ax[0].imshow(img[sl]); ax[0].set_title("input (native-resolution crop)")
        ax[1].imshow(img[sl]); ax[1].imshow(prob[sl], cmap="magma", alpha=0.55, vmin=0, vmax=1)
        for m, c in ((gt, "lime"), (pair_gt, "cyan")):
            if m is not None and m[sl].any():
                cs, _ = cv2.findContours(m[sl].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in cs:
                    ax[1].plot(cnt[:, 0, 0], cnt[:, 0, 1], color=c, lw=1.2)
        ax[1].set_title("prediction (green = true field" + (", cyan = field in its forgery" if pair_gt is not None else "") + ")")
        for a in ax:
            a.axis("off")
        score = float(image_score(torch.from_numpy(prob)[None]))
        iou = f", IoU {r['iou']:.2f}" if r["label"] else ""
        fig.suptitle(f"{r['split']} · {r['source']} · {'forged' if r['label'] else 'authentic'} · score {score:.2f}{iou} — {r['why']}",
                     fontsize=9)
        fig.tight_layout()
        fn = f"{k:02d}_{r['split']}_{r['source']}_{'forged' if r['label'] else 'authentic'}.png"
        fig.savefig(out / fn, dpi=80)
        plt.close(fig)
        index.append({"file": fn, "path": r["path"], "why": r["why"], "score": round(score, 3),
                      "iou": round(r["iou"], 3) if r["label"] else None})
        print(fn, r["why"], round(score, 3))
    json.dump(index, open(out / "index.json", "w"), indent=1)


if __name__ == "__main__":
    main()
