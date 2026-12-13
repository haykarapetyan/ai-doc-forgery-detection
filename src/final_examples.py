"""Visual examples of the ensemble (max of SegFormer-B2 and B2 + aug maps) on test_v2, clean and after 2x JPEG.

Selection (from results/ensemble_b2_b2aug_test_v2_jpeg0_per_image.csv, forged images only):
- per source: best, median and worst clean IoU (ties broken by the larger field, i.e. the least size-explained case);
- WildReceipt: the 5 worst clean IoU (same tie-break), excluding the one already chosen as "worst".
Each figure: 2 rows (clean / 2x JPEG with the same per-image qualities as eval.py) x 3 panels
(input crop at native resolution, true mask, model prediction = ensemble heatmap over the input; the green
contour on it is the true forged field, not a prediction). IoU is recomputed and
checked against the saved per-image CSVs.

    python src/final_examples.py --out results/final/examples                 # weights in models/
    python src/final_examples.py --ckpt-a /workspace/checkpoints/segformer_b2/best.pt --ckpt-b ...
"""

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import by_source  # noqa: E402
from dataset import jpeg_chain, read_mask, read_rgb  # noqa: E402
from eval import load_model, pixel_f1_iou, predict_map  # noqa: E402
from model import image_score  # noqa: E402

CKPT_A = "models/segformer_b2.pt"       # = /workspace/checkpoints/segformer_b2/best.pt
CKPT_B = "models/segformer_b2_aug.pt"   # = /workspace/checkpoints/segformer_b2_aug/best.pt
CROP = 640          # px around the field at native resolution; smaller images are shown whole
N_WORST_WR = 5


def select(feat: pd.DataFrame):
    e0 = by_source.add_source(pd.read_csv("results/ensemble_b2_b2aug_test_v2_jpeg0_per_image.csv"))
    e2 = pd.read_csv("results/ensemble_b2_b2aug_test_v2_jpeg2_per_image.csv").set_index("path")
    f = e0[e0.label == 1].merge(feat[["path", "bbox_h", "mp", "field"]], on="path")
    f["iou_jpeg2"] = f.path.map(e2.iou)
    f["score_jpeg2"] = f.path.map(e2.score_max_map)
    picks = []
    for src in ["cord", "xfund", "sroie", "wildreceipt"]:
        d = f[f.source == src].sort_values(["iou", "bbox_h"], ascending=[True, False]).reset_index(drop=True)
        picks.append((d.iloc[-1], src, "best", f"highest clean IoU among {len(d)} {src} forgeries"))
        picks.append((d.iloc[len(d) // 2], src, "median", f"median clean IoU (rank {len(d) // 2 + 1} of {len(d)})"))
        picks.append((d.iloc[0], src, "worst", "lowest clean IoU; ties broken by the tallest field"))
        if src == "wildreceipt":
            for k in range(1, N_WORST_WR + 1):
                picks.append((d.iloc[k], src, f"wr_worst{k + 1}",
                              f"WildReceipt worst #{k + 1} by clean IoU (ties broken by the tallest field)"))
    return picks


def crop_window(mask, crop=CROP):
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0 = int(np.clip(cy - crop // 2, 0, max(h - crop, 0)))
    x0 = int(np.clip(cx - crop // 2, 0, max(w - crop, 0)))
    return slice(y0, y0 + crop), slice(x0, x0 + crop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final/examples")
    ap.add_argument("--ckpt-a", default=CKPT_A, help="SegFormer-B2")
    ap.add_argument("--ckpt-b", default=CKPT_B, help="SegFormer-B2 + aug")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ma, mb = load_model(args.ckpt_a, device, use_noise=False), load_model(args.ckpt_b, device, use_noise=False)
    feat = pd.read_csv("results/final/test_forgeries_features.csv")
    index = []
    for k, (r, src, kind, why) in enumerate(select(feat)):
        clean = read_rgb(r.path)
        gt = read_mask(r.path.replace("/images/", "/masks/"), clean.shape).astype(bool)
        sl = crop_window(gt)
        fig, ax = plt.subplots(2, 3, figsize=(12, 8.2))
        rec = {"file": None, "path": r.path, "source": src, "kind": kind, "why": why, "field": r.field,
               "bbox_h_px": int(r.bbox_h), "image_mp": round(float(r.mp), 3)}
        for row, n in enumerate((0, 2)):
            # same per-image JPEG qualities as eval.py / eval_ensemble.py (seed 0)
            img = jpeg_chain(clean, n, rng=random.Random(f"0:{r.path}")) if n else clean
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                pm = torch.maximum(predict_map(ma, img, batch=16, device=device), predict_map(mb, img, batch=16, device=device))
            score = float(image_score(pm[None]))
            prob = pm.float().cpu().numpy()
            _, iou = pixel_f1_iou(prob > 0.5, gt)
            saved = r.iou if n == 0 else r.iou_jpeg2
            rec[f"iou_jpeg{n}"], rec[f"score_jpeg{n}"], rec[f"iou_jpeg{n}_saved_csv"] = round(iou, 3), round(score, 3), round(float(saved), 3)
            tag = "clean" if n == 0 else "2× JPEG"
            ax[row, 0].imshow(img[sl]); ax[row, 0].set_title(f"input ({tag})", fontsize=9)
            ax[row, 1].imshow(gt[sl], cmap="gray", vmin=0, vmax=1); ax[row, 1].set_title("true mask (white = forged)", fontsize=9)
            ax[row, 2].imshow(img[sl]); ax[row, 2].imshow(prob[sl], cmap="magma", alpha=0.55, vmin=0, vmax=1)
            ax[row, 2].contour(gt[sl], levels=[0.5], colors="lime", linewidths=1)
            ax[row, 2].set_title(f"model prediction (heatmap), {tag}: IoU {iou:.2f}, score {score:.2f}", fontsize=9)
            for a in ax[row]:
                a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"test_v2 · {src} · {kind} · field {r.field}, bbox height {r.bbox_h} px, "
                     f"{r.mp:.2f} MP — green contour = true forged field", fontsize=10)
        fig.tight_layout()
        rec["file"] = f"{k:02d}_{src}_{kind}.png"
        fig.savefig(out / rec["file"], dpi=90)
        plt.close(fig)
        index.append(rec)
        print(rec["file"], rec["iou_jpeg0"], rec["iou_jpeg0_saved_csv"], rec["iou_jpeg2"], rec["iou_jpeg2_saved_csv"], flush=True)
    json.dump({"model": "ensemble: pixel-wise max of SegFormer-B2 and SegFormer-B2 + aug maps",
               "checkpoints": [args.ckpt_a, args.ckpt_b], "split": "test_v2 (forged images only)",
               "selection": "by the clean ensemble IoU in the saved per-image CSV; the same image is shown clean and after 2× JPEG",
               "examples": index}, open(out / "index.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
