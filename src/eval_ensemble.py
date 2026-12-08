"""Ensemble of two trained models: pixel-wise max of their probability maps.

Two image-level scores are reported:
- "max of maps":   image_score (top-0.1% mean) of the pixel-wise max map;
- "max of scores": max of the two models' own image scores.
Pixel F1 / IoU come from the max map in both cases (threshold 0.5), so the two variants
differ only in AUC / AP. Each model's own score and IoU are kept in the per-image CSV,
which lets us check them against the single-model runs of eval.py (same JPEG qualities).

Usage:
    python src/eval_ensemble.py --ckpt-a /workspace/checkpoints/segformer_b2/best.pt \\
        --ckpt-b /workspace/checkpoints/segformer_b2_aug/best.pt --split test_v2 --jpeg 0 1 2 3 \\
        --out results/ensemble_b2_b2aug_test_v2
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch

import by_source
from dataset import load_split
from eval import _EvalImages, load_model, pixel_f1_iou_t, predict_map
from model import image_score


@torch.no_grad()
def evaluate_pair(model_a, model_b, items, n_jpeg, device, thr=0.5, seed=0, batch=16, workers=8):
    loader = torch.utils.data.DataLoader(_EvalImages(items, n_jpeg, seed), batch_size=None, shuffle=False,
                                         num_workers=workers, prefetch_factor=2 if workers else None)
    rows = []
    for path, mpath, img, mask in loader:
        img = img.numpy() if torch.is_tensor(img) else img
        pa = predict_map(model_a, img, batch=batch, device=device)
        pb = predict_map(model_b, img, batch=batch, device=device)
        pm = torch.maximum(pa, pb)
        sa, sb = float(image_score(pa[None])), float(image_score(pb[None]))
        rec = {"path": path, "label": int(mpath is not None), "score_a": sa, "score_b": sb,
               "score_max_map": float(image_score(pm[None])), "score_max_scores": max(sa, sb)}
        if mpath is not None:
            gt = torch.as_tensor(np.asarray(mask), device=device).bool()
            rec["f1"], rec["iou"] = pixel_f1_iou_t(pm > thr, gt)
            rec["f1_a"], rec["iou_a"] = pixel_f1_iou_t(pa > thr, gt)
            rec["f1_b"], rec["iou_b"] = pixel_f1_iou_t(pb > thr, gt)
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--noise-a", action="store_true", help="model a has the SRM branch")
    ap.add_argument("--noise-b", action="store_true", help="model b has the SRM branch")
    ap.add_argument("--split", default="test_v2")
    ap.add_argument("--jpeg", type=int, nargs="+", default=[0])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="random subset (smoke test)")
    ap.add_argument("--out", required=True, help="prefix: <out>.json and <out>_jpeg<n>_per_image.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ma = load_model(args.ckpt_a, device, use_noise=args.noise_a)
    mb = load_model(args.ckpt_b, device, use_noise=args.noise_b)
    items = load_split(args.split)
    if args.limit:
        items = random.Random(0).sample(items, min(args.limit, len(items)))
    report = {"ckpt_a": args.ckpt_a, "ckpt_b": args.ckpt_b, "split": args.split,
              "negatives": "authentic (verified pairs)", "pixel_metrics": "from the max map, threshold 0.5",
              "results": {"max_map": {}, "max_scores": {}}}
    for n in args.jpeg:
        t = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            df = evaluate_pair(ma, mb, items, n, device, batch=args.batch)
        df = by_source.add_source(df)
        sec = round(time.time() - t, 1)
        for key, col in [("max_map", "score_max_map"), ("max_scores", "score_max_scores")]:
            tab = by_source.table(df, col)
            s = dict(tab["all"], seconds=sec, by_source=tab)
            report["results"][key][f"jpeg{n}"] = s
        # single models on the same pass, for the check against eval.py
        report["results"].setdefault("model_a", {})[f"jpeg{n}"] = by_source.table(df, "score_a", iou_col="iou_a", f1_col="f1_a")["all"]
        report["results"].setdefault("model_b", {})[f"jpeg{n}"] = by_source.table(df, "score_b", iou_col="iou_b", f1_col="f1_b")["all"]
        df.drop(columns="source").to_csv(f"{args.out}_jpeg{n}_per_image.csv", index=False)
        print(f"jpeg x{n} ({sec} s): max_map AUC {report['results']['max_map'][f'jpeg{n}']['auc']:.3f}, "
              f"max_scores AUC {report['results']['max_scores'][f'jpeg{n}']['auc']:.3f}, "
              f"IoU {report['results']['max_map'][f'jpeg{n}']['pixel_iou']:.3f}", flush=True)
    json.dump(report, open(f"{args.out}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
