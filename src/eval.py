"""Evaluation: sliding-window inference, image-level AUC/AP, pixel-level F1/IoU,
and the JPEG degradation curve.

Pixel metrics are computed per forged image at threshold 0.5 and averaged
(the DocTamper / AIForge-Doc convention); authentic images only enter the
image-level metrics.

Usage:
    python src/eval.py --ckpt checkpoints/model.pt --split test_v2 --jpeg 0 1 2 3
    python src/eval.py --ckpt ... --split test_v1 --negatives authentic_clean --limit 50
"""

import argparse
import json
import random
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import jpeg_chain, load_split, read_mask, read_rgb, sliding_windows, to_tensor
from model import ForgeryNet, image_score


@torch.no_grad()
def predict_full(model, img: np.ndarray, patch=512, stride=384, batch=4, device="cpu") -> np.ndarray:
    """Probability map for a full-resolution image; overlapping windows are averaged."""
    h, w = img.shape[:2]
    ph, pw = max(patch, h), max(patch, w)
    if (ph, pw) != (h, w):  # pad small images with white, as in training
        canvas = np.full((ph, pw, 3), 255, np.uint8)
        canvas[:h, :w] = img
        img = canvas
    x = to_tensor(img)
    acc = torch.zeros(ph, pw)
    cnt = torch.zeros(ph, pw)
    coords = sliding_windows(ph, pw, patch, stride)
    for s in range(0, len(coords), batch):
        cs = coords[s:s + batch]
        xb = torch.stack([x[:, y:y + patch, x0:x0 + patch] for y, x0 in cs]).to(device)
        prob = torch.sigmoid(model(xb)).squeeze(1).float().cpu()
        for (y, x0), p in zip(cs, prob):
            acc[y:y + patch, x0:x0 + patch] += p
            cnt[y:y + patch, x0:x0 + patch] += 1
    return (acc / cnt)[:h, :w].numpy()


def pixel_f1_iou(pred: np.ndarray, gt: np.ndarray):
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    return float(f1), float(iou)


def summarize(labels, scores, f1s, ious):
    labels, scores = np.asarray(labels), np.asarray(scores)
    two_classes = len(set(labels)) == 2
    return {
        "n_forged": int(labels.sum()), "n_authentic": int((1 - labels).sum()),
        "auc": float(roc_auc_score(labels, scores)) if two_classes else None,
        "ap": float(average_precision_score(labels, scores)) if two_classes else None,
        "pixel_f1": float(np.mean(f1s)) if f1s else None,
        "pixel_iou": float(np.mean(ious)) if ious else None,
    }


def evaluate(model, items, n_jpeg=0, device="cpu", thr=0.5, seed=0, patch=512, stride=384):
    """Run the model over (image, mask) items, optionally after n_jpeg recompressions."""
    rng = random.Random(seed)  # same JPEG qualities for every model -> comparable curves
    labels, scores, f1s, ious, per_image = [], [], [], [], []
    for path, mpath in items:
        img = read_rgb(path)
        if n_jpeg:
            img = jpeg_chain(img, n_jpeg, rng=rng)
        prob = predict_full(model, img, patch, stride, device=device)
        score = float(image_score(torch.from_numpy(prob)[None]))
        labels.append(int(mpath is not None))
        scores.append(score)
        rec = {"path": path, "label": labels[-1], "score": score}
        if mpath is not None:
            gt = read_mask(mpath, img.shape).astype(bool)
            rec["f1"], rec["iou"] = pixel_f1_iou(prob > thr, gt)
            f1s.append(rec["f1"]); ious.append(rec["iou"])
        per_image.append(rec)
    return summarize(labels, scores, f1s, ious), per_image


def load_model(ckpt: str | None, device: str, use_noise=True, pretrained=True):
    model = ForgeryNet(use_noise=use_noise, pretrained=pretrained and ckpt is None)
    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state.get("model", state))
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--split", default="test_v2")
    ap.add_argument("--negatives", default=None, help="authentic_clean | authentic_paired | authentic_official")
    ap.add_argument("--jpeg", type=int, nargs="+", default=[0])
    ap.add_argument("--limit", type=int, default=None, help="evaluate a random subset (debug)")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, device, use_noise=not args.no_noise)
    items = load_split(args.split, authentic_key=args.negatives)
    if args.limit:
        items = random.Random(0).sample(items, min(args.limit, len(items)))

    report = {"ckpt": args.ckpt, "split": args.split, "negatives": args.negatives, "results": {}}
    for n in args.jpeg:
        t = time.time()
        summary, _ = evaluate(model, items, n_jpeg=n, device=device)
        summary["seconds"] = round(time.time() - t, 1)
        report["results"][f"jpeg{n}"] = summary
        print(f"jpeg x{n}: {summary}")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
