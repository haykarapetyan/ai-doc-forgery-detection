"""Evaluation: sliding-window inference, image-level AUC/AP, pixel-level F1/IoU,
and the JPEG degradation curve.

Pixel metrics are computed per forged image at threshold 0.5 and averaged
(the DocTamper / AIForge-Doc convention); authentic images only enter the
image-level metrics.

Usage:
    python src/eval.py --ckpt /workspace/checkpoints/segformer_b2/best.pt --no-noise --split test_v2 \\
        --out results/segformer_b2_test_v2 --jpeg 0 1 2 3
    python src/eval.py --ckpt ... --split test_v1 --limit 50     # quick debug subset
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import by_source
from dataset import IMAGENET_MEAN, IMAGENET_STD, jpeg_chain, load_split, read_mask, read_rgb, sliding_windows
from model import ForgeryNet, image_score


@torch.no_grad()
def predict_map(model, img: np.ndarray, patch=512, stride=384, batch=4, device="cpu") -> torch.Tensor:
    """Probability map (h, w) on `device` for a full-resolution image; overlapping windows are averaged.

    Normalisation and stitching run on the device: for 10-35 MP scans the CPU version
    (float32 copy of the whole page + per-window adds) was the bottleneck, not the model.
    """
    h, w = img.shape[:2]
    ph, pw = max(patch, h), max(patch, w)
    if (ph, pw) != (h, w):  # pad small images with white, as in training
        canvas = np.full((ph, pw, 3), 255, np.uint8)
        canvas[:h, :w] = img
        img = canvas
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    x = torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1)  # uint8 on device
    acc = torch.zeros(ph, pw, device=device)
    cnt = torch.zeros(ph, pw, device=device)
    coords = sliding_windows(ph, pw, patch, stride)
    for s in range(0, len(coords), batch):
        cs = coords[s:s + batch]
        xb = torch.stack([x[:, y:y + patch, x0:x0 + patch] for y, x0 in cs]).float().div_(255).sub_(mean).div_(std)
        prob = torch.sigmoid(model(xb).float()).squeeze(1)
        for (y, x0), p in zip(cs, prob):
            acc[y:y + patch, x0:x0 + patch] += p
            cnt[y:y + patch, x0:x0 + patch] += 1
    return (acc / cnt)[:h, :w]


def predict_full(model, img: np.ndarray, patch=512, stride=384, batch=4, device="cpu") -> np.ndarray:
    """Same as predict_map, returned as a numpy array on the CPU."""
    return predict_map(model, img, patch, stride, batch, device).cpu().numpy()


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


class _EvalImages(torch.utils.data.Dataset):
    """Decodes images (and optional JPEG re-compression) in DataLoader workers."""

    def __init__(self, items, n_jpeg, seed):
        self.items, self.n_jpeg, self.seed = items, n_jpeg, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, mpath = self.items[i]
        img = read_rgb(path)
        if self.n_jpeg:
            # per-image RNG: the same JPEG qualities for every model and any worker count
            img = jpeg_chain(img, self.n_jpeg, rng=random.Random(f"{self.seed}:{path}"))
        mask = read_mask(mpath, img.shape) if mpath is not None else None
        return path, mpath, img, mask


@torch.no_grad()
def evaluate(model, items, n_jpeg=0, device="cpu", thr=0.5, seed=0, patch=512, stride=384, batch=4, workers=8):
    """Run the model over (image, mask) items, optionally after n_jpeg recompressions."""
    loader = torch.utils.data.DataLoader(_EvalImages(items, n_jpeg, seed), batch_size=None, shuffle=False,
                                         num_workers=workers, prefetch_factor=2 if workers else None)
    labels, scores, f1s, ious, per_image = [], [], [], [], []
    for path, mpath, img, mask in loader:
        img = img.numpy() if torch.is_tensor(img) else img
        prob = predict_map(model, img, patch, stride, batch=batch, device=device)
        score = float(image_score(prob[None]))
        labels.append(int(mpath is not None))
        scores.append(score)
        rec = {"path": path, "label": labels[-1], "score": score}
        if mpath is not None:
            gt = torch.as_tensor(np.asarray(mask), device=device).bool()
            rec["f1"], rec["iou"] = pixel_f1_iou_t(prob > thr, gt)
            f1s.append(rec["f1"]); ious.append(rec["iou"])
        per_image.append(rec)
    return summarize(labels, scores, f1s, ious), per_image


def pixel_f1_iou_t(pred: torch.Tensor, gt: torch.Tensor):
    """pixel_f1_iou on (device) tensors."""
    tp = (pred & gt).sum().item()
    fp = (pred & ~gt).sum().item()
    fn = (~pred & gt).sum().item()
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    return float(f1), float(iou)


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
    ap.add_argument("--negatives", default=None, help="override the verified negatives, e.g. authentic_official")
    ap.add_argument("--jpeg", type=int, nargs="+", default=[0])
    ap.add_argument("--limit", type=int, default=None, help="evaluate a random subset (debug)")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--random-init", action="store_true", help="sanity check: no checkpoint, random weights everywhere")
    ap.add_argument("--batch", type=int, default=16, help="sliding windows per forward pass")
    ap.add_argument("--out", default=None, help="prefix: writes <out>.json and <out>_jpeg<n>_per_image.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.random_init:
        torch.manual_seed(0)
    model = load_model(None if args.random_init else args.ckpt, device, use_noise=not args.no_noise,
                       pretrained=not args.random_init)
    items = load_split(args.split, authentic_key=args.negatives)
    if args.limit:
        items = random.Random(0).sample(items, min(args.limit, len(items)))

    report = {"ckpt": args.ckpt, "split": args.split, "negatives": args.negatives or "authentic (verified pairs)",
              "results": {}}
    for n in args.jpeg:
        t = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            summary, per_image = evaluate(model, items, n_jpeg=n, device=device, batch=args.batch)
        summary["seconds"] = round(time.time() - t, 1)
        df = pd.DataFrame(per_image)
        summary["by_source"] = by_source.table(df, "score")
        report["results"][f"jpeg{n}"] = summary
        print(f"jpeg x{n}: " + json.dumps(summary, indent=1))
        if args.out:
            df.to_csv(f"{args.out}_jpeg{n}_per_image.csv", index=False)
    if args.out:
        json.dump(report, open(f"{args.out}.json", "w"), indent=1)

if __name__ == "__main__":
    main()
