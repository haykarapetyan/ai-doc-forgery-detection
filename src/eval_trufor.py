"""Zero-shot TruFor (Guillaro et al., CVPR 2023) on our test splits.

Setup (not in git, see results/results.md):
    git clone https://github.com/grip-unina/TruFor third_party/TruFor
    weights: https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip
             (MD5 7bee48f3476c75616c3c5721ab256ff8) -> third_party/TruFor/test_docker/weights/
    pip install yacs timm

Inference follows test_docker/src/trufor_test.py (RGB / 256, batch 1, softmax map,
sigmoid detection score). Two deviations, both forced by memory:
- Images above --max-mp megapixels are processed in overlapping tiles. MiT-B2
  attention is quadratic in tokens: a 35 MP SROIE scan would need ~300 GB for
  one attention matrix. Tile maps are averaged; the image score is the max over
  tiles (an image is forged if any part is). Tiled images are flagged.
- torch.load uses weights_only=True with numpy scalar types allowlisted
  (torch >= 2.6 default), instead of unpickling arbitrary objects.

Metrics: image AUC/AP from TruFor's detection score (and, as a check, from the
top-k mean of its map, as for our model); pixel F1/IoU at 0.5 per forged image
(our protocol) and the TruFor protocol variant max(F1(map), F1(1 - map)).

    python src/eval_trufor.py --split test_v2
    python src/eval_trufor.py --split test_v1 --limit 20
    python src/eval_trufor.py --split test_v2 --jpeg 2      # after 2 JPEG passes, as eval.py --jpeg 2
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import by_source  # noqa: E402
from dataset import jpeg_chain, load_split, read_mask, read_rgb, sliding_windows  # noqa: E402
from eval import pixel_f1_iou, summarize  # noqa: E402
from model import image_score  # noqa: E402

TRUFOR_SRC = Path(__file__).resolve().parent.parent / "third_party/TruFor/test_docker/src"
WEIGHTS = TRUFOR_SRC.parent / "weights/trufor.pth.tar"


def load_trufor(device):
    sys.path.insert(0, str(TRUFOR_SRC))
    from config import _C  # TruFor's yacs config
    from models.cmx.builder_np_conf import myEncoderDecoder

    cfg = _C.clone()
    cfg.defrost()
    cfg.merge_from_file(str(TRUFOR_SRC / "trufor.yaml"))
    cfg.TEST.MODEL_FILE = str(WEIGHTS)
    cfg.freeze()
    allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
               type(np.dtype(np.float64)), type(np.dtype(np.float32)), type(np.dtype(np.int64))]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = myEncoderDecoder(cfg=cfg)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def run_full(model, img: np.ndarray, device):
    """One forward pass on the whole image -> (map HxW, detection score)."""
    x = torch.from_numpy(img.transpose(2, 0, 1).copy()).float().div(256.0)[None].to(device)
    pred, conf, det, _ = model(x)
    m = F.softmax(pred, dim=1)[0, 1]
    return m.float().cpu().numpy(), float(torch.sigmoid(det).item())


def run_tiled(model, img, device, tile, overlap):
    h, w = img.shape[:2]
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    scores = []
    for y, x in sliding_windows(h, w, tile, tile - overlap):
        m, s = run_full(model, img[y:y + tile, x:x + tile], device)
        acc[y:y + m.shape[0], x:x + m.shape[1]] += m
        cnt[y:y + m.shape[0], x:x + m.shape[1]] += 1
        scores.append(s)
    return acc / cnt, max(scores), len(scores)


def predict(model, img, device, max_mp, tile, overlap):
    if img.shape[0] * img.shape[1] <= max_mp * 1e6:
        try:
            m, s = run_full(model, img, device)
            return m, s, 0
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()  # fall through to tiles
    return run_tiled(model, img, device, tile, overlap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_v2")
    ap.add_argument("--negatives", default=None, help="override, e.g. authentic_official (paper protocol)")
    ap.add_argument("--max-mp", type=float, default=2.5, help="larger images are tiled")
    ap.add_argument("--tile", type=int, default=1536)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jpeg", type=int, default=0, help="JPEG re-compressions before inference (q 60-95)")
    ap.add_argument("--jpeg-seed", type=int, default=0, help="same per-image seed as eval.py, so qualities match")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_trufor(device)
    items = load_split(args.split, authentic_key=args.negatives)
    if args.limit:
        items = items[: args.limit // 2] + items[-(args.limit - args.limit // 2):]

    rows, t0 = [], time.time()
    for k, (path, mpath) in enumerate(items):
        img = read_rgb(path)
        if args.jpeg:
            # identical to eval.py: per-image RNG seeded by "<seed>:<path>"
            img = jpeg_chain(img, args.jpeg, rng=random.Random(f"{args.jpeg_seed}:{path}"))
        m, det, n_tiles = predict(model, img, device, args.max_mp, args.tile, args.overlap)
        row = {"path": path, "label": int(mpath is not None), "det": det, "n_tiles": n_tiles,
               "map_topk": float(image_score(torch.from_numpy(m)[None])), "mp": img.shape[0] * img.shape[1] / 1e6}
        if mpath is not None:
            gt = read_mask(mpath, img.shape).astype(bool)
            row["f1"], row["iou"] = pixel_f1_iou(m > 0.5, gt)
            f1_inv, iou_inv = pixel_f1_iou(m <= 0.5, gt)
            row["f1_trufor"], row["iou_trufor"] = max(row["f1"], f1_inv), max(row["iou"], iou_inv)
        rows.append(row)
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    fo = df[df.label == 1]

    def block(d):
        s = summarize(d.label, d.det, list(d.f1.dropna()), list(d.iou.dropna()))
        s["auc_map_topk"] = summarize(d.label, d.map_topk, [], [])["auc"]
        s["pixel_f1_trufor_protocol"] = float(d.f1_trufor.dropna().mean()) if d.label.any() else None
        s["pixel_iou_trufor_protocol"] = float(d.iou_trufor.dropna().mean()) if d.label.any() else None
        return s

    report = {
        "split": args.split, "negatives": args.negatives or "authentic (verified pairs)",
        "jpeg": args.jpeg, "jpeg_seed": args.jpeg_seed, "max_mp": args.max_mp, "tile": args.tile, "overlap": args.overlap, "device": device,
        "torch": torch.__version__, "seconds": round(time.time() - t0, 1),
        "all": block(df),
        "by_source (det)": by_source.table(df, "det"),
        "not_tiled": block(df[df.n_tiles == 0]),
        "n_tiled": {"forged": int((fo.n_tiles > 0).sum()), "authentic": int(((df.label == 0) & (df.n_tiles > 0)).sum())},
    }
    print(json.dumps(report, indent=1))
    out = Path(args.out or f"results/trufor_zero_shot_{args.split}{'_' + args.negatives if args.negatives else ''}"
               f"{f'_jpeg{args.jpeg}' if args.jpeg else ''}")
    out.parent.mkdir(exist_ok=True)
    json.dump(report, open(f"{out}.json", "w"), indent=1)
    df.to_csv(f"{out}_per_image.csv", index=False)


if __name__ == "__main__":
    main()
