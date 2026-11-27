"""CPU smoke test for dataset -> model -> loss -> eval on 2-3 images.

Checks wiring, shapes and that gradients flow; it says nothing about accuracy.
    python src/smoke_test.py [--config configs/smoke.yaml]
Writes results/smoke_test.json.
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
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from dataset import PatchDataset, build_degradation, load_split  # noqa: E402
from eval import evaluate  # noqa: E402
from losses import BCEDiceLoss  # noqa: E402
from model import ForgeryNet, srm_kernels  # noqa: E402


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def pick_items(n):
    """Smallest val images (fast on CPU): n-1 forged + 1 authentic."""
    idx = pd.read_csv("data/index.csv").set_index("path")
    items = load_split("val")
    px = lambda it: int(idx.loc[it[0], "width"] * idx.loc[it[0], "height"])
    forged = sorted([i for i in items if i[1]], key=px)[: n - 1]
    auth = sorted([i for i in items if not i[1]], key=px)[:1]
    return forged + auth


def build_model(cfg, use_noise):
    try:
        return ForgeryNet(cfg["backbone"], pretrained=cfg["pretrained"], use_noise=use_noise), cfg["pretrained"]
    except Exception as e:  # offline: same architecture, random weights
        print(f"pretrained load failed ({type(e).__name__}: {e}); using random init")
        return ForgeryNet(cfg["backbone"], pretrained=False, use_noise=use_noise), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/smoke.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    seed_all(cfg["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    report, t0 = {"config": cfg, "device": "cpu", "torch": torch.__version__}, time.time()

    # 1. SRM kernels are high-pass: every kernel sums to 0
    k = srm_kernels()
    assert k.shape == (30, 5, 5) and np.allclose(k.sum((1, 2)), 0, atol=1e-6), "SRM kernels must be zero-sum"
    report["srm"] = "30 kernels, all zero-sum"

    # 2. dataset: patches with degradations
    items = pick_items(cfg["n_images"])
    ds = PatchDataset(items, patch=cfg["patch"], p_forged_crop=1.0, degrade=build_degradation(), seed=cfg["seed"])
    batch = [ds[i] for i in range(len(ds))]
    x = torch.stack([b["image"] for b in batch])
    y = torch.stack([b["mask"] for b in batch])
    assert x.shape == (len(items), 3, cfg["patch"], cfg["patch"]) and y.shape == (len(items), 1, cfg["patch"], cfg["patch"])
    pos = [float(b["mask"].mean()) for b in batch]
    assert all(p > 0 for p, (_, m) in zip(pos, items) if m), "forged-centred crops must contain mask pixels"
    assert all(p == 0 for p, (_, m) in zip(pos, items) if not m), "authentic masks must be empty"
    report["dataset"] = {"items": [i[0] for i in items], "patch_pos_frac": [round(p, 4) for p in pos]}

    # 3. model forward/backward, both variants
    model, pretrained = build_model(cfg, use_noise=True)
    report["pretrained_backbone"] = pretrained
    report["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    loss_fn = BCEDiceLoss(**cfg["loss"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    model.train()
    losses = []
    for step in range(cfg["overfit_steps"]):
        t = time.time()
        logits = model(x)
        assert logits.shape == y.shape
        loss, parts = loss_fn(logits, y)
        opt.zero_grad(); loss.backward()
        if step == 0:
            stem = next(w for n, w in model.encoder.named_parameters() if n.endswith("patch_embeddings.proj.weight"))
            g_rgb = stem.grad.abs().sum().item()
            g_noise = model.noise.stem[0][0].weight.grad.abs().sum().item()
            assert g_rgb > 0 and g_noise > 0, "both branches must receive gradients"
            report["grad_abs_sum"] = {"rgb_stem": g_rgb, "noise_stem": g_noise}
            report["sec_per_step_cpu"] = round(time.time() - t, 2)
        opt.step()
        losses.append(round(loss.item(), 4))
        print(f"step {step}: loss {loss.item():.4f} (bce {parts['bce']:.4f}, dice {parts['dice']:.4f})")
    assert np.isfinite(losses).all() and losses[-1] < losses[0], "loss must decrease on a fixed batch"
    report["overfit_losses"] = losses

    fallback, _ = build_model(cfg, use_noise=False)
    with torch.no_grad():
        assert fallback.eval()(x[:1]).shape == (1, 1, cfg["patch"], cfg["patch"])
    report["fallback_no_noise"] = "forward ok"

    # 4. full-image sliding-window eval + metrics, clean and after JPEG
    model.eval()
    report["eval"] = {}
    for n in cfg["eval_jpeg"]:
        summary, per_image = evaluate(model, items, n_jpeg=n)
        report["eval"][f"jpeg{n}"] = {"summary": summary, "per_image": per_image}
        print(f"eval jpeg x{n}: {summary}")
    report["total_sec"] = round(time.time() - t0, 1)

    Path("results").mkdir(exist_ok=True)
    json.dump(report, open("results/smoke_test.json", "w"), indent=1)
    print(f"SMOKE TEST PASSED in {report['total_sec']} s")


if __name__ == "__main__":
    main()
