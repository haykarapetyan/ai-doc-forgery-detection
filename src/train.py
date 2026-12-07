"""Train ForgeryNet (SegFormer-B2, optionally + SRM branch) on 512x512 native-resolution patches.

- fp16 autocast + GradScaler.
- One epoch = one random patch per training image (forged + verified negatives).
- After each epoch: full-image sliding-window validation (same code as eval.py),
  the best checkpoint by val AUC + pixel IoU is kept as best.pt.
- last.pt is written after every epoch with optimizer/scheduler/scaler/RNG state,
  so a killed run continues with --resume.
- Everything is logged to <log_dir>/train.log and <log_dir>/history.jsonl.

Usage:
    python src/train.py --config configs/segformer_b2.yaml --max-steps 50   # timing run
    python src/train.py --config configs/segformer_b2.yaml                  # full run
    python src/train.py --config configs/segformer_b2.yaml --resume         # continue
"""

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import PatchDataset, build_degradation, load_split  # noqa: E402
from eval import evaluate  # noqa: E402
from losses import BCEDiceLoss  # noqa: E402
from model import ForgeryNet  # noqa: E402


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def worker_init(wid):
    # each worker gets its own, reproducible python/numpy RNG (crops, degradations)
    s = torch.initial_seed() % 2**32
    random.seed(s + wid); np.random.seed((s + wid) % 2**32)


def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    log.propagate = False  # a library may configure the root logger; avoid printing twice
    log.handlers.clear()
    for h in (logging.FileHandler(log_dir / "train.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def param_groups(model, lr, head_mult, wd):
    """Pretrained encoder at lr, new decoder at lr * head_mult; no decay on norms/biases."""
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = name.startswith("encoder.")
        no_decay = p.ndim == 1
        key = (is_enc, no_decay)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": lr if enc else lr * head_mult, "weight_decay": 0.0 if nd else wd}
            for (enc, nd), ps in groups.items()]


def warmup_cosine(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return f


@torch.no_grad()
def validate(model, items, cfg, device):
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        summary, _ = evaluate(model, items, device=device, stride=cfg["val"]["stride"], batch=cfg["val"]["batch"])
    model.train()
    return summary


def select_score(summary, rule):
    if rule == "auc+iou":
        return (summary["auc"] or 0) + (summary["pixel_iou"] or 0)
    return summary[rule]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from <ckpt_dir>/last.pt")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps (timing run, no checkpoints)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dc, tc = cfg["data"], cfg["train"]
    ckpt_dir, log_dir = Path(cfg["out"]["ckpt_dir"]), Path(cfg["out"]["log_dir"])
    if args.max_steps:
        log_dir = log_dir / "timing"
    log = setup_logging(log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed_all(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    # negatives: verified pairs ("authentic") unless the config names another key (ablation)
    train_items = load_split(dc["train_split"], dc["splits"], authentic_key=dc.get("negatives"))
    val_items = load_split(dc["val_split"], dc["splits"], authentic_key=dc.get("val_negatives"))
    n_f = sum(m is not None for _, m in train_items)
    log.info(f"config {args.config}: {json.dumps(cfg)}")
    log.info(f"train {len(train_items)} images ({n_f} forged / {len(train_items) - n_f} authentic), val {len(val_items)}")

    ds = PatchDataset(train_items, patch=dc["patch"], p_forged_crop=dc["p_forged_crop"],
                      degrade=build_degradation() if dc["degrade"] else None)
    g = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True, generator=g,
                        num_workers=dc["num_workers"], pin_memory=True, persistent_workers=True,
                        worker_init_fn=worker_init, prefetch_factor=4)

    model = ForgeryNet(cfg["backbone"], pretrained=True, use_noise=cfg["use_noise"]).to(device)
    log.info(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    crit = BCEDiceLoss(cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"]).to(device)
    opt = torch.optim.AdamW(param_groups(model, tc["lr"], tc["head_lr_mult"], tc["weight_decay"]))
    steps_per_epoch = len(loader)
    total = steps_per_epoch * tc["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(tc["warmup_steps"], total))
    use_amp = tc["amp"] == "fp16" and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, step, best = 0, 0, -1.0
    if args.resume and (ckpt_dir / "last.pt").exists():
        st = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_epoch, step, best = st["epoch"] + 1, st["step"], st["best"]
        random.setstate(st["rng"]["py"]); np.random.set_state(st["rng"]["np"]); torch.set_rng_state(st["rng"]["torch"])
        g.manual_seed(cfg["seed"] + start_epoch)  # new shuffle order per resumed epoch
        log.info(f"resumed from epoch {st['epoch']} (step {step}, best {best:.4f})")
    log.info(f"{steps_per_epoch} steps/epoch, {total} total, amp={use_amp}")

    hist = open(log_dir / "history.jsonl", "a")
    model.train()
    t_run = time.time()
    for epoch in range(start_epoch, tc["epochs"]):
        t_ep, t_last, run = time.time(), time.time(), {"loss": 0.0, "bce": 0.0, "dice": 0.0, "n": 0}
        for i, b in enumerate(loader):
            x = b["image"].to(device, non_blocking=True)
            y = b["mask"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss, parts = crit(logits.float(), y)  # loss in fp32 for stability
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            run["loss"] += loss.item(); run["bce"] += parts["bce"].item(); run["dice"] += parts["dice"].item(); run["n"] += 1

            if step % 10 == 0 or (args.max_steps and step == args.max_steps):
                n = run["n"]
                dt = (time.time() - t_last) / 10
                t_last = time.time()
                mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
                log.info(f"ep {epoch} step {step} ({i + 1}/{steps_per_epoch}) loss {run['loss'] / n:.4f} "
                         f"bce {run['bce'] / n:.4f} dice {run['dice'] / n:.4f} lr {sched.get_last_lr()[0]:.2e} "
                         f"{dt:.2f} s/step mem {mem:.1f} GB")
            if args.max_steps and step >= args.max_steps:
                el = time.time() - t_run
                log.info(f"timing run: {step} steps in {el:.0f} s ({el / step:.2f} s/step incl. startup)")
                t = time.time()
                val = validate(model, val_items, cfg, device)
                log.info(f"val pass: {time.time() - t:.0f} s -> {val}")
                return

        train_time = time.time() - t_ep
        rec = {"epoch": epoch, "step": step, "train_loss": run["loss"] / max(run["n"], 1),
               "train_bce": run["bce"] / max(run["n"], 1), "train_dice": run["dice"] / max(run["n"], 1),
               "train_s": round(train_time)}
        if (epoch + 1) % cfg["val"]["every"] == 0 or epoch + 1 == tc["epochs"]:
            t = time.time()
            val = validate(model, val_items, cfg, device)
            rec.update({f"val_{k}": v for k, v in val.items()}, val_s=round(time.time() - t))
            score = select_score(val, cfg["val"]["select"])
            rec["val_select"] = score
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch, "step": step, "val": val, "config": cfg},
                           ckpt_dir / "best.pt")
                rec["best"] = True
        log.info(f"epoch {epoch} done: {json.dumps(rec)}")
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "best": best, "config": cfg,
                    "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}},
                   ckpt_dir / "last.pt.tmp")
        (ckpt_dir / "last.pt.tmp").replace(ckpt_dir / "last.pt")  # atomic: a crash never leaves a broken last.pt
    log.info(f"finished: best val {cfg['val']['select']} = {best:.4f}, total {(time.time() - t_run) / 3600:.2f} h")


if __name__ == "__main__":
    main()
