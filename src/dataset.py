"""Patch dataset at native resolution, messenger-style degradations, split loading.

Key decisions:
- Documents are never resized: 512x512 patches are cropped at native resolution,
  because downscaling erases the inpainting traces.
- Forged regions are tiny (median mask ~1% of the image), so with probability
  `p_forged_crop` the patch is centred near the mask; otherwise it is random.
- Degradations (1-3 JPEG passes, down/upscale, blur) are applied to a slightly
  larger window and the patch is cropped afterwards, so the JPEG 8x8 grid is not
  always aligned to the patch corner (at inference it is not either).
"""

import json
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
GRID_PAD = 16  # extra pixels around the patch so the JPEG grid offset is random
# negatives used by default: "authentic" = verified pairs (differ from the forgery only
# inside the mask). Other keys (authentic_official, *_unverified, *_v1_proxy) are for
# zero-shot comparison with the paper and ablations.
DEFAULT_NEGATIVES = {}


def mask_path_for(image_path: str) -> str:
    """Forged images and masks share filenames: .../images/X.png -> .../masks/X.png."""
    p = Path(image_path)
    return str(p.parent.parent / "masks" / p.name)


def load_split(name: str, splits_file: str = "data/splits.json", authentic_key: str | None = None):
    """Return a list of (image_path, mask_path_or_None) for one split.

    authentic_key overrides the negatives (e.g. "authentic_official" for zero-shot
    comparison with the paper); defaults are in DEFAULT_NEGATIVES.
    """
    s = json.load(open(splits_file))[name]
    key = authentic_key or DEFAULT_NEGATIVES.get(name, "authentic")
    return [(p, mask_path_for(p)) for p in s["forged"]] + [(p, None) for p in s.get(key, [])]


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str | None, shape) -> np.ndarray:
    if path is None:
        return np.zeros(shape[:2], np.uint8)
    return (cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def jpeg_chain(img: np.ndarray, n: int, q_range=(60, 95), rng=random) -> np.ndarray:
    """n successive JPEG passes with random quality (messenger re-sharing)."""
    for _ in range(n):
        img = jpeg(img, rng.randint(*q_range))
    return img


def build_degradation(p_jpeg=0.7, p_resize=0.3, p_blur=0.2):
    """Image-only degradations; the mask is untouched (all are pixel-level)."""
    resize = A.Downscale(scale_range=(0.5, 0.99), p=p_resize)
    blur = A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.1, 0.8), p=p_blur)

    def apply(img: np.ndarray) -> np.ndarray:
        img = resize(image=img)["image"]
        img = blur(image=img)["image"]
        if random.random() < p_jpeg:
            img = jpeg_chain(img, random.randint(1, 3))
        return img

    return apply


def pad_to(img: np.ndarray, mask: np.ndarray, size: int):
    """Pad with white (documents are mostly white) and mask 0 if smaller than size."""
    h, w = mask.shape
    ph, pw = max(size - h, 0), max(size - w, 0)
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    return img, mask


def crop_origin(mask: np.ndarray, size: int, forged_centered: bool, rng=random):
    """Top-left corner of a crop; if forged_centered, the crop contains a mask pixel."""
    h, w = mask.shape
    if forged_centered and mask.any():
        ys, xs = np.nonzero(mask)
        k = rng.randrange(len(ys))
        y0 = ys[k] - rng.randrange(size)
        x0 = xs[k] - rng.randrange(size)
    else:
        y0, x0 = rng.randrange(h - size + 1), rng.randrange(w - size + 1)
    return int(np.clip(y0, 0, h - size)), int(np.clip(x0, 0, w - size))


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class PatchDataset(Dataset):
    """Random 512x512 patches for training/validation.

    items: list of (image_path, mask_path or None) from load_split.
    """

    def __init__(self, items, patch=512, p_forged_crop=0.7, degrade=None, seed=None):
        self.items, self.patch = items, patch
        self.p_forged_crop, self.degrade = p_forged_crop, degrade
        self.rng = random.Random(seed) if seed is not None else random

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, mpath = self.items[i]
        img = read_rgb(path)
        mask = read_mask(mpath, img.shape)
        win = self.patch + (GRID_PAD if self.degrade else 0)
        img, mask = pad_to(img, mask, win)

        y0, x0 = crop_origin(mask, win, self.rng.random() < self.p_forged_crop, self.rng)
        img, mask = img[y0:y0 + win, x0:x0 + win], mask[y0:y0 + win, x0:x0 + win]
        if self.degrade:
            img = self.degrade(img)
            # second crop: random grid offset, keep the forged pixels if we aimed for them
            dy, dx = self.rng.randrange(GRID_PAD + 1), self.rng.randrange(GRID_PAD + 1)
            img = img[dy:dy + self.patch, dx:dx + self.patch]
            mask = mask[dy:dy + self.patch, dx:dx + self.patch]

        return {
            "image": to_tensor(img),
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "label": torch.tensor(float(mpath is not None)),
            "path": path,
        }


def sliding_windows(h: int, w: int, patch: int = 512, stride: int = 384):
    """Top-left corners covering an h x w image (last window flush with the border)."""
    def starts(n):
        if n <= patch:
            return [0]
        s = list(range(0, n - patch + 1, stride))
        return s if s[-1] == n - patch else s + [n - patch]
    return [(y, x) for y in starts(h) for x in starts(w)]
