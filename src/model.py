"""SegFormer-B2 RGB branch + fixed SRM noise branch, fused at 4 levels.

RGB branch: MiT-B2 encoder (nvidia/mit-b2), 4 feature maps at strides 4/8/16/32
with 64/128/320/512 channels.
Noise branch: 30 fixed SRM high-pass filters (Fridrich & Kodovsky rich model)
on the grayscale image suppress content and keep the local noise residual where
inpainting leaves traces; a small CNN brings it to the same 4 strides.
Fusion: concat RGB+noise per level -> 1x1 conv back to RGB width.
Decoder: SegFormer all-MLP head (project each level to 256, upsample to 1/4,
concat, fuse, predict 1 channel), then bilinear upsampling to input size.
Set use_noise=False for the fallback (plain SegFormer-B2).
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import SegformerConfig, SegformerModel

from dataset import IMAGENET_MEAN, IMAGENET_STD


# ---------------------------------------------------------------- SRM filters

def srm_kernels() -> np.ndarray:
    """The 30 basic SRM kernels as 5x5 arrays (smaller ones embedded centrally)."""
    ks = []

    def emb3(k3):
        k = np.zeros((5, 5)); k[1:4, 1:4] = k3; return k

    dirs = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    for dy, dx in dirs:  # 1st order: x(neighbour) - x(centre), 8 directions
        k = np.zeros((5, 5)); k[2, 2] = -1; k[2 + dy, 2 + dx] = 1; ks.append(k)
    for dy, dx in dirs[::2]:  # 2nd order: [1 -2 1] along 4 axes, /2
        k = np.zeros((5, 5)); k[2, 2] = -2; k[2 + dy, 2 + dx] = 1; k[2 - dy, 2 - dx] = 1; ks.append(k / 2)
    for dy, dx in dirs:  # 3rd order: [1 -3 3 -1] along 8 directions, /3
        k = np.zeros((5, 5))
        for off, c in zip((-1, 0, 1, 2), (1, -3, 3, -1)):
            k[2 + off * dy, 2 + off * dx] += c
        ks.append(k / 3)
    sq3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], float)
    ks.append(emb3(sq3) / 4)  # SQUARE 3x3
    e3 = sq3.copy(); e3[2] = 0
    for r in range(4):  # EDGE 3x3, 4 rotations
        ks.append(emb3(np.rot90(e3, r)) / 4)
    sq5 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                    [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], float)
    ks.append(sq5 / 12)  # SQUARE 5x5
    e5 = sq5.copy(); e5[3:] = 0
    for r in range(4):  # EDGE 5x5, 4 rotations
        ks.append(np.rot90(e5, r) / 12)
    assert len(ks) == 30
    return np.stack(ks).astype(np.float32)


class SRMConv(nn.Module):
    """Fixed (non-trainable) SRM filtering of the grayscale image, with truncation."""

    def __init__(self, threshold: float = 3.0):
        super().__init__()
        self.register_buffer("weight", torch.from_numpy(srm_kernels())[:, None])  # (30,1,5,5)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.threshold = threshold

    def forward(self, x):
        rgb255 = (x * self.std + self.mean) * 255  # undo normalisation: SRM works on pixel values
        gray = (0.299 * rgb255[:, 0] + 0.587 * rgb255[:, 1] + 0.114 * rgb255[:, 2])[:, None]
        r = F.conv2d(gray, self.weight, padding=2)
        return r.clamp(-self.threshold, self.threshold) / self.threshold  # TLU, as in SRM / RGB-N


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class NoiseBranch(nn.Module):
    """SRM residual -> feature maps at strides 4, 8, 16, 32."""

    def __init__(self, widths=(32, 64, 128, 256)):
        super().__init__()
        self.srm = SRMConv()
        self.stem = nn.Sequential(conv_bn(30, widths[0], 2), conv_bn(widths[0], widths[0], 2))  # /4
        self.stages = nn.ModuleList([conv_bn(widths[i], widths[i + 1], 2) for i in range(3)])     # /8 /16 /32

    def forward(self, x):
        f = self.stem(self.srm(x))
        feats = [f]
        for s in self.stages:
            f = s(f)
            feats.append(f)
        return feats


# ---------------------------------------------------------------- full model

class ForgeryNet(nn.Module):
    def __init__(self, backbone: str = "nvidia/mit-b2", pretrained: bool = True, use_noise: bool = True,
                 decoder_dim: int = 256, noise_widths=(32, 64, 128, 256)):
        super().__init__()
        if pretrained:
            self.encoder = SegformerModel.from_pretrained(backbone)
        else:  # offline / smoke tests: same architecture, random weights
            self.encoder = SegformerModel(SegformerConfig.from_pretrained(backbone))
        rgb_widths = self.encoder.config.hidden_sizes  # [64, 128, 320, 512] for B2
        self.use_noise = use_noise
        if use_noise:
            self.noise = NoiseBranch(noise_widths)
            self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(r + n, r, 1, bias=False), nn.BatchNorm2d(r), nn.ReLU(inplace=True))
                                       for r, n in zip(rgb_widths, noise_widths)])
        self.proj = nn.ModuleList([nn.Conv2d(r, decoder_dim, 1) for r in rgb_widths])
        self.head = nn.Sequential(
            nn.Conv2d(4 * decoder_dim, decoder_dim, 1, bias=False), nn.BatchNorm2d(decoder_dim), nn.ReLU(inplace=True),
            nn.Dropout2d(0.1), nn.Conv2d(decoder_dim, 1, 1))

    def forward(self, x):
        """x: normalised RGB (B,3,H,W) -> mask logits (B,1,H,W)."""
        feats = list(self.encoder(pixel_values=x, output_hidden_states=True).hidden_states)  # 4 x (B,C,h,w)
        if self.use_noise:
            nfeats = self.noise(x)
            feats = [fz(torch.cat([f, F.interpolate(n, size=f.shape[-2:], mode="bilinear", align_corners=False)], 1))
                     for f, n, fz in zip(feats, nfeats, self.fuse)]
        size = feats[0].shape[-2:]
        up = [F.interpolate(p(f), size=size, mode="bilinear", align_corners=False) for f, p in zip(feats, self.proj)]
        logits = self.head(torch.cat(up[::-1], 1))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def image_score(prob: torch.Tensor, k_frac: float = 0.001, k_min: int = 64) -> torch.Tensor:
    """Image-level score = mean of the top-k mask probabilities (k = 0.1% of pixels).

    Forged fields are small, so a global mean would drown them; max alone is noisy.
    """
    flat = prob.flatten(1)
    k = max(k_min, int(flat.shape[1] * k_frac))
    return flat.topk(min(k, flat.shape[1]), dim=1).values.mean(1)
