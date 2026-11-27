"""BCE + soft Dice for tiny forged regions.

Dice is computed over the whole batch (all pixels of all patches pooled), not per
image: most patches contain no forged pixel at all (authentic images, random
crops), and per-image Dice is undefined/unstable there. eps smooths the ratio
when the batch has no positives.
"""

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits).flatten()
    t = target.flatten()
    inter = (p * t).sum()
    return 1 - (2 * inter + eps) / (p.sum() + t.sum() + eps)


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, pos_weight: float | None = None, eps: float = 1.0):
        super().__init__()
        self.bce_weight, self.dice_weight, self.eps = bce_weight, dice_weight, eps
        self.register_buffer("pos_weight", torch.tensor(pos_weight) if pos_weight else None)

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        dice = soft_dice_loss(logits, target, self.eps) if self.dice_weight else logits.new_zeros(())
        return self.bce_weight * bce + self.dice_weight * dice, {"bce": bce.detach(), "dice": dice.detach()}
