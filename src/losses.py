"""Training loss (torch only): L = α·(1 − SoftDice_ε) + β·BCEWithLogits.

Soft Dice (Lab L11) uses sigmoid probabilities, is computed over the whole batch (batch-level: one ratio for all
voxels of all patches) and has a smoothing ε that keeps it defined for empty patches. It differs from the evaluation
Dice, which is binarised, has no ε and is computed once per patient on the full delivered grid.
BCE gives well-behaved per-voxel gradients early in training, when soft Dice is flat.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_dice(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Batch-level soft Dice of sigmoid(logits) vs target (same shape (B, 1, X, Y, Z), target ∈ {0, 1})."""
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    return (2 * inter + eps) / (p.sum() + target.sum() + eps)


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.5, beta: float = 0.5,
                  eps: float = 1e-5) -> torch.Tensor:
    """α·(1 − SoftDice_ε) + β·mean BCEWithLogits. Scalar tensor."""
    return alpha * (1 - soft_dice(logits, target, eps)) + beta * F.binary_cross_entropy_with_logits(logits, target)
