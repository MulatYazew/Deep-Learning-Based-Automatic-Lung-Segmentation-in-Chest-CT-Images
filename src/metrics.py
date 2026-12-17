"""Evaluation metrics (pure NumPy/SciPy). Justified by Taha & Hanbury (2015): overlap metrics (Dice) are combined with
distance metrics (HD95, ASSD) because they are sensitive to different error types.

Conventions
-----------
* Dice (assignment): 2|P∩G| / (|P|+|G|), no smoothing term; empty vs empty = 1; empty vs non-empty = 0.
  Computed once per patient on the full grid; the primary score is the arithmetic mean over patients.
* Sensitivity TP/(TP+FN) undefined if G empty; precision TP/(TP+FP) undefined if P empty;
  volumetric similarity VS = 1 − |FN−FP|/(2TP+FP+FN) undefined if both empty.
* Surface = mask ∧ ¬erosion(mask, 6-connected element). Distances by ``distance_transform_edt`` with the spacing in
  ARRAY-AXIS order (mm).
* HD95 = max(P95 d(∂P→∂G), P95 d(∂G→∂P)); ASSD = (Σ d(∂P→∂G) + Σ d(∂G→∂P)) / (|∂P| + |∂G|).
* Undefined values are NaN with a reason flag — never replaced by a number.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage as ndi


def dice_binary(p: np.ndarray, g: np.ndarray) -> float:
    """Assignment Dice of two binary arrays (any shape, same shape)."""
    p = p.astype(bool)
    g = g.astype(bool)
    sp, sg = int(p.sum()), int(g.sum())
    if sp + sg == 0:
        return 1.0
    return 2.0 * int((p & g).sum()) / (sp + sg)


def surface(m: np.ndarray) -> np.ndarray:
    """Boundary voxels: mask ∧ ¬erosion(mask, 6-connectivity), border treated as background."""
    st = ndi.generate_binary_structure(3, 1)
    return m & ~ndi.binary_erosion(m, structure=st, border_value=0)


def surface_distances(p: np.ndarray, g: np.ndarray, spacing: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Directed surface distances (mm) ∂P→∂G and ∂G→∂P (computed inside the bounding box of P∪G + 2 voxels)."""
    u = p | g
    pts = np.argwhere(u)
    lo = np.maximum(pts.min(0) - 2, 0)
    hi = np.minimum(pts.max(0) + 3, u.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sp_, sg_ = surface(p[sl]), surface(g[sl])
    dt_g = ndi.distance_transform_edt(~sg_, sampling=spacing)
    dt_p = ndi.distance_transform_edt(~sp_, sampling=spacing)
    return dt_g[sp_], dt_p[sg_]


def seg_metrics(
    pred: np.ndarray, ref: np.ndarray, spacing: Sequence[float], with_distances: bool = True
) -> dict[str, Any]:
    """Per-patient metrics on one grid: dice, sensitivity, precision, vs, hd95_mm, hd_mm, assd_mm, tp/fp/fn, flags."""
    p = pred.astype(bool)
    g = ref.astype(bool)
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    out: dict[str, Any] = dict(dice=dice_binary(p, g), tp=tp, fp=fp, fn=fn)
    flags = []
    out["sensitivity"] = tp / (tp + fn) if (tp + fn) else np.nan
    if not (tp + fn):
        flags.append("sens_undef_G_empty")
    out["precision"] = tp / (tp + fp) if (tp + fp) else np.nan
    if not (tp + fp):
        flags.append("prec_undef_P_empty")
    den = 2 * tp + fp + fn
    out["vs"] = 1 - abs(fn - fp) / den if den else np.nan
    if not den:
        flags.append("vs_undef_both_empty")
    out["hd95_mm"] = out["assd_mm"] = out["hd_mm"] = np.nan
    if with_distances:
        if p.any() and g.any():
            dpg, dgp = surface_distances(p, g, spacing)
            out["hd95_mm"] = float(max(np.percentile(dpg, 95), np.percentile(dgp, 95)))
            out["hd_mm"] = float(max(dpg.max(), dgp.max()))
            out["assd_mm"] = float((dpg.sum() + dgp.sum()) / (len(dpg) + len(dgp)))
        else:
            flags.append("distance_undef_empty_mask")
    out["flags"] = ";".join(flags)
    return out


def bootstrap_ci(x: Sequence[float], n: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over patients (resampling patients with replacement)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    means = np.random.default_rng(seed).choice(x, (n, len(x)), replace=True).mean(1)
    a = (1 - level) / 2 * 100
    return float(np.percentile(means, a)), float(np.percentile(means, 100 - a))


def reliability(scores: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict[str, np.ndarray]:
    """Reliability-diagram statistics (Guo et al. 2017) for voxel scores in [0, 1] and binary labels.
    Returns per-bin mean score (confidence of the positive class), positive fraction, counts, and the ECE
    = Σ_b (n_b/N)|frac_b − conf_b|. Voxels are not independent samples: ECE is a descriptive check."""
    s = np.asarray(scores, float).ravel()
    y = np.asarray(labels, float).ravel()
    idx = np.clip(np.digitize(s, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(float)
    conf = np.bincount(idx, weights=s, minlength=n_bins) / np.maximum(cnt, 1)
    frac = np.bincount(idx, weights=y, minlength=n_bins) / np.maximum(cnt, 1)
    ece = float((cnt / max(cnt.sum(), 1) * np.abs(frac - conf)).sum())
    return dict(conf=conf, frac=frac, count=cnt, ece=ece)
