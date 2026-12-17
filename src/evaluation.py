"""Full-volume prediction and patient-level evaluation.

Sliding window: step = patch·(1 − overlap); each patch prediction weighted by a separable Gaussian (σ = patch/8), so
low-context patch borders count less; weights normalised voxel-wise. Scores are restored to the ORIGINAL grid with
``preprocessing.restore_to_grid`` (soft, linear) and thresholded only there. Metrics use the native spacing in
array-axis order (asserted against the affine).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

from config.config import Config
from src import dataset, metrics, preprocessing
from src.model import ResUNet3D


def gaussian_importance(patch: Sequence[int]) -> np.ndarray:
    """Separable Gaussian weight map (max 1, floor 1e-3) of shape `patch`."""
    g = np.ones(patch, np.float32)
    for ax, n in enumerate(patch):
        c, s = (n - 1) / 2, n / 8
        w = np.exp(-0.5 * ((np.arange(n) - c) / s) ** 2).astype(np.float32)
        shape = [1, 1, 1]
        shape[ax] = n
        g = g * w.reshape(shape)
    return np.maximum(g / g.max(), 1e-3)


def window_starts(n: int, p: int, overlap: float) -> list[int]:
    """Patch start positions along one axis covering [0, n) (last window flush with the end)."""
    st = max(1, int(p * (1 - overlap)))
    pos = list(range(0, max(n - p, 0) + 1, st))
    if pos[-1] != n - p:
        pos.append(n - p)
    return pos


@torch.no_grad()
def sliding_window_predict(
    model: torch.nn.Module, x: np.ndarray, patch: Sequence[int], device: str, overlap: float = 0.5, batch: int = 2
) -> np.ndarray:
    """Soft score in [0, 1] (float32, shape x.shape) on the model grid. x must be ≥ patch on every axis."""
    model.eval()
    patch = tuple(int(p) for p in patch)
    steps = [window_starts(n, p, overlap) for n, p in zip(x.shape, patch)]
    w = gaussian_importance(patch)
    acc = np.zeros(x.shape, np.float32)
    wsum = np.zeros(x.shape, np.float32)
    coords = [(i, j, k) for i in steps[0] for j in steps[1] for k in steps[2]]
    for b0 in range(0, len(coords), batch):
        cb = coords[b0 : b0 + batch]
        xb = np.stack([x[i : i + patch[0], j : j + patch[1], k : k + patch[2]] for i, j, k in cb])[:, None]
        pr = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(xb)).to(device))).float().cpu().numpy()[:, 0]
        for (i, j, k), p in zip(cb, pr):
            acc[i : i + patch[0], j : j + patch[1], k : k + patch[2]] += p * w
            wsum[i : i + patch[0], j : j + patch[1], k : k + patch[2]] += w
    return acc / np.maximum(wsum, 1e-8)


POST_RULES = ("none", "keep_2", "size_filter")


def post_rule(post: Any) -> str:
    """Normalise a post-processing setting: legacy bool (True → keep_2, False → none), the alias ``keep2``, or a
    rule name from ``POST_RULES``."""
    if isinstance(post, (bool, np.bool_)):
        return "keep_2" if post else "none"
    if post == "keep2":
        return "keep_2"
    if post not in POST_RULES:
        raise ValueError(f"unknown post-processing rule {post!r}; expected one of {POST_RULES}")
    return str(post)


def postprocess(mask: np.ndarray, rule: Any = "keep_2", keep: int = 2, min_frac: float = 0.01) -> np.ndarray:
    """Input-only component filtering of a thresholded prediction.

    Parameters
    ----------
    mask : ndarray, any shape (here the delivered grid), values {0, 1}
        Thresholded prediction *before* post-processing. Its foreground count is the reference volume V.
    rule : {"none", "keep_2" (alias "keep2"), "size_filter"}
        * ``none``: unchanged.
        * ``keep_2``: keep the ``keep`` largest 26-connected components among those with ≥ ``min_frac``·V voxels.
        * ``size_filter``: remove every 26-connected component with < ``min_frac``·V voxels, with no count cap, so
          a lung split into several large parts by a tumour or atelectasis survives.

    Returns
    -------
    ndarray, same shape, uint8 {0, 1}. An empty input is returned as an empty mask by every rule.
    """
    rule = post_rule(rule)
    m = np.asarray(mask) > 0
    if rule == "none" or not m.any():
        return m.astype(np.uint8)
    lab, _ = ndi.label(m, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = [o for o in np.argsort(sizes)[::-1] if sizes[o] > 0 and sizes[o] >= min_frac * m.sum()]
    return np.isin(lab, big[:keep] if rule == "keep_2" else big).astype(np.uint8)


def component_report(raw: np.ndarray, post: np.ndarray, voxel_ml: float) -> dict[str, Any]:
    """What post-processing removed (reporting only): 26-connected components before/after and removed volume (mL)."""
    s = np.ones((3, 3, 3), bool)
    removed = (raw > 0) & (post == 0)
    return dict(
        components_before_post=int(ndi.label(raw, structure=s)[1]),
        components_after_post=int(ndi.label(post, structure=s)[1]),
        components_removed=int(ndi.label(removed, structure=s)[1]),
        removed_volume_mL=float(removed.sum() * voxel_ml),
    )


def binarise(prob: np.ndarray, thr: float, post: Any, cfg: Config) -> np.ndarray:
    """Frozen decision rule: threshold, then post-processing rule (see ``postprocess``) → uint8 {0, 1}."""
    m = (prob >= thr).astype(np.uint8)
    return postprocess(m, post, cfg.post_keep, cfg.post_min_frac)


def summarise(df: pd.DataFrame, col: str = "dice", n_boot: int = 10000) -> dict[str, float]:
    """mean ± SD, median, IQR, min/max, bootstrap 95 % CI over patients, undefined count."""
    x = df[col].dropna()
    lo, hi = metrics.bootstrap_ci(x.values, n_boot)
    return dict(
        n=len(x),
        n_undefined=int(df[col].isna().sum()),
        mean=x.mean(),
        sd=x.std(ddof=1),
        median=x.median(),
        q1=x.quantile(0.25),
        q3=x.quantile(0.75),
        min=x.min(),
        max=x.max(),
        ci95_lo=lo,
        ci95_hi=hi,
    )


def load_model(path: Path, device: str) -> ResUNet3D:
    """ResUNet3D from one of OUR checkpoints (architecture stored inside; no foreign weights exist)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ResUNet3D(ck["config"]["base"], ck["config"].get("levels", 4)).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def predict_case_prob(cfg: Config, model, case: dict[str, Any], patch, device: str) -> np.ndarray:
    """Soft score of a model-ready case restored to its original grid."""
    return preprocessing.restore_to_grid(
        sliding_window_predict(model, case["x"], patch, device, cfg.sw_overlap), case["mapping"]
    )


def eval_cases(
    cfg: Config,
    model,
    cases: list[dict[str, Any]],
    patch,
    thr: float,
    post: bool,
    purpose: str,
    device: str,
    keep_probs: bool = False,
    distances: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per-patient metrics on the original LCTSC grid; optionally returns the soft scores."""
    rows, probs = [], {}
    for c in cases:
        prob = predict_case_prob(cfg, model, c, patch, device)
        d = dataset.load_case(cfg, c["pid"], purpose=purpose)
        sp = np.asarray(d["spacing"], float)
        assert np.allclose(np.linalg.norm(d["affine"][:3, :3], axis=0), sp), "spacing not in array-axis order"
        pred = binarise(prob, thr, post, cfg)
        r = dict(
            PatientID=c["pid"], site=dataset.site_of(c["pid"]), **metrics.seg_metrics(pred, d["lung"], sp, distances)
        )
        vox_l = float(np.prod(sp)) / 1e6
        r.update(vol_pred_L=float(pred.sum()) * vox_l, vol_ref_L=float(d["lung"].sum()) * vox_l)
        rows.append(r)
        if keep_probs:
            probs[c["pid"]] = prob
    return pd.DataFrame(rows), probs


def threshold_post_sweep(cfg: Config, probs: dict[str, np.ndarray], refs: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mean/min validation Dice for every threshold in cfg.thresholds_sweep × every rule in cfg.post_candidates."""
    rows = []
    for thr in cfg.thresholds_sweep:
        raw = {p: (probs[p] >= thr).astype(np.uint8) for p in probs}
        for rule in cfg.post_candidates:
            ds = [
                metrics.dice_binary(postprocess(raw[p], rule, cfg.post_keep, cfg.post_min_frac), refs[p]) for p in probs
            ]
            rows.append(
                dict(
                    threshold=thr,
                    postprocess=post_rule(rule),
                    mean_dice=float(np.mean(ds)),
                    min_dice=float(np.min(ds)),
                    per_patient=json.dumps([round(x, 5) for x in ds]),
                )
            )
    return pd.DataFrame(rows)


def select_threshold_post(
    ab: pd.DataFrame, default: float = 0.5, min_gain: float = 0.002, tie_margin: float = 0.002
) -> tuple[float, str]:
    """Selection rule fixed before any post-processed validation Dice was computed (validation patients only).

    1. Threshold: ``default`` unless another threshold of the sweep (no post-processing) gains > ``min_gain`` mean Dice.
    2. Post-processing at that threshold: the rule with the highest mean Dice. If that is ``keep_2`` and
       ``size_filter`` is within ``tie_margin`` of it, choose ``size_filter``, which cannot delete a large lung part.

    ``ab`` is the output of ``threshold_post_sweep``. Returns (threshold, rule).
    """
    ab = ab.assign(postprocess=ab.postprocess.map(post_rule))
    raw = ab[ab.postprocess == "none"]
    base = raw[raw.threshold == default].iloc[0]
    best = raw.sort_values("mean_dice", ascending=False).iloc[0]
    thr = float(best.threshold) if best.mean_dice - base.mean_dice > min_gain else default
    at = ab[ab.threshold == thr].set_index("postprocess")["mean_dice"].astype(float)
    rule = str(at.idxmax())
    if rule == "keep_2" and "size_filter" in at.index and at["keep_2"] - at["size_filter"] < tie_margin:
        rule = "size_filter"
    return thr, rule


def calibration(
    cfg: Config, probs: dict[str, np.ndarray], refs: dict[str, dict[str, Any]], step: int = 20
) -> dict[str, Any]:
    """Reliability statistics of voxel scores inside the body mask (1/step subsample) on validation patients."""
    s, y = [], []
    for p, prob in probs.items():
        d = refs[p]
        body = preprocessing.body_mask(
            np.clip(d["image_hu"].astype(np.float32), *cfg.hu_clip), cfg.body_threshold_hu, cfg.body_opening_iter
        )
        s.append(prob[body][::step])
        y.append(d["lung"][body][::step])
    return metrics.reliability(np.concatenate(s), np.concatenate(y))
