"""Synchronised, physically plausible 3D augmentation of (image, mask) patches (Lab L09).

Spatial: rotation (±10° about the cranio-caudal axis = canonical axis 2, ±5° about the others) and isotropic scaling
(0.9–1.1), as ONE affine map defined in millimetres: c_in = S⁻¹ R S (o − o_c)/s + c, S = diag(spacing), so rotations are
rigid in physical space despite anisotropic voxels. Translation comes from random patch placement. CT: linear
interpolation; mask: nearest neighbour (stays categorical). Out-of-volume samples = 0 (= −1000 HU, air).
Intensity (in HU, then back to the window scale): contrast HU' = c·HU + b (about water, c ∈ [0.9, 1.1], |b| ≤ 20 HU),
mild Gaussian blur, Gaussian noise σ ≤ 15 HU. NO left–right mirroring (situs inversus); no arbitrary HU remapping.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage as ndi

from config.config import Config


def crop_patch(
    x: np.ndarray, y: np.ndarray, centre: Sequence[int], patch: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Patch of size `patch` centred at `centre`, shifted to stay inside the volume (x must be ≥ patch)."""
    start = np.clip(np.asarray(centre) - np.asarray(patch) // 2, 0, np.asarray(x.shape) - np.asarray(patch))
    sl = tuple(slice(int(s), int(s) + int(p)) for s, p in zip(start, patch))
    return x[sl].astype(np.float32), y[sl].astype(np.float32)


def rotation(axis: int, deg: float) -> np.ndarray:
    """3×3 rotation by `deg` degrees about array axis `axis`."""
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    a, b = [i for i in range(3) if i != axis]
    R = np.eye(3)
    R[a, a] = c
    R[a, b] = -s
    R[b, a] = s
    R[b, b] = c
    return R


def augment_patch(
    x: np.ndarray,
    y: np.ndarray,
    centre: Sequence[int],
    patch: Sequence[int],
    spacing: Sequence[float],
    rng: np.random.Generator,
    cfg: Config,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Augmented (image, mask) patch around `centre`. x in window units [0, 1], y ∈ {0, 1}; spacing = model-grid
    spacing (mm, canonical axes). force=True applies every transform (gallery only). Returns float32 arrays."""

    def happens(p):
        return force or rng.random() < p

    patch = np.asarray(patch)
    R, s = np.eye(3), 1.0
    if happens(cfg.aug_p_rot):
        R = (
            rotation(2, rng.uniform(-cfg.aug_rot_cc_deg, cfg.aug_rot_cc_deg))
            @ rotation(0, rng.uniform(-cfg.aug_rot_other_deg, cfg.aug_rot_other_deg))
            @ rotation(1, rng.uniform(-cfg.aug_rot_other_deg, cfg.aug_rot_other_deg))
        )
    if happens(cfg.aug_p_scale):
        s = rng.uniform(*cfg.aug_scale)
    if np.allclose(R, np.eye(3)) and s == 1.0:
        xp, yp = crop_patch(x, y, centre, patch)
    else:
        start = np.clip(np.asarray(centre) - patch // 2, 0, np.asarray(x.shape) - patch)
        c_in = start + (patch - 1) / 2.0
        S = np.diag(np.asarray(spacing, float))
        M = np.linalg.inv(S) @ R @ S / s
        offset = c_in - M @ ((patch - 1) / 2.0)
        xp = ndi.affine_transform(x, M, offset=offset, output_shape=tuple(patch), order=1, mode="constant", cval=0.0)
        yp = ndi.affine_transform(y, M, offset=offset, output_shape=tuple(patch), order=0, mode="constant", cval=0)
        xp, yp = xp.astype(np.float32), yp.astype(np.float32)
    lo, hi = cfg.window
    width = hi - lo
    c = rng.uniform(*cfg.aug_contrast) if happens(cfg.aug_p_contrast) else 1.0
    b = rng.uniform(-cfg.aug_offset_hu, cfg.aug_offset_hu) if happens(cfg.aug_p_offset) else 0.0
    if c != 1.0 or b != 0.0:
        xp = ((c * (xp * width + lo) + b) - lo) / width
    if happens(cfg.aug_p_blur):
        xp = ndi.gaussian_filter(xp, rng.uniform(*cfg.aug_blur_sigma_vox))
    if happens(cfg.aug_p_noise):
        xp = xp + rng.normal(0, rng.uniform(0, cfg.aug_noise_sigma_hu) / width, xp.shape).astype(np.float32)
    return np.clip(xp, 0, 1).astype(np.float32), yp.astype(np.float32)
