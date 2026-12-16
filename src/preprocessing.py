"""Input-only CT preprocessing and its exact inverse (CLAUDE.md §7 Phase 4, rule 4–5 of the assignment).

``preprocess_ct(ct_hu, spacing, codes, cfg)`` is THE single preprocessing function for training, validation, internal
test and hidden test:

1. reorient to ``cfg.canonical_codes`` (explicit permutation/flips; identity for the hidden test);
2. clip HU to ``cfg.hu_clip`` (= range of the hidden release);
3. body mask (> ``cfg.body_threshold_hu`` → opening → largest component → per-slice hole fill) → bbox + margin → crop;
4. resample to ≈ ``cfg.target_spacing`` (linear; explicit output shape n_out = round(n_in·s/t); centre-aligned
   map c = (o + ½)·z − ½ with z = n_in/n_out; implemented with ``ndi.affine_transform`` = ``map_coordinates`` with an
   affine coordinate map);
5. window ``cfg.window`` → [0, 1];
6. pad (value 0 = air) to a multiple of ``cfg.pad_multiple`` and at least ``min_shape``;
7. quantise to float16 and back (the RAM/disk cache stores float16, so training and inference see identical values).

``restore_to_grid(score, mapping)`` unpads, inverse-resamples (linear for soft scores, nearest for labels) onto the
crop grid with an explicit output shape, pastes into an explicit zero background and undoes the reorientation.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from config.config import Config
from src import geometry
from src.geometry import GridMapping


def body_mask(ct_hu: np.ndarray, threshold: float = -500.0, opening_iter: int = 2) -> np.ndarray:
    """Input-only body mask (bool, same shape). Tissue > threshold → binary opening with a 3×3×1 element
    (detaches the couch) → largest 3D component → per-axial-slice hole filling (lungs are inside the body).
    Axial slices are along array axis 2 in every layout used here."""
    m = ct_hu > threshold
    if opening_iter > 0:
        m = ndi.binary_opening(m, structure=np.ones((3, 3, 1), bool), iterations=opening_iter)
    lab, nlab = ndi.label(m)
    if nlab == 0:
        return m
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    m = lab == int(np.argmax(sizes))
    for k in range(m.shape[2]):
        m[:, :, k] = ndi.binary_fill_holes(m[:, :, k])
    return m


def load_hidden_ct(cfg: Config, folder: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Delivered hidden CT in its exact on-disk voxel order (never modified) and the spacing from the NIfTI zooms
    (pixdim[1..3] are the spacings of array axes 0..2 by the NIfTI-1 standard). Returns (array, spacing mm)."""
    import nibabel as nib
    img = nib.load(str(Path(folder) / cfg.hidden_ct_name))
    return np.asanyarray(img.dataobj), np.asarray(img.header.get_zooms()[:3], float)


def _resample(arr: np.ndarray, zoom: Sequence[float], out_shape: Sequence[int], order: int, inverse: bool) -> np.ndarray:
    """Axis-aligned centre-aligned resampling. forward: c = (o + ½)·z − ½ ; inverse: c = (o + ½)/z − ½."""
    z = np.asarray(zoom, float)
    matrix, offset = (1.0 / z, 0.5 / z - 0.5) if inverse else (z, 0.5 * z - 0.5)
    return ndi.affine_transform(arr, matrix, offset=offset, output_shape=tuple(int(s) for s in out_shape),
                                order=order, mode="nearest", prefilter=False)


def compute_mapping(ct_hu: np.ndarray, spacing: Sequence[float], codes: Sequence[str], cfg: Config,
                    min_shape: Sequence[int] = (0, 0, 0)) -> Tuple[GridMapping, np.ndarray]:
    """Input-only geometry (reorientation, body crop, resampled and padded shapes).
    Returns the GridMapping and the clipped canonical-layout CT (float32 HU)."""
    codes = tuple(str(c) for c in codes)
    canon = tuple(cfg.canonical_codes)
    perm, _ = geometry.orientation_transform(codes, canon)
    ct_c = geometry.reorient(ct_hu, codes, canon).astype(np.float32)
    np.clip(ct_c, *cfg.hu_clip, out=ct_c)
    sp = np.asarray(spacing, float)[perm]
    body = body_mask(ct_c, cfg.body_threshold_hu, cfg.body_opening_iter)
    if body.any():
        pts = np.argwhere(body)
        lo, hi = pts.min(0), pts.max(0) + 1
    else:
        lo, hi = np.zeros(3, int), np.array(ct_c.shape)
    m = np.ceil(cfg.crop_margin_mm / sp).astype(int)
    lo = np.maximum(lo - m, 0); hi = np.minimum(hi + m, ct_c.shape)
    crop = hi - lo
    out = np.maximum(1, np.round(crop * sp / np.asarray(cfg.target_spacing, float))).astype(int)
    zoom = crop / out
    pm = cfg.pad_multiple
    padded = np.maximum(np.ceil(out / pm) * pm, np.asarray(min_shape))
    padded = (np.ceil(padded / pm) * pm).astype(int)
    gm = GridMapping(codes, canon, tuple(int(s) for s in ct_hu.shape), tuple(int(s) for s in ct_c.shape),
                     tuple(float(s) for s in sp), tuple(int(v) for v in lo), tuple(int(v) for v in hi),
                     tuple(float(v) for v in zoom), tuple(int(v) for v in out), tuple(int(v) for v in padded))
    return gm, ct_c


def forward_grid(arr_canon: np.ndarray, gm: GridMapping, order: int, pad_value: float = 0.0) -> np.ndarray:
    """Canonical-layout array → crop → resample → pad (geometry only). float32 output, shape gm.padded_shape."""
    lo, hi = gm.crop_lo, gm.crop_hi
    c = arr_canon[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    r = _resample(c.astype(np.float32), gm.zoom, gm.resampled_shape, order, inverse=False)
    out = np.full(gm.padded_shape, pad_value, np.float32)
    rs = gm.resampled_shape
    out[:rs[0], :rs[1], :rs[2]] = r
    return out


def normalise_hu(ct_clipped: np.ndarray, window: Tuple[float, float]) -> np.ndarray:
    """Window [lo, hi] HU → [0, 1] (linear; a fixed physical scale, not per-volume z-scoring)."""
    lo, hi = window
    return ((np.clip(ct_clipped, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def preprocess_ct(ct_hu: np.ndarray, spacing: Sequence[float], codes: Sequence[str], cfg: Config,
                  min_shape: Sequence[int] = (0, 0, 0)) -> Tuple[np.ndarray, GridMapping]:
    """THE input-only preprocessing (see module docstring). ct_hu: HU array in layout `codes` (any dtype);
    spacing: mm per array axis. Returns x (float32 in [0, 1], shape mapping.padded_shape, canonical layout)
    and the GridMapping."""
    gm, ct_c = compute_mapping(ct_hu, spacing, codes, cfg, min_shape)
    x = forward_grid(normalise_hu(ct_c, cfg.window), gm, order=1, pad_value=0.0)
    return x.astype(np.float16).astype(np.float32), gm


def forward_label(mask: np.ndarray, gm: GridMapping) -> np.ndarray:
    """Reference mask (source layout) → model grid (training target): linear interpolation of 0/1, threshold 0.5.
    Training targets only — never used at inference."""
    m = geometry.reorient(mask, gm.src_codes, gm.dst_codes)
    return (forward_grid(m.astype(np.float32), gm, order=1) >= 0.5).astype(np.uint8)


def restore_to_grid(score: np.ndarray, gm: GridMapping, order: int = 1) -> np.ndarray:
    """Model-grid array → delivered grid (shape gm.orig_shape, source layout). order=1 for soft scores (threshold
    afterwards), order=0 for categorical labels. Outside the crop the value is an explicit 0."""
    rs = gm.resampled_shape
    s = score[:rs[0], :rs[1], :rs[2]].astype(np.float32)
    lo, hi = np.asarray(gm.crop_lo), np.asarray(gm.crop_hi)
    back = _resample(s, gm.zoom, hi - lo, order, inverse=True)
    full = np.zeros(gm.canon_shape, np.float32)
    full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = back
    out = geometry.reorient(full, gm.dst_codes, gm.src_codes)
    assert out.shape == tuple(gm.orig_shape)
    return out


def make_asymmetric_phantom() -> Dict[str, Any]:
    """Non-cubic, anisotropic phantom with 8 distinct, asymmetric octant blocks and unusual source codes."""
    shape, sp, codes = (61, 47, 29), (0.8, 1.1, 2.7), ("R", "S", "A")
    hu = np.full(shape, -1024.0, np.float32)
    lab = np.zeros(shape, np.int16)
    body = (slice(6, 55), slice(5, 42), slice(3, 26))
    hu[body] = 40.0
    mid = [(b.start + b.stop) // 2 for b in body]
    k = 1
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sl = tuple(slice(body[i].start + 2, mid[i] - 1) if s == 0 else slice(mid[i] + 1, body[i].stop - 2)
                           for i, s in enumerate((a, b, c)))
                sl = tuple(slice(s.start, s.start + max(2, (s.stop - s.start) * (i + 2) // 5)) for i, s in enumerate(sl))
                lab[sl] = k; k += 1
    return dict(hu=hu, lab=lab, spacing=sp, codes=codes)


def phantom_test(cfg: Config) -> Dict[str, Any]:
    """(a) target spacing = native spacing → nearest forward + inverse reproduces labels exactly;
    (b) configured target spacing → every octant centroid moves < 1 target voxel (detects flips/permutations)."""
    ph = make_asymmetric_phantom()
    hu, lab, sp, codes = ph["hu"], ph["lab"], ph["spacing"], ph["codes"]
    perm, _ = geometry.orientation_transform(codes, cfg.canonical_codes)
    cfg_id = replace(cfg, target_spacing=tuple(float(s) for s in np.asarray(sp)[perm]))
    lab_c = geometry.reorient(lab, codes, cfg.canonical_codes)
    gm, _ = compute_mapping(hu, sp, codes, cfg_id)
    back = restore_to_grid(forward_grid(lab_c.astype(np.float32), gm, order=0), gm, order=0)
    res = dict(identity_exact=bool(np.array_equal(back.astype(np.int16), lab)))
    gm2, _ = compute_mapping(hu, sp, codes, cfg)
    back2 = restore_to_grid(forward_grid(lab_c.astype(np.float32), gm2, order=0), gm2, order=0)
    shifts = []
    for v in range(1, 9):
        c0 = np.argwhere(lab == v).mean(0) * np.asarray(sp)
        c1 = np.argwhere(back2 == v).mean(0) * np.asarray(sp)
        shifts.append(float(np.linalg.norm(c0 - c1)))
    res.update(max_centroid_shift_mm=max(shifts), target_voxel_mm=float(min(cfg.target_spacing)))
    return res
