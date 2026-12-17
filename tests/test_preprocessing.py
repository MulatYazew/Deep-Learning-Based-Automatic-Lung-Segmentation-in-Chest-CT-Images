"""Preprocessing: HU once, clip/window values, crop safety on a synthetic body with lungs, asymmetric phantom identity,
restore_to_grid shape/background, training path == inference path."""

from dataclasses import replace

import numpy as np
import pytest

from src import geometry, preprocessing


def _body_phantom():
    """Ellipsoidal body (40 HU) with two air 'lungs' (−850 HU) and a couch slab, codes LPS, spacing 1×1×2.5 mm."""
    shape = (120, 100, 40)
    x, y, z = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    hu = np.full(shape, -1000.0, np.float32)
    body = ((x - 60) / 50) ** 2 + ((y - 50) / 35) ** 2 < 1
    hu[body] = 40.0
    lungs = np.zeros(shape, np.uint8)
    for cx in (38, 82):
        lung = ((x - cx) / 16) ** 2 + ((y - 45) / 22) ** 2 + ((z - 20) / 15) ** 2 < 1
        lungs[lung] = 1
    hu[lungs > 0] = -850.0
    hu[:, 92:95, :] = 200.0  # couch (posterior, detached)
    return hu, lungs, (1.0, 1.0, 2.5), ("L", "P", "S")


def test_clip_window_values(cfg):
    v = preprocessing.normalise_hu(np.array([-2000, -1000, -300, 400, 3000], np.float32), cfg.window)
    assert np.allclose(v, [0, 0, 0.5, 1, 1])


def test_crop_never_cuts_lung_and_roundtrip(cfg):
    hu, lungs, sp, codes = _body_phantom()
    gm, _ = preprocessing.compute_mapping(hu, sp, codes, cfg)
    lab = preprocessing.forward_label(lungs, gm)
    back = preprocessing.restore_to_grid(lab.astype(np.float32), gm) >= 0.5
    assert back.shape == hu.shape
    lo, hi = np.asarray(gm.crop_lo), np.asarray(gm.crop_hi)
    canon = geometry.reorient(lungs, codes, cfg.canonical_codes)
    assert canon[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].sum() == canon.sum()
    inter = (back & (lungs > 0)).sum()
    assert 2 * inter / (back.sum() + lungs.sum()) > 0.97


def test_asymmetric_phantom_identity(cfg):
    res = preprocessing.phantom_test(cfg)
    assert res["identity_exact"]
    assert res["max_centroid_shift_mm"] < res["target_voxel_mm"]


def test_restore_explicit_background_and_shape(cfg):
    hu, _, sp, codes = _body_phantom()
    x, gm = preprocessing.preprocess_ct(hu, sp, codes, cfg, min_shape=(64, 64, 32))
    assert x.shape == gm.padded_shape and all(s % cfg.pad_multiple == 0 for s in x.shape)
    assert all(a >= b for a, b in zip(x.shape, (64, 64, 32)))
    out = preprocessing.restore_to_grid(np.ones_like(x), gm)
    assert out.shape == hu.shape
    canon = geometry.reorient(out, codes, cfg.canonical_codes)
    lo = gm.crop_lo
    if lo[0] > 0:
        assert canon[: lo[0]].max() == 0  # explicit 0 outside the crop


def test_training_path_equals_inference_path(cfg):
    """Training: native layout + native codes; inference: canonical int16 array + canonical codes."""
    hu, _, sp, codes = _body_phantom()
    x1, g1 = preprocessing.preprocess_ct(hu.astype(np.int16), sp, codes, cfg)
    perm, _ = geometry.orientation_transform(codes, cfg.canonical_codes)
    hu_c = geometry.reorient(hu.astype(np.int16), codes, cfg.canonical_codes)
    x2, g2 = preprocessing.preprocess_ct(hu_c, np.asarray(sp)[perm], cfg.canonical_codes, cfg)
    assert np.abs(x1 - x2).max() == 0


def test_hu_applied_once(synthetic_ct):
    from src import dicom_reader

    files, hu, _ = synthetic_ct
    ct = dicom_reader.load_ct_series(files)
    assert ct.checks["hu_once_max_diff"] <= 0.5 and np.array_equal(ct.image_hu, hu)


# ---------------------------------------------------------------- categorical label resampling (assignment rule)
def test_forward_label_nearest_is_pure_sampling(cfg):
    """nearest: every target voxel copies one source voxel (no new values, no averaging); identity spacing → exact."""
    hu, lungs, sp, codes = _body_phantom()
    gm, _ = preprocessing.compute_mapping(hu, sp, codes, cfg)
    t_nn = preprocessing.forward_label(lungs, gm, "nearest")
    t_lin = preprocessing.forward_label(lungs, gm, "linear_threshold")
    assert t_nn.dtype == np.uint8 and set(np.unique(t_nn)) <= {0, 1}
    assert t_nn.shape == t_lin.shape
    inter = (t_nn & t_lin).sum()
    assert 2 * inter / (t_nn.sum() + t_lin.sum()) > 0.95  # same structure, boundary differences only
    canon_sp = tuple(
        float(s) for s in np.asarray(sp)[list(geometry.orientation_transform(codes, cfg.canonical_codes)[0])]
    )
    gm_id, _ = preprocessing.compute_mapping(hu, sp, codes, replace(cfg, target_spacing=canon_sp))
    t_id = preprocessing.forward_label(lungs, gm_id, "nearest")
    back = preprocessing.restore_to_grid(t_id.astype(np.float32), gm_id, order=0) > 0.5
    assert np.array_equal(back, lungs > 0)  # exact at identity spacing


def test_forward_label_rejects_unknown_method(cfg):
    hu, lungs, sp, codes = _body_phantom()
    gm, _ = preprocessing.compute_mapping(hu, sp, codes, cfg)
    with pytest.raises(ValueError):
        preprocessing.forward_label(lungs, gm, "cubic")


def test_restore_soft_scores_linear_and_labels_nearest(cfg):
    """Soft scores are restored linearly (values in between appear), categorical labels with nearest (only 0/1)."""
    hu, lungs, sp, codes = _body_phantom()
    gm, _ = preprocessing.compute_mapping(hu, sp, codes, cfg)
    t = preprocessing.forward_label(lungs, gm, "nearest").astype(np.float32)
    soft = preprocessing.restore_to_grid(t, gm, order=1)
    cat = preprocessing.restore_to_grid(t, gm, order=0)
    assert ((soft > 0) & (soft < 1)).any() and set(np.unique(cat)) <= {0.0, 1.0}
