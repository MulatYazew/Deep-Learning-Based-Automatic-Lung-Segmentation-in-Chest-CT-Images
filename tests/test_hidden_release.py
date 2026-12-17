"""Release comparison on synthetic data: ct.npy ↔ NIfTI voxel equality under exactly one of the 48 axis
permutation/flip transforms (identity), pixdim == zooms, and the two-release read-only inventory. Uses temporary
folders only — the real hidden-test releases are never touched."""

import nibabel as nib
import numpy as np
import pytest

from src import data_analysis, preprocessing, utils

SHAPE = (12, 12, 5)  # axes 0 and 1 of equal length, like the 512 × 512 hidden grid: swaps are shape-compatible


def _asym(shape=SHAPE, seed=0):
    return np.random.default_rng(seed).integers(-1024, 1000, size=shape).astype(np.float64)


def test_only_identity_matches():
    a = _asym()
    r = data_analysis.compare_hidden_releases(
        np.asfortranarray(a), a.astype(np.int16), (0.97, 0.97, 3.0), (0.97, 0.97, 3.0)
    )
    assert r["n_transforms"] == 48 and r["n_shape_compatible"] == 16
    assert r["identity_equal"] and r["only_identity"] and r["matches"] == ["perm=(0, 1, 2) flips=---"]
    assert r["pixdim_equal"] and r["max_abs_diff_identity"] == 0.0


@pytest.mark.parametrize(
    "transform,expect",
    [
        (lambda a: a[::-1], "perm=(0, 1, 2) flips=F--"),
        (lambda a: np.transpose(a, (1, 0, 2)), "perm=(1, 0, 2) flips=---"),
        (lambda a: a[:, :, ::-1], "perm=(0, 1, 2) flips=--F"),
    ],
)
def test_transformed_release_is_detected(transform, expect):
    a = _asym()
    r = data_analysis.compare_hidden_releases(a, transform(a), (1, 1, 3), (1, 1, 3))
    assert not r["identity_equal"] and r["matches"] == [expect]


def test_value_change_and_pixdim_mismatch_detected():
    a = _asym()
    b = a.copy()
    b[3, 4, 2] += 1
    r = data_analysis.compare_hidden_releases(a, b, (0.977, 0.977, 3.0), (0.977, 3.0, 0.977))
    assert r["matches"] == [] and r["max_abs_diff_identity"] == 1.0 and not r["pixdim_equal"]


def test_array_hash_shared_representation():
    a = _asym()
    assert utils.array_sha256(np.asfortranarray(a)) == utils.array_sha256(a.astype(np.int16))
    with pytest.raises(ValueError):
        utils.array_sha256(a + 0.5)


def test_two_release_inventory_and_loader(tmp_cfg):
    a = _asym()
    nii, npy = tmp_cfg.path("hidden_dir"), tmp_cfg.path("hidden_npy_dir")
    for pid in ("LUNG1-001", "LUNG1-002"):
        (nii / pid).mkdir(parents=True)
        img = nib.Nifti1Image(a.astype(np.int16), np.diag([0.9, 0.9, 3.0, 1.0]))
        nib.save(img, str(nii / pid / tmp_cfg.hidden_ct_name))
        (npy / pid).mkdir(parents=True)
        np.save(npy / pid / tmp_cfg.hidden_npy_pixdim, np.array([0.9, 0.9, 3.0]))
    np.save(npy / "LUNG1-001" / tmp_cfg.hidden_npy_ct, np.asfortranarray(a))  # LUNG1-002: pixdim only
    inv = data_analysis.hidden_inventory(tmp_cfg).set_index("patient")
    assert inv.loc["LUNG1-001", "npy_has_ct"] and not inv.loc["LUNG1-002", "npy_has_ct"]
    assert inv.loc["LUNG1-001", "npy_order"] == "F" and inv.loc["LUNG1-001", "npy_integer_valued"]
    assert inv.loc["LUNG1-001", "npy_sha256_array_int16"] == inv.loc["LUNG1-001", "sha256_array"]
    arr, sp, src = preprocessing.load_hidden_case(tmp_cfg, "LUNG1-001")
    assert src == "npy" and arr.shape == SHAPE and np.allclose(sp, (0.9, 0.9, 3.0))
    with pytest.raises((ValueError, OSError)):
        arr[0, 0, 0] = 5  # memory-mapped read-only
    arr2, _, src2 = preprocessing.load_hidden_case(tmp_cfg, "LUNG1-002")
    assert src2 == "nifti" and np.array_equal(arr2, a)


def test_identity_diff_reports_slice_order():
    a = np.arange(2 * 3 * 4, dtype=np.int16).reshape(2, 3, 4)
    r = data_analysis.compare_hidden_releases(a, a[:, :, ::-1], [1, 1, 3], [1, 1, 3])
    assert r["slice_order_same"] is False and r["n_diff_identity"] > 0 and not r["identity_equal"]
    assert r["matches"] == ["perm=(0, 1, 2) flips=--F"]
    r = data_analysis.compare_hidden_releases(a.astype(np.float64), a, [1, 1, 3], [1, 1, 3])
    assert r["only_identity"] and r["slice_order_same"] and r["mean_abs_diff_identity"] == 0.0


def test_hu_clipping_signature():
    rng = np.random.default_rng(0)
    raw = rng.integers(-1100, 1500, size=(30, 30, 30))
    clipped = np.clip(raw, -1024, 1000)
    sig = data_analysis.hu_clipping_signature(clipped)
    assert sig["max"] == 1000 and sig["frac_above_hi"] == 0 and sig["spike_ratio_hi"] > 50
    assert data_analysis.hu_clipping_signature(raw)["frac_above_hi"] > 0


def test_exact_duplicate_search_finds_copy_and_control():
    rng = np.random.default_rng(1)
    ref = {"R1": rng.integers(-1000, 1000, size=(20, 20, 6)).astype(np.int16)}
    unrelated = {"H1": rng.integers(-1000, 1000, size=(20, 20, 4)).astype(np.int16)}
    r = data_analysis.exact_duplicate_search(unrelated, ref)
    assert r["positive_control_found"] and r["hits"] == {"H1": []}
    copy = {"H2": np.rot90(ref["R1"][:, :, 2:5], 1, axes=(0, 1)).copy()}  # rotated copy of three slices
    r = data_analysis.exact_duplicate_search(copy, ref)
    assert len(r["hits"]["H2"]) == 3
