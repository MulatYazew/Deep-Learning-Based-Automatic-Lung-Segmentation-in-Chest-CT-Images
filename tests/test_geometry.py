"""Geometry: affine round trips (oblique, anisotropic), slice sorting by t_k with shuffled files, reorientation with
affine update, voxel volume = |det|, GridMapping JSON."""

import itertools

import numpy as np
import pytest

from src import dicom_reader, geometry


def _random_rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


@pytest.mark.parametrize("seed", range(5))
def test_roundtrip_oblique_anisotropic(seed):
    R = _random_rotation(seed)
    iop = np.r_[R[:, 0], R[:, 1]]
    A = geometry.affine_from_dicom(iop, [12.3, -40.1, 7.7], [0.71, 0.93], 2.5)
    assert geometry.affine_roundtrip_error(A, (64, 48, 30), n=1000, seed=seed) < 1e-9
    assert np.allclose(geometry.spacing_from_affine(A), [0.93, 0.71, 2.5])
    assert np.isclose(geometry.voxel_volume_mm3(A), 0.93 * 0.71 * 2.5)


def test_slice_normal_and_sorting_with_shuffled_files(synthetic_ct):
    files, hu, A = synthetic_ct
    ct = dicom_reader.load_ct_series(files)
    assert np.array_equal(ct.image_hu, hu)  # correct order + HU applied once
    assert np.allclose(ct.affine, A)
    assert ct.checks["slice_irregularity_mm"] < 1e-9
    assert ct.checks["hu_once_max_diff"] == 0
    assert ct.checks["affine_vs_ipp_err_mm"] < 1e-9


def test_t_k_uses_normal_not_z():
    iop = [0, 1, 0, 0, 0, -1]  # sagittal: n = u × v = (-1, 0, 0)
    n = geometry.slice_normal(iop)
    assert np.allclose(n, [-1, 0, 0])
    ipps = np.array([[5.0, 0, 0], [3.0, 0, 0], [4.0, 0, 0]])
    assert list(np.argsort(geometry.slice_positions(iop, ipps))) == [0, 2, 1]


@pytest.mark.parametrize("dst", [("L", "A", "S"), ("S", "R", "P"), ("A", "I", "L")])
def test_reorient_inverse_and_affine(dst):
    src = ("L", "P", "S")
    a = np.arange(5 * 6 * 7).reshape(5, 6, 7)
    A = np.diag([0.8, 0.9, 2.5, 1.0])
    A[:3, 3] = [1, 2, 3]
    b = geometry.reorient(a, src, dst)
    assert np.array_equal(geometry.reorient(b, dst, src), a)
    B = geometry.reorient_affine(A, a.shape, src, dst)
    assert geometry.lps_codes_from_affine(B) == tuple(dst)
    # every voxel keeps its physical position
    for idx in itertools.islice(np.ndindex(b.shape), 0, None, 37):
        val = b[idx]
        src_idx = np.argwhere(a == val)[0]
        assert np.allclose(geometry.apply_affine(B, np.array([idx]))[0], geometry.apply_affine(A, src_idx[None])[0])


def test_gridmapping_json_roundtrip():
    gm = geometry.GridMapping(
        ("L", "P", "S"),
        ("L", "A", "S"),
        (5, 6, 7),
        (5, 6, 7),
        (1.0, 1.0, 2.0),
        (0, 0, 0),
        (5, 6, 7),
        (0.5, 0.5, 1.0),
        (10, 12, 7),
        (16, 16, 16),
    )
    assert geometry.GridMapping.from_json(gm.to_json()) == gm
