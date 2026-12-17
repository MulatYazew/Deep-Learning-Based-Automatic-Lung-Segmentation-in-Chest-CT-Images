"""Geometry: DICOM slice ordering, index↔LPS affines, anatomical axis codes, explicit reorientation and the
GridMapping record that links the delivered grid with the model grid.

Conventions
-----------
* Native CT layout: ``vol[i, j, k]`` with i = column index, j = row index, k = slice sorted by
  t_k = n·p_k (Lab L01), n = u × v (u = row direction cosine = direction of increasing column index,
  v = column direction cosine).
* Affine A (4×4, mm, DICOM LPS): x = p_0 + i·Δc·u + j·Δr·v + k·δ·n with ``PixelSpacing = [Δr, Δc]``.
* Axis codes: the anatomical direction toward which each array axis *increases* ('L','R','P','A','S','I').
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

AXIS_GROUP = {"L": 0, "R": 0, "P": 1, "A": 1, "S": 2, "I": 2}


def slice_normal(iop: Sequence[float]) -> np.ndarray:
    """n = u × v from ImageOrientationPatient (6 direction cosines)."""
    iop = np.asarray(iop, float)
    return np.cross(iop[:3], iop[3:])


def slice_positions(iop: Sequence[float], ipps: np.ndarray) -> np.ndarray:
    """t_k = n·p_k for each ImagePositionPatient p_k (shape (K, 3)) — the sorting key of Lab L01."""
    return np.asarray(ipps, float) @ slice_normal(iop)


def affine_from_dicom(
    iop: Sequence[float], ipp0: Sequence[float], pixel_spacing: Sequence[float], slice_step: float
) -> np.ndarray:
    """4×4 index→LPS affine for the native layout (i=col, j=row, k=sorted slice).
    pixel_spacing = DICOM PixelSpacing = [row spacing Δr, column spacing Δc]."""
    iop = np.asarray(iop, float)
    dr, dc = (float(x) for x in pixel_spacing)
    A = np.eye(4)
    A[:3, 0] = iop[:3] * dc
    A[:3, 1] = iop[3:] * dr
    A[:3, 2] = slice_normal(iop) * slice_step
    A[:3, 3] = np.asarray(ipp0, float)
    return A


def apply_affine(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N, 3) points with a 4×4 affine."""
    pts = np.asarray(pts, float)
    return (A @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]


def affine_roundtrip_error(A: np.ndarray, shape: Sequence[int], n: int = 1000, seed: int = 0) -> float:
    """Max |index − A⁻¹(A(index))| over n random fractional voxels (voxel units)."""
    rng = np.random.default_rng(seed)
    ijk = np.c_[[rng.uniform(0, s - 1, n) for s in shape]].T
    back = apply_affine(np.linalg.inv(A), apply_affine(A, ijk))
    return float(np.abs(back - ijk).max())


def voxel_volume_mm3(A: np.ndarray) -> float:
    """|det A[:3,:3]| — physical voxel volume (mm³), valid for oblique grids too."""
    return float(abs(np.linalg.det(A[:3, :3])))


def spacing_from_affine(A: np.ndarray) -> np.ndarray:
    """Voxel spacing per array axis = column norms of A[:3,:3] (mm)."""
    return np.linalg.norm(A[:3, :3], axis=0)


def lps_codes_from_affine(A: np.ndarray) -> tuple[str, str, str]:
    """Anatomical axis codes of an index→LPS affine (+x→'L', −x→'R', +y→'P', −y→'A', +z→'S', −z→'I')."""
    pos, neg = "LPS", "RAI"
    out = []
    for c in range(3):
        v = A[:3, c]
        k = int(np.argmax(np.abs(v)))
        out.append(pos[k] if v[k] > 0 else neg[k])
    return tuple(out)


def orientation_transform(src: Sequence[str], dst: Sequence[str]) -> tuple[list[int], list[bool]]:
    """perm[d] = source axis that becomes destination axis d; flips[d] = whether that axis is reversed."""
    perm, flips = [], []
    for d in dst:
        s = [i for i, c in enumerate(src) if AXIS_GROUP[c] == AXIS_GROUP[d]]
        if len(s) != 1:
            raise ValueError(f"incompatible axis codes {src} → {dst}")
        perm.append(s[0])
        flips.append(src[s[0]] != d)
    return perm, flips


def reorient(arr: np.ndarray, src: Sequence[str], dst: Sequence[str]) -> np.ndarray:
    """Explicit, lossless permutation + flips. reorient(reorient(a, s, d), d, s) == a."""
    perm, flips = orientation_transform(src, dst)
    out = np.transpose(arr, perm)
    for ax, f in enumerate(flips):
        if f:
            out = np.flip(out, ax)
    return np.ascontiguousarray(out)


def reorient_affine(A: np.ndarray, shape_src: Sequence[int], src: Sequence[str], dst: Sequence[str]) -> np.ndarray:
    """Affine of the reoriented array: new index → source index → LPS."""
    perm, flips = orientation_transform(src, dst)
    T = np.zeros((4, 4))
    T[3, 3] = 1
    for d, (s, f) in enumerate(zip(perm, flips)):
        if f:
            T[s, d] = -1
            T[s, 3] = shape_src[s] - 1
        else:
            T[s, d] = 1
    return A @ T


@dataclass(frozen=True)
class GridMapping:
    """Everything needed to go from the delivered grid to the model grid and back (JSON-serialisable).

    src_codes/dst_codes: axis codes of the delivered array and of the canonical layout;
    orig_shape: delivered shape; canon_shape: shape after reorientation; spacing: mm, canonical order;
    crop_lo/crop_hi: crop box in canonical indices (hi exclusive); zoom: input voxels per output voxel
    (n_in / n_out, per axis); resampled_shape; padded_shape (model input shape)."""

    src_codes: tuple[str, str, str]
    dst_codes: tuple[str, str, str]
    orig_shape: tuple[int, int, int]
    canon_shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    crop_lo: tuple[int, int, int]
    crop_hi: tuple[int, int, int]
    zoom: tuple[float, float, float]
    resampled_shape: tuple[int, int, int]
    padded_shape: tuple[int, int, int]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> GridMapping:
        return GridMapping(**{k: tuple(v) for k, v in json.loads(s).items()})

    @property
    def effective_spacing(self) -> np.ndarray:
        """Physical spacing of the model grid (mm) = spacing × zoom."""
        return np.asarray(self.spacing) * np.asarray(self.zoom)
