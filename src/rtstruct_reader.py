"""RTSTRUCT interpretation and rasterisation (decision D-RASTER).

Rule: contour vertices (mm, LPS) → inverse affine → fractional indices; ``skimage.draw.polygon`` fills voxels whose
centres lie inside; several contours of one ROI on one slice are combined with the even–odd (XOR) rule (nested
contours → holes); overlapping non-nested contours are counted; only CLOSED_PLANAR contours are rasterised; vertices
outside the field of view are clipped by the polygon fill and reported. ROI matching: name lower-cased with ``_``,
spaces and ``-`` removed must equal ``lungl`` / ``lungr`` — exactly one match each, otherwise ValueError.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pydicom
from scipy.spatial import cKDTree
from skimage.draw import polygon as sk_polygon

from src import geometry

LUNG_ALIASES = {"lungl": "Lung_L", "lungr": "Lung_R"}


def norm_roi(name: str) -> str:
    """Normalised ROI name used by the matching rule."""
    return name.lower().replace("_", "").replace(" ", "").replace("-", "")


def match_lung_rois(names: Dict[int, str]) -> Dict[str, int]:
    """{ROINumber: ROIName} → {'Lung_L': number, 'Lung_R': number}; ValueError if missing or ambiguous."""
    out = {}
    for key, roi in LUNG_ALIASES.items():
        nums = [num for num, nm in names.items() if norm_roi(nm) == key]
        if len(nums) != 1:
            raise ValueError(f"ROI match for {roi}: {len(nums)} candidates in {list(names.values())}")
        out[roi] = nums[0]
    return out


def inspect_rtstruct(rt_path: Path, ct_series_uid: str, ct_for_uid: str, ct_sops: set, ct_z: np.ndarray) -> Dict[str, Any]:
    """Header-level audit: ROI names, contour types, referenced series / FoR / SOPs, lung contour-plane distance."""
    ds = pydicom.dcmread(rt_path)
    rfor = ds.ReferencedFrameOfReferenceSequence[0]
    ref_series = rfor.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID
    names = {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}
    ref_sops, types, zs = set(), {}, []
    for rc in ds.ROIContourSequence:
        nm = names.get(int(rc.ReferencedROINumber), "?")
        for c in getattr(rc, "ContourSequence", []):
            types[c.ContourGeometricType] = types.get(c.ContourGeometricType, 0) + 1
            for ci in getattr(c, "ContourImageSequence", []):
                ref_sops.add(str(ci.ReferencedSOPInstanceUID))
            if norm_roi(nm) in LUNG_ALIASES:
                zs.append(float(c.ContourData[2]))
    dz = np.abs(np.asarray(zs)[:, None] - np.asarray(ct_z)[None, :]).min(1) if zs else np.array([np.inf])
    return dict(rt_manufacturer=str(getattr(ds, "Manufacturer", "")), roi_names="|".join(names.values()),
                ref_series_ok=str(ref_series) == ct_series_uid, for_ok=str(rfor.FrameOfReferenceUID) == ct_for_uid,
                ref_sops_in_ct=f"{len(ref_sops & ct_sops)}/{len(ref_sops)}", ref_sops_all_present=ref_sops <= ct_sops,
                contour_types=json.dumps(types), lung_contour_plane_max_dist_mm=float(dz.max()))


def rasterise_contours(contours: List[Tuple[str, np.ndarray]], affine: np.ndarray, shape: Tuple[int, int, int],
                       slice_spacing: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Rasterise one ROI. contours = [(ContourGeometricType, (N,3) LPS mm)], grid given by affine/shape.
    Returns uint8 mask (shape) and QC: types, vertices outside FOV, overlapping non-nested count, vertex→boundary
    distances (in-plane voxels), contour-plane error (mm)."""
    Ainv = np.linalg.inv(affine)
    per_slice: Dict[int, List[np.ndarray]] = {}
    types, n_out, n_vert, kerr = {}, 0, 0, 0.0
    for gt, xyz in contours:
        types[gt] = types.get(gt, 0) + 1
        if gt != "CLOSED_PLANAR":
            continue
        ijk = geometry.apply_affine(Ainv, xyz)
        k = int(np.round(ijk[:, 2].mean()))
        kerr = max(kerr, float(np.abs(ijk[:, 2] - k).max() * slice_spacing))
        n_vert += len(ijk)
        n_out += int(((ijk[:, 0] < -0.5) | (ijk[:, 0] > shape[0] - 0.5) |
                      (ijk[:, 1] < -0.5) | (ijk[:, 1] > shape[1] - 0.5)).sum())
        if 0 <= k < shape[2]:
            per_slice.setdefault(k, []).append(ijk[:, :2])
    m = np.zeros(shape, np.uint8)
    n_overlap, verts = 0, []
    for k, polys in per_slice.items():
        acc = np.zeros(shape[:2], np.uint8)
        fills = []
        for pij in polys:
            rr, cc = sk_polygon(pij[:, 0], pij[:, 1], shape=shape[:2])   # voxel centres inside, clipped to grid
            f = np.zeros(shape[:2], bool); f[rr, cc] = True
            fills.append(f)
            acc ^= f.astype(np.uint8)                                   # even–odd rule
            verts.append(np.c_[pij, np.full(len(pij), k)])
        for a in range(len(fills)):
            for b in range(a + 1, len(fills)):
                inter = fills[a] & fills[b]
                if inter.any() and inter.sum() != min(fills[a].sum(), fills[b].sum()):
                    n_overlap += 1                                      # overlapping but not nested
        m[:, :, k] = acc
    d = vertex_boundary_distance(m, np.concatenate(verts) if verts else np.zeros((0, 3)))
    qc = dict(contour_types=types, n_slices=len(per_slice), n_vertices=n_vert,
              frac_vertices_outside_fov=n_out / max(n_vert, 1), n_overlapping_nonnested=n_overlap,
              vertex_boundary_median_vox=float(np.median(d)), vertex_boundary_p95_vox=float(np.percentile(d, 95)),
              contour_plane_err_mm=kerr, voxels=int(m.sum()))
    return m, qc


def vertex_boundary_distance(mask: np.ndarray, verts_ijk: np.ndarray) -> np.ndarray:
    """In-plane distance (voxels) of each contour vertex to the mask boundary on the same slice. Boundary =
    midpoints of 4-neighbour inside/outside voxel pairs (the polygon edge a perfect fill would follow)."""
    mids = []
    a = mask.astype(bool)
    for ax in (0, 1):
        sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
        pts = np.argwhere(a[tuple(sl0)] != a[tuple(sl1)]).astype(float)
        pts[:, ax] += 0.5
        mids.append(pts)
    mids = np.concatenate(mids)
    if not len(mids) or not len(verts_ijk):
        return np.array([np.inf])
    tree = cKDTree(np.c_[mids[:, :2], mids[:, 2] * 1e4])          # slices kept apart by a large z factor
    d, _ = tree.query(np.c_[verts_ijk[:, :2], verts_ijk[:, 2] * 1e4])
    return d


def rasterise_lungs(rt_path: Path, affine: np.ndarray, shape: Tuple[int, int, int], slice_spacing: float
                    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Lung_L / Lung_R masks (uint8, CT grid) and per-ROI QC from an RTSTRUCT file."""
    ds = pydicom.dcmread(rt_path)
    names = {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}
    masks, qc = {}, {}
    for roi, num in match_lung_rois(names).items():
        rc = [r for r in ds.ROIContourSequence if int(r.ReferencedROINumber) == num][0]
        cs = [(str(c.ContourGeometricType), np.asarray(c.ContourData, float).reshape(-1, 3))
              for c in rc.ContourSequence]
        masks[roi], qc[roi] = rasterise_contours(cs, affine, shape, slice_spacing)
    return masks, qc


def compare_with_rtutils(dicom_dir: Path, rt_path: Path, own_lung: np.ndarray) -> Dict[str, Any]:
    """Rasterise Lung_L ∪ Lung_R with rt_utils and compare with our native-layout mask (i=col, j=row, k).
    rt_utils returns (row, col, slice) in its own slice order: we test identity and a reversed slice order.
    Agreement does not prove correctness (G2 physical checks do)."""
    from rt_utils import RTStructBuilder
    rt = RTStructBuilder.create_from(dicom_series_path=str(dicom_dir), rt_struct_path=str(rt_path))
    names = {i: n for i, n in enumerate(rt.get_roi_names())}
    m = None
    for roi in LUNG_ALIASES.values():
        nm = [n for n in names.values() if norm_roi(n) == norm_roi(roi)][0]
        r = rt.get_roi_mask_by_name(nm)
        m = r if m is None else (m | r)
    m = np.transpose(m, (1, 0, 2)).astype(bool)                 # (row, col, k) → (col, row, k)
    own = own_lung.astype(bool)

    def _d(a, b):
        s = a.sum() + b.sum()
        return 1.0 if s == 0 else 2.0 * (a & b).sum() / s
    if m.shape != own.shape:
        return dict(dice_same_order=np.nan, dice_reversed=np.nan, slice_order="shape mismatch")
    d0, d1 = _d(m, own), _d(m[:, :, ::-1], own)
    return dict(dice_same_order=float(d0), dice_reversed=float(d1),
                slice_order="same" if d0 >= d1 else "reversed")
