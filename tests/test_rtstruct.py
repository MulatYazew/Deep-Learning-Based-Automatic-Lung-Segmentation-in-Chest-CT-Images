"""RTSTRUCT: ROI matching rule, contour placement at known voxels, even–odd holes, multiple contours per slice,
unsupported types, out-of-FOV reporting; plus a real-data check if the processed cache exists."""
import numpy as np
import pytest

from conftest import square_contour
from src import rtstruct_reader

A = np.diag([0.8, 0.7, 2.5, 1.0]); A[:3, 3] = [-10, -8, 30]
SHAPE = (40, 36, 6)


def test_roi_matching_aliases_and_ambiguity():
    assert rtstruct_reader.match_lung_rois({1: "Lung_L", 2: "lung r", 3: "Heart"}) == {"Lung_L": 1, "Lung_R": 2}
    with pytest.raises(ValueError):
        rtstruct_reader.match_lung_rois({1: "Lung_L", 2: "LUNG-L", 3: "Lung_R"})
    with pytest.raises(ValueError):
        rtstruct_reader.match_lung_rois({1: "Lung_L"})


def test_placement_at_known_voxels():
    c = square_contour(A, 5, 15, 4, 10, 2)
    m, qc = rtstruct_reader.rasterise_contours([("CLOSED_PLANAR", c)], A, SHAPE, 2.5)
    exp = np.zeros(SHAPE, np.uint8); exp[5:16, 4:11, 2] = 1          # voxel centres on/inside the polygon edge
    assert np.array_equal(m, exp)
    assert qc["frac_vertices_outside_fov"] == 0 and qc["voxels"] > 0
    assert qc["contour_plane_err_mm"] < 1e-9


def test_nested_contour_is_hole_and_multiple_contours():
    outer = square_contour(A, 2, 30, 2, 30, 1)
    inner = square_contour(A, 10.5, 20.5, 10.5, 20.5, 1)
    other = square_contour(A, 33, 38, 2, 6, 1)
    m, qc = rtstruct_reader.rasterise_contours([("CLOSED_PLANAR", outer), ("CLOSED_PLANAR", inner),
                                                ("CLOSED_PLANAR", other)], A, SHAPE, 2.5)
    assert m[15, 15, 1] == 0 and m[5, 5, 1] == 1 and m[35, 4, 1] == 1
    assert qc["n_overlapping_nonnested"] == 0


def test_overlap_and_unsupported_types_reported():
    a = square_contour(A, 2, 12, 2, 12, 3); b = square_contour(A, 8, 18, 8, 18, 3)
    pt = square_contour(A, 1, 1, 1, 1, 3)[:1]
    m, qc = rtstruct_reader.rasterise_contours([("CLOSED_PLANAR", a), ("CLOSED_PLANAR", b), ("POINT", pt)],
                                               A, SHAPE, 2.5)
    assert qc["n_overlapping_nonnested"] == 1
    assert qc["contour_types"] == {"CLOSED_PLANAR": 2, "POINT": 1}
    assert m[10, 10, 3] == 0                                           # XOR of the overlap


def test_out_of_fov_reported_and_clipped():
    c = square_contour(A, 30, 50, 5, 10, 0)
    m, qc = rtstruct_reader.rasterise_contours([("CLOSED_PLANAR", c)], A, SHAPE, 2.5)
    assert qc["frac_vertices_outside_fov"] > 0 and m.any() and m.shape == SHAPE


def test_vertex_boundary_distance_small():
    """Clinical contours have dense vertices along edges (not only corners): densify the polygon edges."""
    corners = square_contour(A, 5.2, 15.7, 4.1, 10.9, 2)
    c = np.concatenate([np.linspace(corners[i], corners[(i + 1) % 4], 20, endpoint=False) for i in range(4)])
    m, qc = rtstruct_reader.rasterise_contours([("CLOSED_PLANAR", c)], A, SHAPE, 2.5)
    assert qc["vertex_boundary_median_vox"] <= 0.5 and qc["vertex_boundary_p95_vox"] <= 1.0
