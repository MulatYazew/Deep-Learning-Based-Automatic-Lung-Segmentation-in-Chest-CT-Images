"""Test configuration: MPS environment guard, project root on sys.path, synthetic fixtures.

Synthetic DICOM: an oblique-free axial CT series written with pydicom (known geometry, RescaleSlope/Intercept) and
helpers that build contour lists in LPS millimetres from voxel coordinates. No patient data is needed.
"""

import os
import sys
from pathlib import Path

if "torch" not in sys.modules:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
elif os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
    raise RuntimeError("torch imported before PYTORCH_ENABLE_MPS_FALLBACK=0 — restart the interpreter")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from config.config import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    """Config whose output folders live in a temporary directory (data paths still point at the real root)."""
    c = load_config(ROOT, {"run_id": "pytest"})
    return c


@pytest.fixture
def tmp_cfg(tmp_path):
    """Config rooted in an empty temporary project (for guard/export tests that must never touch real folders)."""
    (tmp_path / "results" / "tables").mkdir(parents=True)
    (tmp_path / "work").mkdir()
    return load_config(tmp_path, {"run_id": "pytest"})


def write_synthetic_ct(
    folder: Path,
    shape=(24, 20, 9),
    spacing=(0.8, 0.7, 2.5),
    origin=(-10.0, -8.0, 30.0),
    slope=2.0,
    intercept=-1024.0,
    shuffle=True,
    seed=0,
):
    """Write an axial CT series (Rows = shape[1], Columns = shape[0]) whose stored values encode a known ramp.
    Returns (files, true HU volume in native layout (i=col, j=row, k), affine)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    folder.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = shape
    dc, dr, dz = spacing
    rng = np.random.default_rng(seed)
    sv = rng.integers(0, 1500, size=shape).astype(np.uint16)
    hu = sv.astype(np.float32) * slope + intercept
    series, for_uid, study = generate_uid(), generate_uid(), generate_uid()
    files = []
    order = rng.permutation(nz) if shuffle else np.arange(nz)
    for n, k in enumerate(order):
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        fm.MediaStorageSOPInstanceUID = generate_uid()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = fm
        ds.SOPClassUID = fm.MediaStorageSOPClassUID
        ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PatientID = "SYN"
        ds.SeriesInstanceUID = series
        ds.StudyInstanceUID = study
        ds.FrameOfReferenceUID = for_uid
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [origin[0], origin[1], origin[2] + k * dz]
        ds.PixelSpacing = [dr, dc]
        ds.Rows, ds.Columns = ny, nx
        ds.InstanceNumber = int(n + 1)  # deliberately NOT the geometric order
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = slope
        ds.RescaleIntercept = intercept
        ds.PixelData = np.ascontiguousarray(sv[:, :, k].T).tobytes()  # (row, col)
        f = folder / f"slice_{n:03d}.dcm"
        ds.save_as(f, enforce_file_format=True)
        files.append(f)
    A = np.eye(4)
    A[0, 0], A[1, 1], A[2, 2] = dc, dr, dz
    A[:3, 3] = origin
    return files, hu, A


@pytest.fixture
def synthetic_ct(tmp_path):
    return write_synthetic_ct(tmp_path / "ct")


def square_contour(affine, i0, i1, j0, j1, k):
    """CLOSED_PLANAR polygon (LPS mm) through voxel-index corners (i0, j0)…(i1, j1) on slice k."""
    from src import geometry

    ijk = np.array([[i0, j0, k], [i1, j0, k], [i1, j1, k], [i0, j1, k]], float)
    return geometry.apply_affine(affine, ijk)
