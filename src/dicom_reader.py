"""CT DICOM reading (Lab L01 / L08): header index, series reconstruction with own slice sorting by t_k = n·p_k,
HU calibration applied exactly once in float32 (verified against pydicom's modality LUT), stack checks, and the
processed-case cache (``dataset/processed/cases/<PatientID>.npz``).

Array layout of a reconstructed CT: ``image_hu[i, j, k]`` (i = column, j = row, k = sorted slice), float32 HU.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom
from pydicom.pixels import apply_modality_lut

from config.config import Config
from src import geometry


def build_dicom_index(cfg: Config) -> pd.DataFrame:
    """One row per DICOM file under cfg.lctsc_dir with pairing fields (pixels not read). Paths relative to root."""
    root, rows = Path(cfg.root), []
    for dp, _, fs in os.walk(cfg.path("lctsc_dir")):
        for f in fs:
            if not f.endswith(".dcm"):
                continue
            p = Path(dp) / f
            d = pydicom.dcmread(p, stop_before_pixels=True)
            rows.append(
                dict(
                    path=str(p.relative_to(root)),
                    PatientID=str(d.PatientID),
                    Modality=str(d.Modality),
                    SeriesInstanceUID=str(d.SeriesInstanceUID),
                    SOPInstanceUID=str(d.SOPInstanceUID),
                    StudyInstanceUID=str(d.StudyInstanceUID),
                    FrameOfReferenceUID=str(getattr(d, "FrameOfReferenceUID", "")),
                )
            )
    return pd.DataFrame(rows)


def load_dicom_index(cfg: Config) -> pd.DataFrame:
    """Cached header index (work/dicom_index.csv); built on first use."""
    f = cfg.path("work") / "dicom_index.csv"
    if f.exists():
        return pd.read_csv(f, dtype=str)
    df = build_dicom_index(cfg)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


@dataclass
class CTVolume:
    """Reconstructed CT. image_hu float32 (i=col, j=row, k=slice); affine 4×4 index→LPS (mm);
    spacing mm in array-axis order (Δc, Δr, δ); positions (K, 3) sorted IPPs;
    checks = values for the CT-reconstruction check."""

    image_hu: np.ndarray
    affine: np.ndarray
    spacing: np.ndarray
    sop_uids: list[str]
    positions: np.ndarray
    checks: dict[str, Any]


def load_ct_series(files: Sequence[Path]) -> CTVolume:
    """Reconstruct one CT series: sort by t_k = n·p_k, HU = slope·SV + intercept per slice in float32 (once),
    build the affine and measure stack regularity, HU-once difference, round-trip and IPP errors."""
    dss = [pydicom.dcmread(f) for f in files]
    iops = {tuple(np.round(np.asarray(d.ImageOrientationPatient, float), 5)) for d in dss}
    fors = {str(d.FrameOfReferenceUID) for d in dss}
    series = {str(d.SeriesInstanceUID) for d in dss}
    iop = np.asarray(dss[0].ImageOrientationPatient, float)
    t = geometry.slice_positions(iop, np.array([np.asarray(d.ImagePositionPatient, float) for d in dss]))
    order = np.argsort(t)
    dss = [dss[o] for o in order]
    t = t[order]
    delta = np.diff(t)
    d_med = float(np.median(delta)) if len(delta) else 1.0
    vol = np.empty((int(dss[0].Columns), int(dss[0].Rows), len(dss)), np.float32)
    for k, d in enumerate(dss):
        sv = d.pixel_array.astype(np.float32)  # stored values, no LUT applied
        hu = sv * float(getattr(d, "RescaleSlope", 1.0)) + float(getattr(d, "RescaleIntercept", 0.0))
        vol[:, :, k] = hu.T  # (row, col) → (i=col, j=row)
    km = len(dss) // 2
    ref = apply_modality_lut(dss[km].pixel_array, dss[km]).astype(np.float32).T
    A = geometry.affine_from_dicom(iop, dss[0].ImagePositionPatient, dss[0].PixelSpacing, d_med)
    pos = np.array([np.asarray(d.ImagePositionPatient, float) for d in dss])
    pred = geometry.apply_affine(A, np.c_[np.zeros((len(dss), 2)), np.arange(len(dss))])
    checks = dict(
        n_slices=len(dss),
        slice_irregularity_mm=float(np.abs(delta - d_med).max()) if len(delta) else 0.0,
        n_orientations=len(iops),
        n_for=len(fors),
        n_series=len(series),
        hu_once_max_diff=float(np.abs(ref - vol[:, :, km]).max()),
        affine_roundtrip_err_vox=geometry.affine_roundtrip_error(A, vol.shape),
        affine_vs_ipp_err_mm=float(np.abs(pred - pos).max()),
        hu_min=float(vol.min()),
        hu_max=float(vol.max()),
    )
    return CTVolume(vol, A, geometry.spacing_from_affine(A), [str(d.SOPInstanceUID) for d in dss], pos, checks)


# ------------------------------------------------------------------ processed-case cache
def case_path(cfg: Config, pid: str) -> Path:
    return cfg.path("processed_cases") / f"{pid}.npz"


def save_case(cfg: Config, pid: str, ct: CTVolume, masks: dict[str, np.ndarray]) -> Path:
    """Write image_hu (int16), lung_left/right/lung (uint8), spacing, affine, axis_codes (native LPS layout)."""
    lung = ((masks["Lung_L"] > 0) | (masks["Lung_R"] > 0)).astype(np.uint8)
    f = case_path(cfg, pid)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        f,
        image_hu=np.clip(np.round(ct.image_hu), -32768, 32767).astype(np.int16),
        lung_left=masks["Lung_L"].astype(np.uint8),
        lung_right=masks["Lung_R"].astype(np.uint8),
        lung=lung,
        spacing=ct.spacing,
        affine=ct.affine,
        axis_codes=np.array(geometry.lps_codes_from_affine(ct.affine)),
    )
    return f


def read_case_file(cfg: Config, pid: str) -> dict[str, np.ndarray]:
    """Raw cached arrays (no access control — use dataset.load_case for anything model-related)."""
    z = np.load(case_path(cfg, pid))
    return {k: z[k] for k in z.files}
