"""Single source of all project parameters (CLAUDE.md §3.3).

Every value carries its unit and rationale in a comment and a status label:
``provisional`` (may change after a gate/benchmark), ``target`` (a goal checked by a gate) or ``frozen``
(approved / fixed; see results/decision_log.csv). Paths are relative to the project root and resolved by
:meth:`Config.path`. Only the standard library is imported here.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class Config:
    """Immutable effective configuration. Create with :func:`load_config`."""

    root: str = "."
    # ---------------- run control (papermill parameters) ----------------
    mode: str = "full"                      # "smoke" | "full"
    phase_limit: int = 7                    # highest phase executed in this run
    run_id: str = ""
    seed: int = 20261216                    # frozen: global seed (date of the split)

    # ---------------- paths (relative to root) ----------------
    data_root: str = "dataset"              # frozen (APPROVAL-STRUCTURE): data stays where it was downloaded
    lctsc_dir: str = "dataset/lctsc"        # TCIA layout <Patient>/<study>/<series>/*.dcm
    meta_csv: str = "dataset/metadata/metadata.csv"
    hidden_dir: str = "dataset/hidden_test_nifti"   # official hidden-test release present on disk (NIfTI)
    hidden_ct_name: str = "CT.nii.gz"
    mask_name: str = "lung_mask.npy"        # assignment: recommended file name
    processed_cases: str = "dataset/processed/cases"  # Phase-2 output (regenerable, never committed)
    work: str = "work"
    cache: str = "work/cache"               # model-ready arrays (float16 image, uint8 label) + GridMapping
    checkpoints: str = "work/checkpoints"
    logs: str = "work/logs"
    smoke_masks: str = "work/smoke_masks"
    frozen_recipe: str = "work/frozen_recipe.json"
    results: str = "results"
    tables: str = "results/tables"
    gates: str = "results/gates"
    run_status: str = "results/run_status"
    predictions: str = "results/predictions"
    presentation: str = "results/presentation"
    figures: str = "figures"

    # ---------------- Phase 1–3: discovery, reconstruction, QC ----------------
    smoke_patients: Tuple[str, ...] = ("LCTSC-Train-S1-001", "LCTSC-Train-S1-002", "LCTSC-Train-S2-001",
                                       "LCTSC-Train-S2-002", "LCTSC-Train-S3-001")  # 2×S1, 2×S2, 1×S3 (training)
    tol_contour_plane_mm: float = 0.10      # provisional: contour z must lie on a CT slice plane
    tol_slice_regularity_mm: float = 0.01   # provisional: max |δk − median δ|
    tol_hu_once: float = 0.5                # HU: max |Δ| vs pydicom modality LUT (HU applied once)
    tol_affine_roundtrip_vox: float = 1e-6  # voxel: index→LPS→index error
    air_hu: Tuple[float, float] = (-1050.0, -950.0)   # WARN: median HU of air outside the body
    lung_mean_hu: Tuple[float, float] = (-900.0, -650.0)  # provisional WARN band for mean lung HU
    lung_volume_l: Tuple[float, float] = (1.5, 8.0)   # provisional WARN band (litres); never an exclusion rule
    landmark_min_accuracy: float = 0.85     # provisional: min accuracy of each orientation rule on LCTSC
    landmark_max_p_wrong: float = 1e-3      # binomial probability that the hidden majority is wrong
    landmark_downsample: int = 2            # in-plane factor for landmark computation (cm-scale anatomy)
    canonical_codes: Tuple[str, str, str] = ("L", "A", "S")  # frozen (APPROVAL-G3): hidden layout, PROVISIONAL verdict
    rtutils_patients: Tuple[str, ...] = ("LCTSC-Test-S1-101", "LCTSC-Train-S1-001", "LCTSC-Train-S2-001",
                                         "LCTSC-Train-S3-001", "LCTSC-Train-S3-012")  # ≥1 per site + S1-101

    # ---------------- Phase 4: preprocessing ----------------
    hu_clip: Tuple[float, float] = (-1024.0, 1000.0)  # frozen-by-data: hidden release range is exactly this
    window: Tuple[float, float] = (-1000.0, 400.0)    # provisional: L10 viewer window; [−1000, 300] alternative
    body_threshold_hu: float = -500.0       # provisional: body = tissue > −500 HU (includes fat), input-only
    body_opening_iter: int = 2              # voxels (3×3×1 element) at full resolution: detaches the couch
    crop_margin_mm: float = 10.0            # provisional: margin around the body bounding box
    target_spacing: Tuple[float, float, float] = (2.0, 2.0, 3.0)  # provisional mm (canonical axis order)
    pad_multiple: int = 16                  # 2^(levels) with headroom; model needs multiples of 8 (4 levels)
    roundtrip_target_dice: float = 0.99     # target: preprocessing resolution ceiling

    # ---------------- Phase 4: augmentation (each provisional) ----------------
    aug_p_rot: float = 0.3
    aug_rot_cc_deg: float = 10.0            # degrees about the cranio-caudal axis (patient positioning)
    aug_rot_other_deg: float = 5.0          # degrees about the other two axes
    aug_p_scale: float = 0.3
    aug_scale: Tuple[float, float] = (0.9, 1.1)   # isotropic (body size)
    aug_p_noise: float = 0.3
    aug_noise_sigma_hu: float = 15.0        # HU (≈ 0.011 normalised units for a 1400 HU window)
    aug_p_blur: float = 0.15
    aug_blur_sigma_vox: Tuple[float, float] = (0.5, 1.0)
    aug_p_contrast: float = 0.3
    aug_contrast: Tuple[float, float] = (0.9, 1.1)  # HU' = c·HU (about water, 0 HU)
    aug_p_offset: float = 0.3
    aug_offset_hu: float = 20.0             # ± HU calibration drift
    fg_prob: float = 0.5                    # provisional: probability of a lung-centred patch

    # ---------------- Phase 5: model / benchmark ----------------
    base_channels: int = 16                 # provisional until benchmark
    levels: int = 4
    channel_cap: int = 256
    bench_grid: Tuple[Tuple[int, Tuple[int, int, int], int], ...] = (
        (1, (64, 64, 32), 16), (2, (64, 64, 32), 16), (1, (96, 96, 48), 16), (2, (96, 96, 48), 16),
        (1, (128, 128, 64), 16), (2, (128, 128, 64), 16), (1, (160, 160, 64), 16), (2, (160, 160, 64), 16),
        (1, (128, 128, 64), 24))            # (batch, patch, base channels), increasing
    bench_warmup: int = 3
    bench_timed: int = 20
    mem_budget_gb: float = 12.0             # provisional training memory budget (24 GB unified memory)
    mem_headroom: float = 0.20              # ≥ 20 % headroom
    min_train_patches: int = 12000          # provisional: minimum patches seen within the time budget
    overfit_iters: int = 250
    overfit_target_dice: float = 0.95       # diagnostic target

    # ---------------- Phase 6: training ----------------
    train_budget_h: float = 6.0             # frozen (APPROVAL-G6): student budget, overnight
    budget_safety: float = 0.85             # fraction of the budget usable for iterations (rest: val, ckpt)
    iters_per_epoch: int = 200
    val_every: int = 2                      # epochs between full-volume validations
    lr: float = 1e-3                        # provisional AdamW lr
    weight_decay: float = 1e-5
    warmup_iters: int = 300
    final_lr: float = 1e-5                  # cosine floor
    grad_clip: float = 1.0
    loss_alpha: float = 0.5                 # weight of (1 − soft Dice)
    loss_beta: float = 0.5                  # weight of BCE
    loss_eps: float = 1e-5                  # soft-Dice smoothing (training only; evaluation Dice has none)
    smoke_epochs: int = 2
    smoke_iters: int = 5
    smoke_patch: Tuple[int, int, int] = (64, 64, 32)  # smallest benchmarked patch

    # ---------------- Phase 6–7: evaluation / inference ----------------
    threshold: float = 0.5                  # provisional; selected on validation (0.3–0.7 sweep)
    thresholds_sweep: Tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7)
    sw_overlap: float = 0.5                 # sliding-window overlap
    post_keep: int = 2                      # keep ≤ 2 largest components …
    post_min_frac: float = 0.01             # … each ≥ 1 % of the predicted volume
    bootstrap_n: int = 10000

    # ------------------------------------------------------------------
    def path(self, name: str) -> Path:
        """Absolute path of a configured relative path field."""
        return (Path(self.root) / getattr(self, name)).resolve()


def load_config(root: Optional[str | Path] = None, overrides: Optional[Dict[str, Any]] = None) -> Config:
    """Merge defaults with run overrides (MODE, PHASE_LIMIT, RUN_ID, approved experiment overrides)."""
    root = str(Path(root).resolve()) if root is not None else str(Path.cwd().resolve())
    kw: Dict[str, Any] = {"root": root}
    names = {f.name for f in fields(Config)}
    for k, v in (overrides or {}).items():
        if k not in names:
            raise KeyError(f"unknown config key: {k}")
        kw[k] = tuple(v) if isinstance(v, list) else v
    return replace(Config(), **kw)


def to_json(cfg: Config) -> str:
    """JSON text of the effective configuration (tuples become lists)."""
    return json.dumps(asdict(cfg), indent=2)
