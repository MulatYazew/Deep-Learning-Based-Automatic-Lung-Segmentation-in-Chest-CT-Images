"""Frozen recipe, hidden-test prediction, approval-gated export and the submission validator.

Protection of the hidden test:
* ``predict_patient`` reads the CT only (never written), uses the frozen recipe as the only parameter source, works
  in the delivered index order (identity reorientation) and returns uint8 with shape == CT shape.
* Predictions are staged in results/predictions/<patient>/lung_mask.npy (or work/smoke_masks in smoke mode).
* ``export_masks`` is the ONLY function that writes into the hidden-test folders, and refuses unless the frozen recipe
  exists, the decision log has a frozen APPROVAL-HIDDEN-WRITE row and every CT hash equals the first inventory.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from config.config import Config, to_json
from src import evaluation, preprocessing, utils

APPROVAL_KEY = "APPROVAL-HIDDEN-WRITE"


def hashes_path(cfg: Config) -> Path:
    return cfg.path("tables") / "hidden_hashes.json"


def hidden_folders(cfg: Config) -> List[Path]:
    return [p for p in sorted(cfg.path("hidden_dir").iterdir()) if p.is_dir()]


def verify_hidden_hashes(cfg: Config) -> Tuple[bool, Dict[str, str]]:
    """Recompute SHA-256 of every hidden CT and compare with the first inventory."""
    rec = json.loads(hashes_path(cfg).read_text())
    now = {p.name: utils.sha256_file(p / cfg.hidden_ct_name) for p in hidden_folders(cfg)
           if (p / cfg.hidden_ct_name).exists()}
    return now == rec, now


def write_frozen_recipe(cfg: Config, ckpt: Path, sel: Dict[str, Any], threshold: float, post: bool,
                        orientation: Dict[str, Any], split_file: Path) -> Dict[str, Any]:
    """Snapshot: checkpoint SHA-256, effective config, threshold, post-processing, orientation verdict, git commit,
    module hashes. Written to work/frozen_recipe.json and results/frozen_recipe.json (committed copy)."""
    import torch
    meta = torch.load(ckpt, map_location="cpu", weights_only=False)
    root = Path(cfg.root)
    rec = dict(checkpoint=str(ckpt.relative_to(root)), checkpoint_sha256=utils.sha256_file(ckpt),
               checkpoint_epoch=int(meta["epoch"]), val_dice_mean_at_selection=float(meta["val_dice_mean"]),
               model=dict(arch="ResUNet3D", **sel), threshold=float(threshold), postprocess=bool(post),
               orientation=orientation, split_file=str(split_file.relative_to(root)),
               config=json.loads(to_json(cfg)),
               git_commit=utils.git_commit(root), module_hashes=utils.module_hashes(root),
               frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    for f in (cfg.path("frozen_recipe"), cfg.path("results") / "frozen_recipe.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec, indent=2))
    return rec


def load_frozen_recipe(cfg: Config, path: Path = None) -> Tuple[Dict[str, Any], Config]:
    """Frozen recipe + the Config rebuilt from it (the only parameter source at inference). Verifies the checkpoint."""
    path = path or cfg.path("frozen_recipe")
    rec = json.loads(Path(path).read_text())
    ck = Path(cfg.root) / rec["checkpoint"]
    if utils.sha256_file(ck) != rec["checkpoint_sha256"]:
        raise RuntimeError("checkpoint changed after freezing")
    keep = {k: v for k, v in rec["config"].items() if k not in ("root", "mode", "run_id", "phase_limit")}
    rcfg = replace(cfg, **{k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v
                           for k, v in keep.items()})
    return rec, rcfg


def predict_patient(folder: Path, model, rec: Dict[str, Any], rcfg: Config, device: str) -> np.ndarray:
    """CT-only prediction on the delivered grid: uint8 {0,1}, shape == CT shape, ndim 3."""
    arr, sp = preprocessing.load_hidden_ct(rcfg, folder)
    patch = tuple(rec["model"]["patch"])
    x, gm = preprocessing.preprocess_ct(arr, sp, rcfg.canonical_codes, rcfg, min_shape=patch)
    prob = preprocessing.restore_to_grid(evaluation.sliding_window_predict(model, x, patch, device, rcfg.sw_overlap), gm)
    mask = evaluation.binarise(prob, rec["threshold"], rec["postprocess"], rcfg)
    assert mask.shape == arr.shape and mask.dtype == np.uint8 and mask.ndim == 3
    return mask


def stage_predictions(cfg: Config, model, rec: Dict[str, Any], rcfg: Config, device: str, out_dir: Path,
                      limit: int = None) -> pd.DataFrame:
    """Predict every hidden case with a CT into out_dir/<patient>/lung_mask.npy; returns sanity statistics
    (shape, dtype, unique values, volume in litres with WARN band, 26-connected components). Never writes into
    the hidden folders (asserted)."""
    from scipy import ndimage as ndi
    hidden = cfg.path("hidden_dir")
    assert hidden not in Path(out_dir).resolve().parents and Path(out_dir).resolve() != hidden
    rows = []
    folders = [p for p in hidden_folders(cfg) if (p / cfg.hidden_ct_name).exists()][:limit]
    for p in folders:
        mask = predict_patient(p, model, rec, rcfg, device)
        (out_dir / p.name).mkdir(parents=True, exist_ok=True)
        np.save(out_dir / p.name / cfg.mask_name, mask)
        arr, sp = preprocessing.load_hidden_ct(cfg, p)
        _, ncomp = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
        vol = float(mask.sum() * np.prod(sp) / 1e6)
        rows.append(dict(patient=p.name, shape=str(mask.shape), ct_shape=str(arr.shape), dtype=str(mask.dtype),
                         unique=str(np.unique(mask).tolist()), volume_L=vol, components_26=int(ncomp),
                         volume_warn=not (cfg.lung_volume_l[0] <= vol <= cfg.lung_volume_l[1])))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def export_masks(cfg: Config, staged_dir: Path) -> List[str]:
    """Copy staged masks into <hidden>/<patient>/lung_mask.npy. Refuses without the frozen recipe, the approval row
    or matching CT hashes; re-verifies hashes afterwards. Returns the list of written patients."""
    if not cfg.path("frozen_recipe").exists():
        raise PermissionError("export refused: work/frozen_recipe.json does not exist")
    if not utils.approved(cfg, APPROVAL_KEY):
        raise PermissionError(f"export refused: no frozen {APPROVAL_KEY} row in the decision log")
    ok, _ = verify_hidden_hashes(cfg)
    if not ok:
        raise PermissionError("export refused: hidden CT hashes differ from the inventory")
    written = []
    for p in hidden_folders(cfg):
        src = Path(staged_dir) / p.name / cfg.mask_name
        if src.exists():
            m = np.load(src)
            np.save(p / cfg.mask_name, m.astype(np.uint8))
            written.append(p.name)
    ok, _ = verify_hidden_hashes(cfg)
    if not ok:
        raise RuntimeError("hidden CT hashes changed during export")
    return written


def validate_submission(cfg: Config) -> pd.DataFrame:
    """Per hidden folder: exactly one lung_mask.npy; shape == CT shape; uint8; values ⊆ {0,1}; finite; ndim 3;
    non-empty; CT hash unchanged; folder name in the inventory. Writes results/submission_audit.csv."""
    rec_h = json.loads(hashes_path(cfg).read_text())
    rows = []
    for p in hidden_folders(cfg):
        ctf = p / cfg.hidden_ct_name
        masks = list(p.glob("*mask*.npy"))
        r: Dict[str, Any] = dict(patient=p.name, has_ct=ctf.exists(), n_mask_files=len(masks))
        if ctf.exists() and len(masks) == 1:
            m = np.load(masks[0]); arr, _ = preprocessing.load_hidden_ct(cfg, p)
            r.update(shape_ok=m.shape == arr.shape, dtype_ok=m.dtype == np.uint8,
                     values_ok=set(np.unique(m).tolist()) <= {0, 1}, finite_ok=bool(np.isfinite(m).all()),
                     ndim_ok=m.ndim == 3, non_empty_ok=bool(m.any()),
                     ct_hash_ok=utils.sha256_file(ctf) == rec_h.get(p.name), folder_ok=p.name in rec_h)
            r["status"] = "PASS" if all(v for k, v in r.items() if k.endswith("_ok")) else "FAIL"
        else:
            r["status"] = "MISSING_CT" if not ctf.exists() else "FAIL"
        rows.append(r)
    audit = pd.DataFrame(rows)
    audit.to_csv(cfg.path("results") / "submission_audit.csv", index=False)
    return audit


def validate_mask_array(m: Any, ct_shape: Tuple[int, ...]) -> List[str]:
    """Contract violations of one in-memory mask (used by tests and by validate_submission's logic)."""
    errs = []
    if not isinstance(m, np.ndarray):
        return ["not an ndarray"]
    if m.ndim != 3:
        errs.append(f"ndim {m.ndim} != 3")
    if m.shape != tuple(ct_shape):
        errs.append(f"shape {m.shape} != {tuple(ct_shape)}")
    if m.dtype != np.uint8:
        errs.append(f"dtype {m.dtype} != uint8")
    if m.dtype.kind == "f" and not np.isfinite(m).all():
        errs.append("non-finite values")
    if not set(np.unique(m[np.isfinite(m)] if m.dtype.kind == "f" else m).tolist()) <= {0, 1}:
        errs.append("values not in {0, 1}")
    return errs
