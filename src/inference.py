"""Frozen recipe, its automatic validation, hidden-test prediction, export and the submission validator.

Protection of the hidden test:
* ``predict_patient`` reads the delivered CT only (``ct.npy`` memory-mapped read-only; the NIfTI release only where no
  ``ct.npy`` exists), uses the frozen recipe as the only parameter source, works in the delivered index order (identity
  reorientation) and returns uint8 with shape == CT shape.
* Predictions are staged in results/predictions/<patient>/lung_mask.npy (or work/smoke_masks in smoke mode), with a
  load-time record per case (source file and array hashes, GridMapping) in results/tables/hidden_inference_records.json.
* Both hidden releases are READ-ONLY. ``export_masks`` builds the deliverable as a COPY,
  ``results/submission/hidden_test_dataset/<patient>/{ct.npy, pixdim.npy, lung_mask.npy}``, and refuses unless the
  frozen recipe exists and has passed the automatic recipe validation (``validate_recipe``) and every hidden file hash
  equals the first inventory; hashes are re-verified afterwards. No step waits for a manual approval: every condition
  is a pre-stated, automatic check.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.config import Config, to_json
from src import evaluation, preprocessing, utils


def hashes_path(cfg: Config) -> Path:
    """First-inventory SHA-256 of every NIfTI CT file (never overwritten)."""
    return cfg.path("tables") / "hidden_hashes.json"


def npy_hashes_path(cfg: Config) -> Path:
    """First-inventory SHA-256 of every .npy-release file (ct.npy, pixdim.npy; never overwritten)."""
    return cfg.path("tables") / "hidden_npy_hashes.json"


def hidden_folders(cfg: Config) -> list[Path]:
    return [p for p in sorted(cfg.path("hidden_dir").iterdir()) if p.is_dir()]


def npy_release_hashes(cfg: Config) -> dict[str, dict[str, str]]:
    """Current SHA-256 of every file of the .npy release: {patient: {file name: sha256}} ({} if the release is
    absent)."""
    root = cfg.path("hidden_npy_dir")
    if not root.exists():
        return {}
    return {
        p.name: {
            f.name: utils.sha256_file(f)
            for f in sorted(p.iterdir())
            if f.name in (cfg.hidden_npy_ct, cfg.hidden_npy_pixdim)
        }
        for p in sorted(root.iterdir())
        if p.is_dir()
    }


def verify_hidden_hashes(cfg: Config) -> tuple[bool, dict[str, str]]:
    """Recompute the SHA-256 of every hidden input file (NIfTI CTs and, if recorded, the .npy release) and compare
    with the first inventories. Returns (all unchanged, current NIfTI hashes)."""
    rec = json.loads(hashes_path(cfg).read_text())
    now = {
        p.name: utils.sha256_file(p / cfg.hidden_ct_name)
        for p in hidden_folders(cfg)
        if (p / cfg.hidden_ct_name).exists()
    }
    ok = now == rec
    if npy_hashes_path(cfg).exists():
        ok = ok and npy_release_hashes(cfg) == json.loads(npy_hashes_path(cfg).read_text())
    return ok, now


def write_frozen_recipe(
    cfg: Config,
    ckpt: Path,
    sel: dict[str, Any],
    threshold: float,
    post: Any,
    orientation: dict[str, Any],
    split_file: Path,
) -> dict[str, Any]:
    """Snapshot: checkpoint SHA-256, effective config, threshold, post-processing, orientation verdict, git commit,
    module hashes. Written to work/frozen_recipe.json and results/frozen_recipe.json (committed copy)."""
    import torch

    meta = torch.load(ckpt, map_location="cpu", weights_only=False)
    root = Path(cfg.root)
    rec = dict(
        checkpoint=str(ckpt.relative_to(root)),
        checkpoint_sha256=utils.sha256_file(ckpt),
        checkpoint_epoch=int(meta["epoch"]),
        val_dice_mean_at_selection=float(meta["val_dice_mean"]),
        model=dict(arch="ResUNet3D", **sel),
        threshold=float(threshold),
        postprocess=evaluation.post_rule(post),
        orientation=orientation,
        split_file=str(split_file.relative_to(root)),
        config=json.loads(to_json(cfg)),
        git_commit=utils.git_commit(root),
        module_hashes=utils.module_hashes(root),
        frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    for f in (cfg.path("frozen_recipe"), cfg.path("results") / "frozen_recipe.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec, indent=2))
    return rec


def load_frozen_recipe(cfg: Config, path: Path = None) -> tuple[dict[str, Any], Config]:
    """Frozen recipe + the Config rebuilt from it (the only parameter source at inference). Verifies the checkpoint."""
    path = path or cfg.path("frozen_recipe")
    rec = json.loads(Path(path).read_text())
    ck = Path(cfg.root) / rec["checkpoint"]
    if utils.sha256_file(ck) != rec["checkpoint_sha256"]:
        raise RuntimeError("checkpoint changed after freezing")
    keep = {k: v for k, v in rec["config"].items() if k not in ("root", "mode", "run_id", "phase_limit")}
    rcfg = replace(
        cfg,
        **{
            k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v
            for k, v in keep.items()
        },
    )
    return rec, rcfg


def recipe_validation_path(cfg: Config) -> Path:
    """Result of the last automatic recipe validation."""
    return cfg.path("tables") / f"recipe_validation_{cfg.mode}.json"


def validate_recipe(
    cfg: Config,
    best_ckpt: Path,
    sweep: pd.DataFrame,
) -> pd.DataFrame:
    """Automatic checks that replace a manual review of the frozen recipe. Every check is critical.

    * the recipe's checkpoint hash equals the hash of ``best_ckpt`` (the best validation epoch);
    * the recipe's patch, width and depth equal the configuration stored inside that checkpoint (what it was trained
      with);
    * threshold and post-processing equal a fresh recomputation of ``evaluation.select_threshold_post`` on the
      validation sweep (the pre-registered rule);
    * the module hashes recorded at freezing equal the current source files (no code edited after freezing);
    * the checkpoint was trained by the current code (module hashes stored in the checkpoint) and with the training
      targets of the configuration.

    Writes ``recipe_validation_<mode>.json`` (with the recipe file hash) and returns one row per check.
    """
    import torch

    f = cfg.path("frozen_recipe")
    rec = json.loads(f.read_text())
    meta = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    trained = meta.get("config", {})
    thr, rule = evaluation.select_threshold_post(sweep, cfg.threshold, tie_margin=cfg.post_tie_margin)
    rows = [
        ("checkpoint is the best validation epoch", rec["checkpoint_sha256"][:16], utils.sha256_file(best_ckpt)[:16]),
        ("patch equals the trained patch", list(rec["model"]["patch"]), list(trained.get("patch", []))),
        (
            "width/depth equal the trained model",
            [rec["model"]["base"], rec["model"]["levels"]],
            [trained.get("base"), trained.get("levels")],
        ),
        ("threshold follows the pre-registered rule", float(rec["threshold"]), float(thr)),
        ("post-processing follows the pre-registered rule", evaluation.post_rule(rec["postprocess"]), rule),
        (
            "source code unchanged since freezing",
            "recorded",
            "recorded" if rec.get("module_hashes") == utils.module_hashes(Path(cfg.root)) else "changed",
        ),
        (
            "checkpoint trained by the current code",
            "recorded",
            "recorded" if meta.get("code") == utils.module_hashes(Path(cfg.root)) else "differs or missing",
        ),
        ("training targets equal the configuration", meta.get("targets"), rec["config"]["label_interp"]),
    ]
    df = pd.DataFrame(rows, columns=["check", "value", "expected"])
    df["ok"] = [str(v) == str(e) for v, e in zip(df.value, df.expected)]
    out = dict(
        recipe_sha256=utils.sha256_file(f),
        all_ok=bool(df.ok.all()),
        checked_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        checks=df.astype(str).to_dict("records"),
    )
    recipe_validation_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    recipe_validation_path(cfg).write_text(json.dumps(out, indent=2))
    return df


def recipe_validated(cfg: Config) -> tuple[bool, str]:
    """True if the current frozen recipe passed ``validate_recipe`` (same recipe file, every check passed)."""
    f, v = cfg.path("frozen_recipe"), recipe_validation_path(cfg)
    if not f.exists():
        return False, "work/frozen_recipe.json does not exist"
    if not v.exists():
        return False, "the frozen recipe has not been validated"
    out = json.loads(v.read_text())
    if out.get("recipe_sha256") != utils.sha256_file(f):
        return False, "the frozen recipe changed after its validation"
    if not out.get("all_ok"):
        bad = [c["check"] for c in out.get("checks", []) if c.get("ok") != "True"]
        return False, f"recipe validation failed: {bad}"
    return True, "validated"


NIFTI_NOTE = "NIfTI (no ct.npy in release)"


def source_record(cfg: Config, pid: str) -> dict[str, Any]:
    """What exactly was read for one hidden case, recorded at load time (no data is modified).

    The source is ``ct.npy`` (+ ``pixdim.npy``) when the .npy release has it, else ``CT.nii.gz``. Records the source
    file and its SHA-256, the SHA-256 of the voxel array as loaded (int16 representation, ``utils.array_sha256``),
    shape, dtype, memory order and spacing; for NIfTI also the zooms, the affine nibabel reports and the qform/sform
    codes (code 0 means the affine is nibabel's fallback and carries no orientation)."""
    arr, sp, source = preprocessing.load_hidden_case(cfg, pid)
    a = np.asarray(arr)
    if source == "npy":
        f = cfg.path("hidden_npy_dir") / pid / cfg.hidden_npy_ct
        extra = dict(
            pixdim_file=str((f.parent / cfg.hidden_npy_pixdim).relative_to(cfg.root)),
            pixdim_sha256=utils.sha256_file(f.parent / cfg.hidden_npy_pixdim),
        )
    else:
        import nibabel as nib

        f = cfg.path("hidden_dir") / pid / cfg.hidden_ct_name
        img = nib.load(str(f))
        h = img.header
        extra = dict(
            zooms_mm=[float(z) for z in h.get_zooms()[:3]],
            qform_code=int(h["qform_code"]),
            sform_code=int(h["sform_code"]),
            affine_reported=np.round(img.affine, 6).tolist(),
        )
        pf = cfg.path("hidden_npy_dir") / pid / cfg.hidden_npy_pixdim
        if pf.exists():
            extra.update(pixdim_npy_mm=[float(v) for v in np.load(pf)[:3]], pixdim_sha256=utils.sha256_file(pf))
    return dict(
        patient=pid,
        source="npy" if source == "npy" else NIFTI_NOTE,
        source_file=str(f.relative_to(cfg.root)),
        source_sha256=utils.sha256_file(f),
        array_sha256=utils.array_sha256(a),
        shape=list(a.shape),
        dtype=str(a.dtype),
        order="F" if a.flags.f_contiguous and not a.flags.c_contiguous else "C",
        spacing_mm=[float(v) for v in sp],
        **extra,
    )


def predict_patient(
    cfg: Config, pid: str, model, rec: dict[str, Any], rcfg: Config, device: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """CT-only prediction on the delivered grid.

    Returns (mask, info): mask is uint8 {0, 1} with ``mask.shape == source.shape`` (no transpose, flip or squeeze; the
    hidden layout is the canonical layout, so the GridMapping has identity reorientation, asserted). info holds the
    load-time ``source_record``, the GridMapping (JSON) and what post-processing removed (reporting only)."""
    arr, sp, _ = preprocessing.load_hidden_case(cfg, pid)
    src_rec = source_record(cfg, pid)
    patch = tuple(rec["model"]["patch"])
    x, gm = preprocessing.preprocess_ct(np.asarray(arr), sp, rcfg.canonical_codes, rcfg, min_shape=patch)
    assert tuple(gm.src_codes) == tuple(gm.dst_codes) and tuple(gm.orig_shape) == tuple(arr.shape), (
        "hidden case must keep its delivered index order"
    )
    prob = preprocessing.restore_to_grid(
        evaluation.sliding_window_predict(model, x, patch, device, rcfg.sw_overlap), gm
    )
    raw = (prob >= rec["threshold"]).astype(np.uint8)
    mask = evaluation.binarise(prob, rec["threshold"], rec["postprocess"], rcfg)
    assert mask.shape == arr.shape and mask.dtype == np.uint8 and mask.ndim == 3
    info = dict(
        source_record=src_rec,
        grid_mapping=json.loads(gm.to_json()),
        **evaluation.component_report(raw, mask, float(np.prod(sp)) / 1e3),
    )
    return mask, info


def _inside(path: Path, roots: list[Path]) -> bool:
    path = Path(path).resolve()
    return any(path == r or r in path.parents for r in roots)


def records_path(cfg: Config) -> Path:
    """Per-case load-time records of the staged predictions (source hashes, GridMapping)."""
    return cfg.path("tables") / "hidden_inference_records.json"


def stage_predictions(
    cfg: Config, model, rec: dict[str, Any], rcfg: Config, device: str, out_dir: Path, limit: int = None
) -> pd.DataFrame:
    """Predict every hidden case with a CT (either release) into out_dir/<patient>/lung_mask.npy and write the per-case
    records to ``records_path`` (full scope only). Returns sanity statistics: source, shape, dtype, unique values,
    volume (L, WARN band), 26-connected components, what post-processing removed, and an empty-prediction flag.
    Never writes into either hidden release (asserted)."""
    assert not _inside(out_dir, [cfg.path("hidden_dir"), cfg.path("hidden_npy_dir")]), "staging inside a hidden release"
    rows, records = [], {}
    pids = expected_patients(cfg)[0][:limit]
    for pid in pids:
        mask, info = predict_patient(cfg, pid, model, rec, rcfg, device)
        (Path(out_dir) / pid).mkdir(parents=True, exist_ok=True)
        assert mask.shape == tuple(info["source_record"]["shape"])
        np.save(Path(out_dir) / pid / cfg.mask_name, mask)
        records[pid] = info
        sp = info["source_record"]["spacing_mm"]
        vol = float(mask.sum() * np.prod(sp) / 1e6)
        rows.append(
            dict(
                patient=pid,
                source=info["source_record"]["source"],
                shape=str(mask.shape),
                ct_shape=str(tuple(info["source_record"]["shape"])),
                dtype=str(mask.dtype),
                unique=str(np.unique(mask).tolist()),
                volume_L=vol,
                components_26=info["components_after_post"],
                empty_prediction=not mask.any(),
                volume_warn=not (cfg.lung_volume_l[0] <= vol <= cfg.lung_volume_l[1]),
                **{k: v for k, v in info.items() if k not in ("source_record", "grid_mapping")},
            )
        )
        print(rows[-1], flush=True)
    if cfg.mode == "full":
        records_path(cfg).write_text(json.dumps(records, indent=1))
    return pd.DataFrame(rows)


def spot_check(cfg: Config, pid: str, model, rec: dict[str, Any], rcfg: Config, device: str) -> bool:
    """Re-predict one case from a fresh read of its original source with the frozen recipe and compare with the
    submitted mask: True iff bit-identical."""
    mask, _ = predict_patient(cfg, pid, model, rec, rcfg, device)
    return bool(np.array_equal(mask, np.load(cfg.path("submission_dir") / pid / cfg.mask_name)))


def expected_patients(cfg: Config) -> tuple[list[str], list[str]]:
    """(patients with a CT in either release → must each receive exactly one mask, patients with no CT at all)."""
    with_ct, without = [], []
    for pid in preprocessing.hidden_patients(cfg):
        has = (cfg.path("hidden_npy_dir") / pid / cfg.hidden_npy_ct).exists() or (
            cfg.path("hidden_dir") / pid / cfg.hidden_ct_name
        ).exists()
        (with_ct if has else without).append(pid)
    return with_ct, without


def nifti_note(rec: dict[str, Any]) -> str:
    """Three-line NOTE.txt for a case predicted from the NIfTI release (no ct.npy delivered)."""
    return (
        f"source = {rec['source_file']} (no ct.npy in the .npy release), sha256 {rec['source_sha256']}\n"
        f"lung_mask.npy has the shape and index order of that array as loaded: {tuple(rec['shape'])}; zooms "
        f"{rec.get('zooms_mm')} mm, pixdim.npy {rec.get('pixdim_npy_mm')} mm; qform/sform codes "
        f"{rec.get('qform_code')}/{rec.get('sform_code')} (no orientation in the header)\n"
        "npy and NIfTI arrays are identical for the 9 cases that have both; this is NOT verified for this case\n"
    )


def export_masks(cfg: Config, staged_dir: Path) -> list[str]:
    """Build the deliverable COPY ``cfg.submission_dir/<patient>/``: the original ct.npy and pixdim.npy (byte copies,
    when delivered) + lung_mask.npy; for a case with no ct.npy, pixdim.npy + lung_mask.npy + NOTE.txt. All expected
    patients or nothing.

    Refuses (PermissionError / FileExistsError / ValueError; nothing written) unless: the frozen recipe exists and
    passed the automatic recipe validation; every hidden input hash equals the first inventory; no submission exists yet
    (never overwritten); every patient with a CT has a staged mask that is 3-D, uint8, finite, binary, with the shape of
    its source CT; the load-time records exist and their array hashes equal a fresh read of each source. An empty mask
    is a valid binary mask and is exported (the validator reports it as a WARN for review). The copy is assembled in a
    temporary sibling folder and renamed into place in one step; hashes are re-verified afterwards. The hidden releases
    themselves are never written. Returns the written patients."""
    import os
    import shutil

    ok, why = recipe_validated(cfg)
    if not ok:
        raise PermissionError(f"export refused: {why}")
    ok, _ = verify_hidden_hashes(cfg)
    if not ok:
        raise PermissionError("export refused: hidden input hashes differ from the inventory")
    sub = cfg.path("submission_dir")
    assert not _inside(sub, [cfg.path("hidden_dir"), cfg.path("hidden_npy_dir")]), "submission copy inside a release"
    if sub.exists() and any(sub.iterdir()):
        raise FileExistsError(f"export refused: {sub} already exists — an existing submission is never overwritten")
    records = json.loads(records_path(cfg).read_text()) if records_path(cfg).exists() else {}
    expected, no_ct = expected_patients(cfg)
    problems: dict[str, list[str]] = {}
    for pid in expected:
        f = Path(staged_dir) / pid / cfg.mask_name
        if not f.exists():
            problems[pid] = ["no staged mask"]
            continue
        now = source_record(cfg, pid)
        errs = validate_mask_array(np.load(f), tuple(now["shape"]))
        if pid not in records:
            errs.append("no load-time record")
        elif records[pid]["source_record"]["array_sha256"] != now["array_sha256"]:
            errs.append("source array changed since inference")
        if errs:
            problems[pid] = errs
    if problems:
        raise ValueError(f"export refused, nothing written: {problems} (patients without any CT: {no_ct})")
    tmp = sub.parent / f".{sub.name}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    for pid in expected:
        dst = tmp / pid
        dst.mkdir(parents=True)
        for name in (cfg.hidden_npy_ct, cfg.hidden_npy_pixdim):
            f = cfg.path("hidden_npy_dir") / pid / name
            if f.exists():
                shutil.copyfile(f, dst / name)
        if records[pid]["source_record"]["source"] == NIFTI_NOTE:
            (dst / "NOTE.txt").write_text(nifti_note(records[pid]["source_record"]))
        np.save(dst / cfg.mask_name, np.load(Path(staged_dir) / pid / cfg.mask_name).astype(np.uint8))
    if sub.exists():
        sub.rmdir()  # empty (checked above)
    sub.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, sub)  # one atomic rename
    ok, _ = verify_hidden_hashes(cfg)
    if not ok:
        raise RuntimeError("hidden input hashes changed during export")
    return expected


def audit_path(cfg: Config) -> Path:
    return cfg.path("submission_dir").parent / "submission_audit.csv"


def validate_submission(cfg: Config) -> pd.DataFrame:
    """Check the submission COPY against the ORIGINAL sources (never an intermediate), per expected patient.

    For each patient folder of either release: the folder exists with the release's name; exactly one ``lung_mask.npy``;
    the reference is the original ``ct.npy`` (or ``CT.nii.gz`` where no ct.npy was delivered, labelled
    ``source = NIfTI (no ct.npy in release)`` and requiring NOTE.txt); mask shape == source shape; uint8; values ⊆
    {0,1}; finite; ndim 3; the array hash recorded at inference == the hash of the freshly reloaded source; the recorded
    GridMapping has identity reorientation and orig_shape == source shape; a copied ct.npy is byte-identical to the
    original; original inputs unchanged. Status: PASS, WARN (empty prediction: valid binary mask, needs review), FAIL,
    MISSING_CT, FAIL_UNEXPECTED_FOLDER. Writes ``audit_path``."""
    sub = cfg.path("submission_dir")
    records = json.loads(records_path(cfg).read_text()) if records_path(cfg).exists() else {}
    inputs_ok = verify_hidden_hashes(cfg)[0]
    rows = []
    for pid in preprocessing.hidden_patients(cfg):
        d = sub / pid
        masks = sorted(d.glob("*mask*.npy")) if d.exists() else []
        has_npy = (cfg.path("hidden_npy_dir") / pid / cfg.hidden_npy_ct).exists()
        has_nii = (cfg.path("hidden_dir") / pid / cfg.hidden_ct_name).exists()
        r: dict[str, Any] = dict(
            patient=pid,
            has_ct=has_npy or has_nii,
            source="npy" if has_npy else (NIFTI_NOTE if has_nii else "none"),
            folder_ok=d.is_dir(),
            n_mask_files=len(masks),
            mask_name_ok=[m.name for m in masks] == [cfg.mask_name],
        )
        if r["has_ct"] and d.is_dir() and len(masks) == 1:
            m = np.load(masks[0])
            now = source_record(cfg, pid)
            ref_shape = tuple(now["shape"])
            errs = validate_mask_array(m, ref_shape)
            recd = records.get(pid, {})
            gm = recd.get("grid_mapping", {})
            r.update(
                shape_ok=m.shape == ref_shape,
                dtype_ok=m.dtype == np.uint8,
                values_ok=not any("values" in e for e in errs),
                finite_ok=not any("finite" in e for e in errs),
                ndim_ok=m.ndim == 3,
                record_hash_ok=recd.get("source_record", {}).get("array_sha256") == now["array_sha256"],
                mapping_ok=bool(gm)
                and list(gm["src_codes"]) == list(gm["dst_codes"])
                and tuple(gm["orig_shape"]) == ref_shape,
                inputs_unchanged_ok=inputs_ok,
                empty=not bool(np.asarray(m).any()),
            )
            if has_npy:
                r["ct_copy_ok"] = (d / cfg.hidden_npy_ct).exists() and utils.sha256_file(d / cfg.hidden_npy_ct) == now[
                    "source_sha256"
                ]
            else:
                r["note_ok"] = (d / "NOTE.txt").exists()
            fail = not all(v for k, v in r.items() if k.endswith("_ok"))
            r["status"] = "FAIL" if fail else ("WARN" if r["empty"] else "PASS")
            r["detail"] = "; ".join(errs + (["empty prediction: review before sharing"] if r["empty"] else []))
        else:
            r["status"] = "MISSING_CT" if not r["has_ct"] else "FAIL"
        rows.append(r)
    expected = set(preprocessing.hidden_patients(cfg))
    for d in sorted(x for x in sub.iterdir() if x.is_dir() and x.name not in expected) if sub.exists() else []:
        rows.append(
            dict(
                patient=d.name,
                has_ct=False,
                source="none",
                folder_ok=False,
                n_mask_files=len(list(d.glob("*mask*.npy"))),
                status="FAIL_UNEXPECTED_FOLDER",
            )
        )
    audit = pd.DataFrame(rows)
    audit_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path(cfg), index=False)
    return audit


def validate_mask_array(m: Any, ct_shape: tuple[int, ...]) -> list[str]:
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
