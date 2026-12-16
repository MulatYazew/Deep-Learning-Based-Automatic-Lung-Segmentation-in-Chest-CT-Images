"""Patient-level split, internal-test guard, case loading, model-ready cache and patch sampling.

* Split (decision D-SPLIT): 36 LCTSC-Train-* = development → 27 train / 9 validation (3 per site, random within site,
  fixed seed); 24 LCTSC-Test-* = internal test, untouched until ``work/frozen_recipe.json`` exists.
* Guard: any model-related access ("train"/"eval") to an internal-test patient before freezing raises
  PermissionError; every internal-test access (any purpose) is logged to results/tables/internal_test_access_log.csv.
* Cache: ``work/cache/<pid>_<key>.npz`` with float16 image, uint8 label and the GridMapping JSON; the key hashes
  every preprocessing parameter, so a changed config can never reuse a stale cache.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.config import Config
from src import augmentation, geometry, preprocessing
from src.dicom_reader import read_case_file
from src.geometry import GridMapping


# ------------------------------------------------------------------ split
def site_of(pid: str) -> str:
    """'LCTSC-Train-S2-005' → 'S2'."""
    return pid.split("-")[2]


def is_internal_test(pid: str) -> bool:
    return pid.startswith("LCTSC-Test-")


def make_split(patients: Sequence[str], seed: int) -> Dict[str, Any]:
    """Site-stratified split of the development patients; internal test = LCTSC-Test-*."""
    pids = sorted(patients)
    dev = [p for p in pids if p.startswith("LCTSC-Train-")]
    test = [p for p in pids if is_internal_test(p)]
    rng = np.random.default_rng(seed)
    val = []
    for site in ("S1", "S2", "S3"):
        cand = sorted(p for p in dev if site_of(p) == site)
        val += sorted(rng.choice(cand, 3, replace=False).tolist())
    return dict(seed=seed, train=sorted(set(dev) - set(val)), validation=sorted(val), internal_test=test,
                rule="LCTSC-Train-* = development (27 train / 9 val, 3 val per site); LCTSC-Test-* = internal test")


def split_path(cfg: Config):
    return cfg.path("tables") / "split.json"


def load_or_make_split(cfg: Config, patients: Sequence[str]) -> Dict[str, Any]:
    """Read results/tables/split.json, creating it once from `patients` and cfg.seed."""
    f = split_path(cfg)
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(make_split(patients, cfg.seed), indent=2))
    return json.loads(f.read_text())


def check_split(split: Dict[str, Any]) -> Dict[str, Any]:
    """Overlap count, site coverage and sizes (used by G5 and test_dataset)."""
    sets = [set(split[k]) for k in ("train", "validation", "internal_test")]
    overlap = len(sets[0] & sets[1]) + len(sets[0] & sets[2]) + len(sets[1] & sets[2])
    return dict(overlap=overlap, all_sites=all({site_of(p) for p in s} == {"S1", "S2", "S3"} for s in sets),
                sizes=[len(s) for s in sets],
                val_per_site=[sum(site_of(p) == st for p in split["validation"]) for st in ("S1", "S2", "S3")])


def smoke_subset(cfg: Config, split: Optional[Dict[str, Any]] = None) -> List[str]:
    """Fixed smoke subset (config); after the split exists it must lie in the training partition."""
    sub = list(cfg.smoke_patients)
    if split is not None:
        bad = [p for p in sub if p not in split["train"]]
        if bad:
            sub = []
            for site, n in (("S1", 2), ("S2", 2), ("S3", 1)):
                sub += [p for p in split["train"] if site_of(p) == site][:n]
    return sub


# ------------------------------------------------------------------ guard
def access_log_path(cfg: Config):
    return cfg.path("tables") / "internal_test_access_log.csv"


def guard_internal_test(cfg: Config, pid: str, purpose: str) -> None:
    """Log internal-test accesses; raise PermissionError for 'train'/'eval' before the recipe is frozen."""
    if not is_internal_test(pid):
        return
    frozen = cfg.path("frozen_recipe").exists()
    f = access_log_path(cfg)
    f.parent.mkdir(parents=True, exist_ok=True)
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "run_id", "patient", "purpose", "recipe_frozen"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), cfg.run_id, pid, purpose, frozen])
    if purpose in ("train", "eval") and not frozen:
        raise PermissionError(f"internal-test patient {pid} requested for '{purpose}' before the recipe is frozen")


# ------------------------------------------------------------------ cases
def load_case(cfg: Config, pid: str, canonical: Optional[Sequence[str]] = None, purpose: str = "qc") -> Dict[str, Any]:
    """Cached LCTSC case (native LPS layout); with `canonical`, permuted/flipped into that layout (affine and spacing
    updated). purpose ∈ {'qc', 'train', 'eval'} — guarded for internal-test patients."""
    guard_internal_test(cfg, pid, purpose)
    d: Dict[str, Any] = read_case_file(cfg, pid)
    src = tuple(str(c) for c in d["axis_codes"])
    if canonical is not None and tuple(canonical) != src:
        perm, _ = geometry.orientation_transform(src, canonical)
        shape_src = d["image_hu"].shape
        for k in ("image_hu", "lung_left", "lung_right", "lung"):
            d[k] = geometry.reorient(d[k], src, canonical)
        d["affine"] = geometry.reorient_affine(d["affine"], shape_src, src, canonical)
        d["spacing"] = np.asarray(d["spacing"])[perm]
        d["axis_codes"] = np.array(canonical)
    return d


def prep_key(cfg: Config, min_shape: Sequence[int]) -> str:
    """Hash of every parameter that changes the model-ready arrays."""
    return hashlib.sha1(json.dumps([cfg.hu_clip, cfg.window, cfg.body_threshold_hu, cfg.body_opening_iter,
                                    cfg.crop_margin_mm, cfg.target_spacing, cfg.pad_multiple, list(min_shape),
                                    list(cfg.canonical_codes), "f16"]).encode()).hexdigest()[:10]


def prep_case(cfg: Config, pid: str, min_shape: Sequence[int], purpose: str) -> Dict[str, Any]:
    """Model-ready case {pid, x float32, y uint8, mapping}; cached in work/cache as float16/uint8."""
    guard_internal_test(cfg, pid, purpose)
    f = cfg.path("cache") / f"{pid}_{prep_key(cfg, min_shape)}.npz"
    if f.exists():
        z = np.load(f)
        return dict(pid=pid, x=z["x"].astype(np.float32), y=z["y"], mapping=GridMapping.from_json(str(z["mapping"])))
    d = read_case_file(cfg, pid)
    codes = tuple(str(c) for c in d["axis_codes"])
    x, gm = preprocessing.preprocess_ct(d["image_hu"], d["spacing"], codes, cfg, min_shape)
    y = preprocessing.forward_label(d["lung"], gm)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x.astype(np.float16), y=y, mapping=gm.to_json())
    return dict(pid=pid, x=x, y=y, mapping=gm)


def cache_size_gb(cases: Sequence[Dict[str, Any]]) -> float:
    """RAM held by the in-memory cache (float32 image + uint8 label)."""
    return sum(c["x"].nbytes + c["y"].nbytes for c in cases) / 1e9


# ------------------------------------------------------------------ sampling
class PatchSampler:
    """Infinite patch sampler over RAM-cached volumes with its own RNG (state saved in checkpoints).
    A patch centre is a lung voxel with probability fg_prob, otherwise a body voxel (window value above the
    body threshold); the patch is shifted to lie inside the padded volume."""

    def __init__(self, cases: List[Dict[str, Any]], patch: Sequence[int], cfg: Config, augment: bool, seed: int,
                 fg_prob: Optional[float] = None):
        self.cases, self.patch, self.cfg, self.augment = cases, tuple(int(p) for p in patch), cfg, augment
        self.fg_prob = cfg.fg_prob if fg_prob is None else fg_prob
        self.rng = np.random.default_rng(seed)
        thr = (cfg.body_threshold_hu - cfg.window[0]) / (cfg.window[1] - cfg.window[0])
        for c in self.cases:
            c["fg_idx"] = np.argwhere(c["y"] > 0)[::7]
            c["body_idx"] = np.argwhere(c["x"] > thr)[::29]

    def sample(self) -> Tuple[np.ndarray, np.ndarray]:
        c = self.cases[self.rng.integers(len(self.cases))]
        pool = c["fg_idx"] if (self.rng.random() < self.fg_prob and len(c["fg_idx"])) else c["body_idx"]
        centre = pool[self.rng.integers(len(pool))] if len(pool) else np.array(c["x"].shape) // 2
        if self.augment:
            return augmentation.augment_patch(c["x"], c["y"], centre, self.patch, c["mapping"].effective_spacing,
                                              self.rng, self.cfg)
        return augmentation.crop_patch(c["x"], c["y"], centre, self.patch)

    def batch(self, bs: int):
        """(x, y) torch tensors of shape (bs, 1, *patch)."""
        import torch
        xs, ys = zip(*[self.sample() for _ in range(bs)])
        return torch.from_numpy(np.stack(xs)[:, None]), torch.from_numpy(np.stack(ys)[:, None])
