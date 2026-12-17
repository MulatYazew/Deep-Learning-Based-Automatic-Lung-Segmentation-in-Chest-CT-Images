"""Patient-level split, case loading, model-ready cache and patch sampling.

* Split: the challenge's designated partitions. The 36 LCTSC-Train-* patients are the training set, the 24
  LCTSC-Test-* patients the validation set (model, threshold and post-processing selection); the hidden LUNG1-*
  cases are the test set. Every representation of a patient stays in its partition.
* Cache: ``work/cache/<pid>_<key>.npz`` with float16 image, uint8 label and the GridMapping JSON; the key hashes
  every preprocessing parameter, so a changed config can never reuse a stale cache.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from config.config import Config
from src import augmentation, geometry, preprocessing
from src.dicom_reader import read_case_file
from src.geometry import GridMapping


# ------------------------------------------------------------------ split
def site_of(pid: str) -> str:
    """'LCTSC-Train-S2-005' → 'S2'."""
    return pid.split("-")[2]


def make_split(patients: Sequence[str], seed: int) -> dict[str, Any]:
    """Designated split: LCTSC-Train-* = training, LCTSC-Test-* = validation (the hidden set is the test set)."""
    pids = sorted(patients)
    return dict(
        seed=seed,
        train=[p for p in pids if p.startswith("LCTSC-Train-")],
        validation=[p for p in pids if p.startswith("LCTSC-Test-")],
        rule="LCTSC-Train-* = training (36); LCTSC-Test-* = validation (24); hidden LUNG1-* = test",
    )


def split_path(cfg: Config):
    return cfg.path("tables") / "split.json"


def load_or_make_split(cfg: Config, patients: Sequence[str]) -> dict[str, Any]:
    """Read results/tables/split.json, creating it once from `patients` and cfg.seed."""
    f = split_path(cfg)
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(make_split(patients, cfg.seed), indent=2))
    return json.loads(f.read_text())


def check_split(split: dict[str, Any]) -> dict[str, Any]:
    """Overlap count, site coverage and sizes (used by the patient-split check and test_dataset)."""
    sets = [set(split[k]) for k in ("train", "validation")]
    overlap = len(sets[0] & sets[1])
    return dict(
        overlap=overlap,
        all_sites=all({site_of(p) for p in s} == {"S1", "S2", "S3"} for s in sets),
        sizes=[len(s) for s in sets],
        val_per_site=[sum(site_of(p) == st for p in split["validation"]) for st in ("S1", "S2", "S3")],
    )


def smoke_subset(cfg: Config, split: dict[str, Any] | None = None) -> list[str]:
    """Fixed smoke subset (config); after the split exists it must lie in the training partition."""
    sub = list(cfg.smoke_patients)
    if split is not None:
        bad = [p for p in sub if p not in split["train"]]
        if bad:
            sub = []
            for site, n in (("S1", 2), ("S2", 2), ("S3", 1)):
                sub += [p for p in split["train"] if site_of(p) == site][:n]
    return sub


# ------------------------------------------------------------------ cases
def load_case(cfg: Config, pid: str, canonical: Sequence[str] | None = None, purpose: str = "qc") -> dict[str, Any]:
    """Cached LCTSC case (native LPS layout); with `canonical`, permuted/flipped into that layout (affine and spacing
    updated). purpose ∈ {'qc', 'train', 'eval'} documents why the case is read."""
    d: dict[str, Any] = read_case_file(cfg, pid)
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
    return hashlib.sha1(
        json.dumps(
            [
                cfg.hu_clip,
                cfg.window,
                cfg.body_threshold_hu,
                cfg.body_opening_iter,
                cfg.crop_margin_mm,
                cfg.target_spacing,
                cfg.pad_multiple,
                list(min_shape),
                list(cfg.canonical_codes),
                "f16",
            ]
            + ([] if cfg.label_interp == "linear_threshold" else [cfg.label_interp])
        ).encode()
    ).hexdigest()[:10]


def prep_case(cfg: Config, pid: str, min_shape: Sequence[int], purpose: str) -> dict[str, Any]:
    """Model-ready case {pid, x float32, y uint8, mapping}; cached in work/cache as float16/uint8."""
    f = cfg.path("cache") / f"{pid}_{prep_key(cfg, min_shape)}.npz"
    if f.exists():
        z = np.load(f)
        return dict(pid=pid, x=z["x"].astype(np.float32), y=z["y"], mapping=GridMapping.from_json(str(z["mapping"])))
    d = read_case_file(cfg, pid)
    codes = tuple(str(c) for c in d["axis_codes"])
    x, gm = preprocessing.preprocess_ct(d["image_hu"], d["spacing"], codes, cfg, min_shape)
    y = preprocessing.forward_label(d["lung"], gm, cfg.label_interp)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x.astype(np.float16), y=y, mapping=gm.to_json())
    return dict(pid=pid, x=x, y=y, mapping=gm)


def cache_size_gb(cases: Sequence[dict[str, Any]]) -> float:
    """RAM held by the in-memory cache (float32 image + uint8 label)."""
    return sum(c["x"].nbytes + c["y"].nbytes for c in cases) / 1e9


# ------------------------------------------------------------------ sampling
class PatchSampler:
    """Infinite patch sampler over RAM-cached volumes with its own RNG (state saved in checkpoints).
    A patch centre is a lung voxel with probability fg_prob, otherwise a body voxel (window value above the
    body threshold); the patch is shifted to lie inside the padded volume."""

    def __init__(
        self,
        cases: list[dict[str, Any]],
        patch: Sequence[int],
        cfg: Config,
        augment: bool,
        seed: int,
        fg_prob: float | None = None,
    ):
        self.cases, self.patch, self.cfg, self.augment = cases, tuple(int(p) for p in patch), cfg, augment
        self.fg_prob = cfg.fg_prob if fg_prob is None else fg_prob
        self.rng = np.random.default_rng(seed)
        thr = (cfg.body_threshold_hu - cfg.window[0]) / (cfg.window[1] - cfg.window[0])
        for c in self.cases:
            c["fg_idx"] = np.argwhere(c["y"] > 0)[::7]
            c["body_idx"] = np.argwhere(c["x"] > thr)[::29]

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.cases[self.rng.integers(len(self.cases))]
        pool = c["fg_idx"] if (self.rng.random() < self.fg_prob and len(c["fg_idx"])) else c["body_idx"]
        centre = pool[self.rng.integers(len(pool))] if len(pool) else np.array(c["x"].shape) // 2
        if self.augment:
            return augmentation.augment_patch(
                c["x"], c["y"], centre, self.patch, c["mapping"].effective_spacing, self.rng, self.cfg
            )
        return augmentation.crop_patch(c["x"], c["y"], centre, self.patch)

    def batch(self, bs: int):
        """(x, y) torch tensors of shape (bs, 1, *patch)."""
        import torch

        xs, ys = zip(*[self.sample() for _ in range(bs)])
        return torch.from_numpy(np.stack(xs)[:, None]), torch.from_numpy(np.stack(ys)[:, None])
