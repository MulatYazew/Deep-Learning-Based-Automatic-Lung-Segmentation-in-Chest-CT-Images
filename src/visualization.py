"""Figures (top layer: no module imports visualization). PNG, 200 dpi, saved under figures/.

Display convention: radiological (image right = patient left), produced by reorienting any array to the display codes
('L','P','S') and transposing; aspect ratios from voxel spacing; orientation letters derived from the axis codes, so
if anatomy contradicts the letters the codes are wrong.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from config.config import Config
from src import geometry, metrics

DISPLAY_CODES = ("L", "P", "S")


def savefig(cfg: Config, fig, name: str) -> Path:
    """Save under figures/<name> at 200 dpi and close."""
    out = cfg.path("figures") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def three_plane(ax_row, vol: np.ndarray, codes: Sequence[str], spacing: Sequence[float], masks=(), levels=None,
                window=(-1000, 400), title: str = ""):
    """Axial/coronal/sagittal views with orientation letters and spacing-correct aspect. masks = [(array, colour)]
    in the same layout as vol. `levels` are indices in the DISPLAY layout (see display_levels).
    Returns the (i, j, k) display levels used."""
    v = geometry.reorient(vol, codes, DISPLAY_CODES)
    ms = [geometry.reorient(m, codes, DISPLAY_CODES) for m, _ in masks]
    perm, _ = geometry.orientation_transform(codes, DISPLAY_CODES)
    sp = np.asarray(spacing)[perm]
    if levels is None:
        ref = ms[0] if ms else (v > -400)
        pts = np.argwhere(ref) if ref.any() else np.argwhere(np.ones_like(v, bool))
        levels = [int(np.median(pts[:, a])) for a in range(3)]
    i0, j0, k0 = levels
    views = [(v[:, :, k0].T, [m[:, :, k0].T for m in ms], sp[1] / sp[0], "axial", ("R", "L", "A", "P"), "upper"),
             (v[:, j0, :].T, [m[:, j0, :].T for m in ms], sp[2] / sp[0], "coronal", ("R", "L", "S", "I"), "lower"),
             (v[i0, :, :].T, [m[i0, :, :].T for m in ms], sp[2] / sp[1], "sagittal", ("A", "P", "S", "I"), "lower")]
    for ax, (img, mm, asp, name, (lft, rgt, top, bot), origin) in zip(ax_row, views):
        ax.imshow(img, cmap="gray", vmin=window[0], vmax=window[1], aspect=asp, origin=origin)
        for m, (_, color) in zip(mm, masks):
            if m.any():
                # no `origin` here: contour uses data coordinates; passing it would flip the overlay a second time
                ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=0.6)
        ax.set_title(f"{title} {name}", fontsize=7); ax.set_xticks([]); ax.set_yticks([])
        kw = dict(transform=ax.transAxes, color="yellow", fontsize=8, fontweight="bold", ha="center", va="center")
        ax.text(0.03, 0.5, lft, **kw); ax.text(0.97, 0.5, rgt, **kw)
        ax.text(0.5, 0.96, top, **kw); ax.text(0.5, 0.04, bot, **kw)
    return levels


def display_levels(codes: Sequence[str], mask: np.ndarray) -> list:
    """Display-layout levels (i, j, k) at which `mask` (layout `codes`) has the most voxels per plane."""
    m = geometry.reorient(mask, codes, DISPLAY_CODES)
    return [int(np.argmax(m.sum(axis=tuple(a for a in range(3) if a != ax)))) for ax in range(3)]


def qc_gallery_page(cases: Sequence[Dict], codes: Sequence[str], title: str):
    """One gallery page: rows = cases dict(pid, image_hu, lung_left, lung_right, spacing) in layout `codes`."""
    fig, axs = plt.subplots(len(cases), 3, figsize=(9, 3 * len(cases)))
    axs = np.atleast_2d(axs)
    for r, d in enumerate(cases):
        three_plane(axs[r], d["image_hu"], codes, d["spacing"],
                    masks=[(d["lung_left"], "red"), (d["lung_right"], "deepskyblue")], title=d["pid"])
    fig.suptitle(title, fontsize=9)
    return fig


def hu_histograms(per_site: Dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for (site, vals), c in zip(per_site.items(), ("C0", "C1", "C2")):
        ax.hist(vals, bins=120, range=(-1100, 200), histtype="step", density=True, color=c, label=site)
    ax.set_xlabel("HU"); ax.set_ylabel("density"); ax.set_title("HU inside the reference lung mask, per site")
    ax.legend(fontsize=7)
    return fig


def two_windows(slice_hu: np.ndarray, windows=((-1000, 400), (-160, 240))):
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    for ax, w in zip(axs, windows):
        ax.imshow(slice_hu, cmap="gray", vmin=w[0], vmax=w[1]); ax.set_title(f"window {w} HU"); ax.axis("off")
    return fig


def roundtrip_bars(rtdf: pd.DataFrame, target_spacing):
    fig, ax = plt.subplots(figsize=(6, 3))
    v = rtdf.sort_values("dice_roundtrip").dice_roundtrip.values
    ax.bar(range(len(v)), v, color="C0")
    ax.set_ylim(min(0.97, v.min() - 0.002), 1.0); ax.set_xlabel("development patient (sorted)")
    ax.set_ylabel("round-trip Dice"); ax.set_title(f"Preprocessing resolution ceiling at {tuple(target_spacing)} mm")
    return fig


def augmentation_gallery(pairs, spacing):
    """pairs = [(x_patch, y_patch, label)] in canonical layout (window units)."""
    fig, axs = plt.subplots(2, len(pairs), figsize=(3 * len(pairs), 6))
    for j, (xp, yp, lab) in enumerate(pairs):
        k = xp.shape[2] // 2
        axs[0, j].imshow(xp[:, :, k].T, cmap="gray", vmin=0, vmax=1)
        axs[0, j].contour(yp[:, :, k].T, levels=[0.5], colors="lime", linewidths=0.7)
        axs[1, j].imshow(xp[:, xp.shape[1] // 2, :].T, cmap="gray", vmin=0, vmax=1, origin="lower",
                         aspect=spacing[2] / spacing[0])
        axs[1, j].contour(yp[:, yp.shape[1] // 2, :].T, levels=[0.5], colors="lime", linewidths=0.7)
        axs[0, j].set_title(lab, fontsize=8)
        for a in axs[:, j]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Augmentation gallery (all transforms forced on): axial (top), coronal (bottom); mask follows image",
                 fontsize=9)
    return fig


def benchmark_plot(ok: pd.DataFrame, mem_limit_gb: float):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for b, mk in ((1, "o"), (2, "s")):
        q = ok[ok.batch == b]
        ax.scatter(q.peak_GB, q.t_iter_median_s, marker=mk, label=f"batch {b}")
        for _, r in q.iterrows():
            ax.annotate(f"{r.patch} c{r.base_channels}", (r.peak_GB, r.t_iter_median_s), fontsize=6)
    ax.axvline(mem_limit_gb, color="r", ls="--", label=f"memory limit ({mem_limit_gb:.1f} GB)")
    ax.set_xlabel("peak driver memory (GB)"); ax.set_ylabel("median s / iteration (fwd+bwd+step)")
    ax.set_title("MPS benchmark (Apple M4)"); ax.legend(fontsize=7)
    return fig


def learning_curves(lg: pd.DataFrame):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    axs[0].plot(lg.iteration, lg.train_loss, label="train (augmented patches)")
    if "val_loss" in lg:
        v = lg.dropna(subset=["val_loss"]); axs[0].plot(v.iteration, v.val_loss, "o-", label="validation (fixed patches)")
    axs[0].set_xlabel("iteration"); axs[0].set_ylabel("0.5(1−softDice)+0.5 BCE"); axs[0].set_yscale("log")
    axs[0].legend(fontsize=7); axs[0].set_title("Loss")
    if "val_dice_mean" in lg:
        v = lg.dropna(subset=["val_dice_mean"])
        axs[1].plot(v.iteration, v.val_dice_mean, "o-", label="mean"); axs[1].plot(v.iteration, v.val_dice_min, "s--", label="min")
    axs[1].set_xlabel("iteration"); axs[1].set_ylabel("hard Dice (original grid)"); axs[1].legend(fontsize=7)
    axs[1].set_title("Validation Dice")
    axs[2].plot(lg.iteration, lg.lr); axs[2].set_xlabel("iteration"); axs[2].set_ylabel("learning rate")
    axs[2].set_title("Schedule (warm-up + cosine)")
    return fig


def dice_strip(df: pd.DataFrame, title: str, n_boot: int = 10000):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, site in enumerate(("S1", "S2", "S3")):
        q = df[df.site == site]
        ax.scatter(np.full(len(q), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(q)), q.dice, label=site)
    lo, hi = metrics.bootstrap_ci(df.dice.values, n_boot)
    ax.axhline(df.dice.mean(), color="k", lw=1, label=f"mean {df.dice.mean():.4f}")
    ax.axhspan(lo, hi, color="grey", alpha=0.2, label="bootstrap 95 % CI of mean")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["S1", "S2", "S3"]); ax.set_ylabel("Dice (per patient)")
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7)
    return fig


def reliability_plot(rel: Dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ok = rel["count"] > 0
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(rel["conf"][ok], rel["frac"][ok], "o-", label=f"model (ECE {rel['ece']:.4f})")
    ax.set_xlabel("mean predicted score in bin"); ax.set_ylabel("fraction of lung voxels")
    ax.set_title("Reliability diagram (validation, voxels in body)", fontsize=9); ax.legend(fontsize=7)
    return fig
