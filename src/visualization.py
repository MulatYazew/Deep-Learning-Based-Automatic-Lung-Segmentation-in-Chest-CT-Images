"""Figures for the notebook and the report.

All figures share one style (:func:`apply_style`): the Okabe–Ito colour-blind-safe palette, PNG at 200 dpi.
Overlay colours are fixed: reference mask green, prediction purple, false positive orange, false negative blue.

Display convention: radiological (image right = patient left), produced by reorienting any array to the display codes
('L', 'P', 'S') and transposing. Aspect ratios come from the voxel spacing (mm) and the orientation letters from the
axis codes, so anatomy that contradicts the letters means the codes are wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.config import Config
from src import geometry, metrics, preprocessing

DISPLAY_CODES = ("L", "P", "S")

# Okabe & Ito (2008) colour-blind-safe palette
PALETTE = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
SITE_COLOURS = {"S1": PALETTE["blue"], "S2": PALETTE["orange"], "S3": PALETTE["green"]}
REF, PRED, FP, FN = PALETTE["green"], PALETTE["purple"], PALETTE["orange"], PALETTE["blue"]
LUNG_L, LUNG_R = PALETTE["vermillion"], PALETTE["sky"]
DPI = 200


def apply_style() -> None:
    """Set the shared matplotlib style (palette cycle, font sizes, save resolution)."""
    plt.rcParams.update(
        {
            "axes.prop_cycle": plt.cycler(
                color=[PALETTE[k] for k in ("blue", "orange", "green", "vermillion", "purple", "sky")]
            ),
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "savefig.dpi": DPI,
            "figure.dpi": 100,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


apply_style()


def figure_dir(cfg: Config) -> Path:
    """Figures of full runs go to figures/; smoke-run figures go to work/smoke/figures (never reported)."""
    return cfg.path("figures") if cfg.mode == "full" else cfg.path("work") / "smoke" / "figures"


def savefig(cfg: Config, fig, name: str) -> Path:
    """Save `fig` as <figure_dir>/<name> at 200 dpi and close it. Returns the written path."""
    out = figure_dir(cfg) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def three_plane(
    ax_row,
    vol: np.ndarray,
    codes: Sequence[str],
    spacing: Sequence[float],
    masks=(),
    levels=None,
    window=(-1000, 400),
    title: str = "",
):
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
    views = [
        (v[:, :, k0].T, [m[:, :, k0].T for m in ms], sp[1] / sp[0], "axial", ("R", "L", "A", "P"), "upper"),
        (v[:, j0, :].T, [m[:, j0, :].T for m in ms], sp[2] / sp[0], "coronal", ("R", "L", "S", "I"), "lower"),
        (v[i0, :, :].T, [m[i0, :, :].T for m in ms], sp[2] / sp[1], "sagittal", ("A", "P", "S", "I"), "lower"),
    ]
    for ax, (img, mm, asp, name, (lft, rgt, top, bot), origin) in zip(ax_row, views):
        ax.imshow(img, cmap="gray", vmin=window[0], vmax=window[1], aspect=asp, origin=origin)
        for m, (_, color) in zip(mm, masks):
            if m.any():
                # no `origin` here: contour uses data coordinates; passing it would flip the overlay a second time
                ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=0.6)
        ax.set_title(f"{title} {name}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        kw = dict(transform=ax.transAxes, color="yellow", fontsize=8, fontweight="bold", ha="center", va="center")
        ax.text(0.03, 0.5, lft, **kw)
        ax.text(0.97, 0.5, rgt, **kw)
        ax.text(0.5, 0.96, top, **kw)
        ax.text(0.5, 0.04, bot, **kw)
    return levels


def display_levels(codes: Sequence[str], mask: np.ndarray) -> list:
    """Display-layout levels (i, j, k) at which `mask` (layout `codes`) has the most voxels per plane."""
    m = geometry.reorient(mask, codes, DISPLAY_CODES)
    return [int(np.argmax(m.sum(axis=tuple(a for a in range(3) if a != ax)))) for ax in range(3)]


def qc_gallery_page(cases: Sequence[dict], codes: Sequence[str], title: str):
    """One gallery page: rows = cases dict(pid, image_hu, lung_left, lung_right, spacing) in layout `codes`."""
    fig, axs = plt.subplots(len(cases), 3, figsize=(9, 3 * len(cases)))
    axs = np.atleast_2d(axs)
    for r, d in enumerate(cases):
        three_plane(
            axs[r],
            d["image_hu"],
            codes,
            d["spacing"],
            masks=[(d["lung_left"], LUNG_L), (d["lung_right"], LUNG_R)],
            title=d["pid"],
        )
    fig.suptitle(title, fontsize=9)
    return fig


def hu_histograms(per_site: dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for site, vals in per_site.items():
        ax.hist(
            vals, bins=120, range=(-1100, 200), histtype="step", density=True, color=SITE_COLOURS.get(site), label=site
        )
    ax.set_xlabel("HU")
    ax.set_ylabel("density")
    ax.set_title("HU inside the reference lung mask, per site")
    ax.legend(fontsize=7)
    return fig


def two_windows(slice_hu: np.ndarray, windows=((-1000, 400), (-160, 240))):
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    for ax, w in zip(axs, windows):
        ax.imshow(slice_hu, cmap="gray", vmin=w[0], vmax=w[1])
        ax.set_title(f"window {w} HU")
        ax.axis("off")
    return fig


def roundtrip_bars(rtdf: pd.DataFrame, target_spacing):
    fig, ax = plt.subplots(figsize=(6, 3))
    v = rtdf.sort_values("dice_roundtrip").dice_roundtrip.values
    ax.bar(range(len(v)), v, color=PALETTE["blue"])
    ax.set_ylim(min(0.97, v.min() - 0.002), 1.0)
    ax.set_xlabel("development patient (sorted)")
    ax.set_ylabel("round-trip Dice")
    ax.set_title(f"Preprocessing resolution ceiling at {tuple(target_spacing)} mm")
    return fig


def augmentation_gallery(pairs, spacing):
    """pairs = [(x_patch, y_patch, label)] in canonical layout (window units)."""
    fig, axs = plt.subplots(2, len(pairs), figsize=(3 * len(pairs), 6))
    for j, (xp, yp, lab) in enumerate(pairs):
        k = xp.shape[2] // 2
        axs[0, j].imshow(xp[:, :, k].T, cmap="gray", vmin=0, vmax=1)
        axs[0, j].contour(yp[:, :, k].T, levels=[0.5], colors=REF, linewidths=0.7)
        axs[1, j].imshow(
            xp[:, xp.shape[1] // 2, :].T, cmap="gray", vmin=0, vmax=1, origin="lower", aspect=spacing[2] / spacing[0]
        )
        axs[1, j].contour(yp[:, yp.shape[1] // 2, :].T, levels=[0.5], colors=REF, linewidths=0.7)
        axs[0, j].set_title(lab, fontsize=8)
        for a in axs[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(
        "Augmentation gallery (all transforms forced on): axial (top), coronal (bottom); mask follows image", fontsize=9
    )
    return fig


def benchmark_plot(ok: pd.DataFrame, mem_limit_gb: float):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for b, mk in ((1, "o"), (2, "s")):
        q = ok[ok.batch == b]
        ax.scatter(q.peak_GB, q.t_iter_median_s, marker=mk, label=f"batch {b}")
        for _, r in q.iterrows():
            ax.annotate(f"{r.patch} c{r.base_channels}", (r.peak_GB, r.t_iter_median_s), fontsize=6)
    ax.axvline(mem_limit_gb, color=PALETTE["vermillion"], ls="--", label=f"memory limit ({mem_limit_gb:.1f} GB)")
    ax.set_xlabel("peak driver memory (GB)")
    ax.set_ylabel("median s / iteration (fwd+bwd+step)")
    ax.set_title("MPS benchmark (Apple M4)")
    ax.legend(fontsize=7)
    return fig


def learning_curves(lg: pd.DataFrame):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    axs[0].plot(lg.iteration, lg.train_loss, label="train (augmented patches)")
    if "val_loss" in lg:
        v = lg.dropna(subset=["val_loss"])
        axs[0].plot(v.iteration, v.val_loss, "o-", label="validation (fixed patches)")
    axs[0].set_xlabel("iteration")
    axs[0].set_ylabel("0.5(1−softDice)+0.5 BCE")
    axs[0].set_yscale("log")
    axs[0].legend(fontsize=7)
    axs[0].set_title("Loss")
    if "val_dice_mean" in lg:
        v = lg.dropna(subset=["val_dice_mean"])
        axs[1].plot(v.iteration, v.val_dice_mean, "o-", label="mean")
        axs[1].plot(v.iteration, v.val_dice_min, "s--", label="min")
    axs[1].set_xlabel("iteration")
    axs[1].set_ylabel("hard Dice (original grid)")
    axs[1].legend(fontsize=7)
    axs[1].set_title("Validation Dice")
    axs[2].plot(lg.iteration, lg.lr)
    axs[2].set_xlabel("iteration")
    axs[2].set_ylabel("learning rate")
    axs[2].set_title("Schedule (warm-up + cosine)")
    return fig


def dice_strip(df: pd.DataFrame, title: str, n_boot: int = 10000):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, site in enumerate(("S1", "S2", "S3")):
        q = df[df.site == site]
        ax.scatter(
            np.full(len(q), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(q)),
            q.dice,
            label=site,
            color=SITE_COLOURS[site],
        )
    lo, hi = metrics.bootstrap_ci(df.dice.values, n_boot)
    ax.axhline(df.dice.mean(), color="k", lw=1, label=f"mean {df.dice.mean():.4f}")
    ax.axhspan(lo, hi, color="grey", alpha=0.2, label="bootstrap 95 % CI of mean")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["S1", "S2", "S3"])
    ax.set_ylabel("Dice (per patient)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    return fig


def reliability_plot(rel: dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ok = rel["count"] > 0
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(rel["conf"][ok], rel["frac"][ok], "o-", label=f"model (ECE {rel['ece']:.4f})")
    ax.set_xlabel("mean predicted score in bin")
    ax.set_ylabel("fraction of lung voxels")
    ax.set_title("Reliability diagram (validation, voxels in body)", fontsize=9)
    ax.legend(fontsize=7)
    return fig


def cohort_figure(rq: pd.DataFrame):
    """Cohort overview from the reconstruction table.

    Left: reference lung volume (L) of the training patients.
    Right: voxel size (mm) of every CT, which is image metadata.
    """
    d = rq.copy()
    d["site"] = d.PatientID.str.extract(r"-(S\d)-", expand=False)
    dev = d[d.PatientID.str.contains("-Train-")]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, site in enumerate(("S1", "S2", "S3")):
        q = dev[dev.site == site]
        x = np.full(len(q), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(q))
        axs[0].scatter(x, q.lung_volume_L, color=SITE_COLOURS[site], s=18)
    axs[0].set_xticks([0, 1, 2], [f"S{i} (n={int((dev.site == f'S{i}').sum())})" for i in (1, 2, 3)])
    axs[0].set_ylabel("reference lung volume (L)")
    axs[0].set_title(f"Development patients (n = {len(dev)})")
    sp = d.spacing_mm.astype(str).str.findall(r"\d+\.\d+|\d+").apply(lambda v: [float(x) for x in v[-3:]])
    d["inplane_mm"], d["slice_mm"] = sp.str[0], sp.str[2]
    for site in ("S1", "S2", "S3"):
        q = d[d.site == site]
        axs[1].scatter(
            q.inplane_mm,
            q.slice_mm + np.random.default_rng(1).uniform(-0.03, 0.03, len(q)),
            color=SITE_COLOURS[site],
            s=18,
            label=site,
        )
    axs[1].set_xlabel("in-plane pixel spacing (mm)")
    axs[1].set_ylabel("slice spacing (mm)")
    axs[1].legend()
    axs[1].set_title(f"Voxel size, all {len(d)} CTs")
    return fig


def clipping_signature_plot(rows: pd.DataFrame):
    """Voxel counts at and just below the clip ceiling per hidden case (log scale).

    rows: one row per case with columns patient, n_at_hi, n_at_hi_minus_1.
    """
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, rows.n_at_hi, 0.4, color=PALETTE["vermillion"], label="voxels at 1000 HU")
    ax.bar(x + 0.2, rows.n_at_hi_minus_1.clip(lower=0.5), 0.4, color=PALETTE["blue"], label="voxels at 999 HU")
    ax.set_yscale("log")
    ax.set_xticks(x, rows.patient.str.replace("LUNG1-", ""), rotation=0)
    ax.set_xlabel("hidden case (LUNG1-…)")
    ax.set_ylabel("voxel count")
    ax.set_title("Hidden release: pile-up at 1000 HU shows clipping to [−1024, 1000]")
    ax.legend()
    return fig


def architecture_diagram(channels: Sequence[int], patch: Sequence[int] = (128, 128, 64)):
    """Schematic of the residual 3D U-Net: one box per resolution level with channels and feature-map size."""
    n = len(channels)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_xlim(-0.5, 2 * n - 0.5)
    ax.set_ylim(-n - 0.8, 1.2)
    ax.axis("off")
    for lev, ch in enumerate(channels):
        shp = "×".join(str(int(s) // 2**lev) for s in patch)
        y = -lev
        for x, kind in ((lev, "enc"), (2 * n - 2 - lev, "dec")):
            if kind == "dec" and lev == n - 1:
                continue
            colour = PALETTE["sky"] if kind == "enc" else PALETTE["orange"]
            if lev == n - 1:
                colour = PALETTE["purple"]
            ax.add_patch(plt.Rectangle((x - 0.4, y - 0.3), 0.8, 0.6, color=colour, alpha=0.85))
            ax.text(x, y + 0.08, f"{ch} ch", ha="center", va="center", fontsize=7)
            ax.text(x, y - 0.14, shp, ha="center", va="center", fontsize=6)
        if lev < n - 1:
            ax.annotate(
                "",
                (2 * n - 2 - lev - 0.42, y),
                (lev + 0.42, y),
                arrowprops=dict(arrowstyle="->", color="grey", ls="--", lw=0.8),
            )
            ax.annotate(
                "",
                (lev + 1 - 0.2, y - 1 + 0.3),
                (lev + 0.1, y - 0.3),
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1),
            )
            ax.annotate(
                "",
                (2 * n - 2 - lev - 0.1, y - 0.3),
                (2 * n - 2 - lev - 1 + 0.2, y - 1 + 0.3),
                arrowprops=dict(arrowstyle="->", color=PALETTE["vermillion"], lw=1),
            )
    ax.text(-0.45, 0.85, "input 1×" + "×".join(map(str, patch)), fontsize=7, ha="left")
    ax.text(2 * n - 2.55, 0.85, "output: 1 logit per voxel", fontsize=7, ha="left")
    handles = [
        plt.Line2D([], [], color=PALETTE["blue"], label="stride-2 conv (down)"),
        plt.Line2D([], [], color=PALETTE["vermillion"], label="transposed conv (up)"),
        plt.Line2D([], [], color="grey", ls="--", label="skip (concatenate)"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    ax.set_title("Residual 3D U-Net: each box = 2 × [conv 3³ → InstanceNorm → LeakyReLU] + 1×1×1 shortcut")
    return fig


def preprocessing_chain(steps: Sequence[tuple[str, np.ndarray, tuple[float, float], float]]):
    """Axial slice after each preprocessing step.

    steps: (label, 2-D slice already in display orientation, (vmin, vmax), aspect).
    """
    fig, axs = plt.subplots(1, len(steps), figsize=(2.6 * len(steps), 3))
    for ax, (lab, img, (lo, hi), asp) in zip(np.atleast_1d(axs), steps):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect=asp)
        ax.set_title(lab, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{img.shape[1]}×{img.shape[0]}", fontsize=6)
    fig.suptitle("Preprocessing chain (one axial slice per step)", fontsize=9)
    return fig


def error_overlay_masks(pred: np.ndarray, ref: np.ndarray):
    """Overlay list for three_plane: reference, prediction, false positives (orange), false negatives (blue)."""
    fp = ((pred > 0) & (ref == 0)).astype(np.uint8)
    fn = ((pred == 0) & (ref > 0)).astype(np.uint8)
    return [(ref, REF), (pred, PRED), (fp, FP), (fn, FN)], fp | fn


def preprocessing_chain_figure(ct_hu: np.ndarray, spacing: Sequence[float], codes: Sequence[str], cfg: Config):
    """Axial slice through the lung centre after each step of ``preprocessing.preprocess_ct``.

    ct_hu: HU array in layout ``codes``; spacing: mm per array axis. Uses the module's own steps, so the figure shows
    exactly what the pipeline does.
    """
    gm, ct_c = preprocessing.compute_mapping(ct_hu, spacing, codes, cfg)
    raw = geometry.reorient(ct_hu, codes, gm.dst_codes).astype(np.float32)
    lo, hi = gm.crop_lo, gm.crop_hi
    body = preprocessing.body_mask(ct_c, cfg.body_threshold_hu, cfg.body_opening_iter)
    k = int(np.round((lo[2] + hi[2]) / 2))
    cropped = ct_c[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    win = preprocessing.normalise_hu(ct_c, cfg.window)
    x = preprocessing.forward_grid(win, gm, order=1)
    kr = int((k - lo[2] + 0.5) / gm.zoom[2] - 0.5)
    resampled = x[: gm.resampled_shape[0], : gm.resampled_shape[1], :]

    def ax_(a, kk):
        return geometry.reorient(a, gm.dst_codes, DISPLAY_CODES)[:, :, kk].T

    boxed = ax_(ct_c, k).copy()
    w = (-1000, 400)
    tsp = "×".join(f"{v:g}" for v in cfg.target_spacing)
    steps = [
        ("1 original (HU)", ax_(raw, k), w, spacing[1] / spacing[0]),
        ("2 clipped [−1024, 1000] HU", boxed, w, spacing[1] / spacing[0]),
        ("3 body crop + 10 mm", ax_(cropped, k - lo[2]), w, spacing[1] / spacing[0]),
        (f"4 resampled {tsp} mm, [0, 1]", ax_(resampled, kr), (0, 1), 1.0),
        (f"5 padded to ×{cfg.pad_multiple}", ax_(x, kr), (0, 1), 1.0),
    ]
    fig = preprocessing_chain(steps)
    b = ax_(body.astype(np.uint8), k)
    fig.axes[1].contour(b, levels=[0.5], colors=[PALETTE["orange"]], linewidths=0.6)
    return fig
