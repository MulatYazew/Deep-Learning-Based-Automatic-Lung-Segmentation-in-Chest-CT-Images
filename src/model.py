"""Residual 3D U-Net (Çiçek et al. 2016; residual blocks as in the Lab L11 notebook), random Kaiming initialisation,
plus parameter count, receptive field and the MPS memory/time benchmark.

Block = 2 × [Conv3d 3³ → InstanceNorm3d(affine) → LeakyReLU(0.01)] + 1×1×1 projection shortcut.
Down: stride-2 3³ convolution (first conv of the block). Up: ConvTranspose3d (k=2, s=2). Skips by concatenation.
Head: 1×1×1 conv → 1 logit (sigmoid applied in loss/inference). InstanceNorm because batches hold 1–2 patches:
BatchNorm statistics would be noisy and differ between training and inference.
Input spatial dims must be divisible by 2^(levels−1).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1)
        self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1)
        self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.skip = nn.Conv3d(cin, cout, 1, stride)

    def forward(self, x):
        h = F.leaky_relu(self.n1(self.c1(x)), 0.01)
        h = self.n2(self.c2(h))
        return F.leaky_relu(h + self.skip(x), 0.01)


class ResUNet3D(nn.Module):
    """(B, 1, X, Y, Z) float → (B, 1, X, Y, Z) logits. Channels base·2^i capped at `cap`."""

    def __init__(self, base: int = 16, levels: int = 4, cap: int = 256):
        super().__init__()
        ch = [min(base * 2**i, cap) for i in range(levels)]
        self.ch, self.levels = ch, levels
        self.enc = nn.ModuleList(
            [ResBlock(1 if i == 0 else ch[i - 1], ch[i], 1 if i == 0 else 2) for i in range(levels)]
        )
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i], ch[i - 1], 2, 2) for i in range(levels - 1, 0, -1)])
        self.dec = nn.ModuleList([ResBlock(2 * ch[i - 1], ch[i - 1]) for i in range(levels - 1, 0, -1)])
        self.head = nn.Conv3d(ch[0], 1, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
        skips.pop()
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), skips.pop()], 1))
        return self.head(x)

    def feature_shapes(self, shape: Sequence[int]) -> list:
        """Encoder feature-map shapes (C, X, Y, Z) per level for an input of spatial `shape`
        (level i: ch[i] channels, spatial size shape / 2^i — stride-2 convolutions with padding 1)."""
        out = []
        for i, c in enumerate(self.ch):
            out.append((c, *[int(np.ceil(s / 2**i)) for s in shape]))
        return out


def receptive_field(levels: int) -> int:
    """Theoretical receptive field (voxels per axis) of ResUNet3D (3³ convs, stride-2 down, k2s2 up)."""
    rf, jump = 1, 1
    for i in range(levels):
        if i > 0:
            rf += 2 * jump
            jump *= 2  # strided 3³ conv
            rf += 2 * jump  # second 3³ conv
        else:
            rf += 4 * jump
    for _ in range(levels - 1):
        rf += jump // 2
        jump //= 2  # transposed conv k=2
        rf += 4 * jump  # two 3³ convs
    return rf


def n_params(m: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def benchmark_config(
    bs: int, patch: Sequence[int], base: int, levels: int = 4, n_warm: int = 3, n_timed: int = 20, device: str = "mps"
) -> dict[str, Any]:
    """Forward + backward + AdamW step timing and MPS memory (current/driver allocated after fwd, bwd, step;
    peak = max of the samples, since MPS has no peak counter). OOM / errors are caught and recorded."""
    patch = tuple(int(p) for p in patch)
    row: dict[str, Any] = dict(
        config_id=f"b{bs}_p{'x'.join(map(str, patch))}_c{base}_l{levels}",
        batch=bs,
        patch=str(patch),
        base_channels=base,
        levels=levels,
    )
    dev = torch.device(device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    try:
        if device == "mps":
            torch.mps.empty_cache()
        m = ResUNet3D(base, levels).to(dev)
        opt = torch.optim.AdamW(m.parameters(), 1e-3)
        row["params"] = n_params(m)
        x = torch.rand(bs, 1, *patch, device=dev)
        y = (torch.rand_like(x) > 0.5).float()
        ts, mem = [], {k: 0.0 for k in ("cur_fwd", "cur_bwd", "cur_opt", "drv_fwd", "drv_bwd", "drv_opt")}

        def sample(tag):
            if device == "mps":
                mem[f"cur_{tag}"] = max(mem[f"cur_{tag}"], torch.mps.current_allocated_memory())
                mem[f"drv_{tag}"] = max(mem[f"drv_{tag}"], torch.mps.driver_allocated_memory())

        for it in range(n_warm + n_timed):
            sync()
            t0 = time.time()
            loss = F.binary_cross_entropy_with_logits(m(x), y)
            sync()
            sample("fwd")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            sync()
            sample("bwd")
            opt.step()
            sync()
            sample("opt")
            if it >= n_warm:
                ts.append(time.time() - t0)
        q = np.percentile(ts, [25, 50, 75])
        row.update(
            t_iter_median_s=float(q[1]),
            t_iter_iqr_s=float(q[2] - q[0]),
            cur_alloc_fwd_GB=mem["cur_fwd"] / 1e9,
            cur_alloc_bwd_GB=mem["cur_bwd"] / 1e9,
            cur_alloc_opt_GB=mem["cur_opt"] / 1e9,
            driver_alloc_fwd_GB=mem["drv_fwd"] / 1e9,
            driver_alloc_bwd_GB=mem["drv_bwd"] / 1e9,
            driver_alloc_opt_GB=mem["drv_opt"] / 1e9,
            peak_GB=max(mem["drv_fwd"], mem["drv_bwd"], mem["drv_opt"]) / 1e9,
            status="OK",
        )
        del m, opt, x, y, loss
    except RuntimeError as e:
        row.update(status=f"FAILED/OOM: {str(e)[:120]}")
    if device == "mps":
        torch.mps.empty_cache()
    return row


def select_config(
    bench: Any,
    target_spacing: Sequence[float],
    budget_h: float,
    safety: float,
    mem_budget_gb: float,
    headroom: float,
    min_patches: int,
    base: int = 16,
):
    """Selection rule: peak driver memory ≤ budget·(1 − headroom); ≥ min_patches training patches
    in the budget; then the largest physical field of view; then batch 2 over 1. `bench` is the benchmark DataFrame.
    Returns (selected configuration dict, annotated table of the OK configurations)."""
    ok = bench[bench.status == "OK"].copy()
    ok["patch_t"] = ok["patch"].apply(lambda s: tuple(int(v) for v in str(s).strip("()").split(",")))
    ok["fov_cm3"] = ok["patch_t"].apply(lambda p: float(np.prod(np.asarray(p) * np.asarray(target_spacing))) / 1e3)
    ok["patches_in_budget"] = (budget_h * 3600 * safety / ok.t_iter_median_s * ok.batch).astype(int)
    feas = ok[
        (ok.peak_GB <= mem_budget_gb * (1 - headroom))
        & (ok.patches_in_budget >= min_patches)
        & (ok.base_channels == base)
    ]
    if not len(feas):
        raise RuntimeError("no benchmarked configuration satisfies the selection rule")
    sel = feas.sort_values(["fov_cm3", "batch"], ascending=False).iloc[0]
    return dict(
        config_id=sel.config_id,
        batch=int(sel.batch),
        patch=list(sel.patch_t),
        base=int(sel.base_channels),
        levels=int(sel.levels),
        t_iter_s=float(sel.t_iter_median_s),
        peak_GB=float(sel.peak_GB),
        fov_cm3=float(sel.fov_cm3),
        patches_in_budget=int(sel.patches_in_budget),
    ), ok
