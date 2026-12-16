"""Training: learning-rate schedule, time estimate, overfit experiment and the resumable training loop.

Optimiser AdamW (lr, weight decay from config), linear warm-up then cosine decay to ``final_lr``; gradient clipping;
float32; fixed iterations per epoch; ``last.pt`` every epoch (model, optimiser, epoch, best, sampler RNG state) and
``best.pt`` = highest MEAN validation Dice (full-volume, original grid, 9 validation patients) — the only selection
criterion. Epoch log: work/logs/<run_id>_epochs.csv.

Time model: T = N_iter·t_iter + N_val·t_val + N_ckpt·t_ckpt (measured t_iter from the benchmark, t_val from the
sliding-window benchmark).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from config.config import Config
from src import dataset, evaluation, metrics, preprocessing, utils
from src.losses import dice_bce_loss
from src.model import ResUNet3D


def lr_at(it: int, total: int, base: float, warm: int, final: float) -> float:
    """Linear warm-up over `warm` iterations, then cosine decay from `base` to `final` at `total`."""
    if it < warm:
        return base * (it + 1) / warm
    t = (it - warm) / max(1, total - warm)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * min(t, 1.0)))


def estimate_time(budget_h: float, t_iter_s: float, iters_per_epoch: int, val_every: int, t_val_s: float,
                  t_ckpt_s: float = 3.0) -> Dict[str, Any]:
    """Largest number of epochs with N·(ipe·t_iter + t_ckpt) + (N/val_every)·t_val ≤ budget."""
    per_epoch = iters_per_epoch * t_iter_s + t_ckpt_s + t_val_s / val_every
    n = int(budget_h * 3600 // per_epoch)
    return dict(budget_h=budget_h, t_iter_s=t_iter_s, iters_per_epoch=iters_per_epoch, val_every=val_every,
                t_val_s=t_val_s, t_ckpt_s=t_ckpt_s, epochs=n, total_iters=n * iters_per_epoch,
                est_total_h=n * per_epoch / 3600)


def overfit_experiment(cfg: Config, case: Dict[str, Any], ref_lung: np.ndarray, sel: Dict[str, Any], device: str,
                       n_iter: int, eval_every: int = 50) -> pd.DataFrame:
    """One patient, augmentation off, 8 fixed batches; full-volume Dice on the original grid every `eval_every`.
    Proves learnability of the pipeline (labels aligned, loss and optimiser working), not generalisation."""
    patch, bs = tuple(sel["patch"]), sel["batch"]
    smp = dataset.PatchSampler([case], patch, cfg, augment=False, seed=1)
    fixed = [smp.batch(bs) for _ in range(8)]
    utils.set_seed(cfg.seed)
    m = ResUNet3D(sel["base"], sel.get("levels", 4)).to(device)
    opt = torch.optim.AdamW(m.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    hist, t0 = [], time.time()
    for it in range(n_iter):
        m.train()
        xb, yb = fixed[it % len(fixed)]
        loss = dice_bce_loss(m(xb.to(device)), yb.to(device), cfg.loss_alpha, cfg.loss_beta, cfg.loss_eps)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (it + 1) % eval_every == 0 or it == n_iter - 1:
            prob = evaluation.predict_case_prob(cfg, m, case, patch, device)
            hist.append(dict(iteration=it + 1, loss=float(loss.detach()), full_volume_dice=metrics.dice_binary(prob >= 0.5, ref_lung),
                             seconds=time.time() - t0))
            print(hist[-1], flush=True)
    case["overfit_pred"] = (prob >= 0.5).astype(np.uint8)
    del m, opt
    return pd.DataFrame(hist)


def train(cfg: Config, train_cases: List[Dict[str, Any]], val_cases: List[Dict[str, Any]], sel: Dict[str, Any],
          plan: Dict[str, Any], device: str, ckpt_dir: Path, log_file: Path) -> Dict[str, Any]:
    """Resumable training loop (see module docstring). Returns {best, epochs_done, log_file}."""
    patch, bs = tuple(sel["patch"]), sel["batch"]
    epochs, ipe, val_every = plan["epochs"], plan["iters_per_epoch"], plan["val_every"]
    total_it = epochs * ipe
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    utils.set_seed(cfg.seed)
    model = ResUNet3D(sel["base"], sel.get("levels", 4)).to(device)
    opt = torch.optim.AdamW(model.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    sampler = dataset.PatchSampler(train_cases, patch, cfg, augment=True, seed=cfg.seed)
    val_sampler_seed = 123
    start_epoch, best = 0, -1.0
    if (ckpt_dir / "last.pt").exists():
        ck = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        sampler.rng.bit_generator.state = ck["rng"]
        print(f"resumed from epoch {ck['epoch']} (best {best:.4f})", flush=True)
    log = pd.read_csv(log_file).to_dict("records") if (log_file.exists() and start_epoch > 0) else []
    for ep in range(start_epoch, epochs):
        model.train(); te = time.time(); losses = []
        for i in range(ipe):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * ipe + i, total_it, cfg.lr, cfg.warmup_iters, cfg.final_lr)
            xb, yb = sampler.batch(bs)
            loss = dice_bce_loss(model(xb.to(device)), yb.to(device), cfg.loss_alpha, cfg.loss_beta, cfg.loss_eps)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip); opt.step()
            losses.append(float(loss))
        row: Dict[str, Any] = dict(epoch=ep, iteration=(ep + 1) * ipe, train_loss=float(np.mean(losses)),
                                   lr=opt.param_groups[0]["lr"], train_seconds=time.time() - te,
                                   mps_driver_GB=torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else np.nan)
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            tv = time.time()
            ds = []
            for c in val_cases:
                prob = evaluation.predict_case_prob(cfg, model, c, patch, device)
                ds.append(metrics.dice_binary(prob >= cfg.threshold, c["ref"]))
            row.update(val_dice_mean=float(np.mean(ds)), val_dice_median=float(np.median(ds)),
                       val_dice_min=float(np.min(ds)), val_seconds=time.time() - tv)
            vs = dataset.PatchSampler(val_cases, patch, cfg, augment=False, seed=val_sampler_seed)
            with torch.no_grad():
                model.eval()
                row["val_loss"] = float(np.mean([float(dice_bce_loss(model(xb.to(device)), yb.to(device), cfg.loss_alpha,
                                                                     cfg.loss_beta, cfg.loss_eps))
                                                 for xb, yb in (vs.batch(bs) for _ in range(6))]))
            if row["val_dice_mean"] > best:
                best = row["val_dice_mean"]
                torch.save(dict(model=model.state_dict(), epoch=ep, val_dice_mean=best, config=sel), ckpt_dir / "best.pt")
        log.append(row)
        pd.DataFrame(log).to_csv(log_file, index=False)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, best=best,
                        rng=sampler.rng.bit_generator.state, config=sel), ckpt_dir / "last.pt")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return dict(best=best, epochs_done=epochs, log_file=str(log_file))
