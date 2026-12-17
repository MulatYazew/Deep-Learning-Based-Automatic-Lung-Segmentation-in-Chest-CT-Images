"""Project utilities: root discovery, seeding, hashing, environment report, MPS operator smoke test, run status,
quality checks, decision log and experiment register.

Lowest package layer: imports only ``config`` (plus numpy/pandas/torch/stdlib).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.config import Config


# ------------------------------------------------------------------ basics
def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch. MPS kernels are not bit-deterministic: this gives reproducible sampling and
    initialisation, not bit-identical training."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def array_sha256(a: np.ndarray) -> str:
    """SHA-256 of a CT voxel array in a representation shared by both releases: int16, C-contiguous (requires integer
    values within int16; raises otherwise), so the NIfTI and the .npy release hash identically iff voxels are equal."""
    a = np.asarray(a)
    if a.dtype.kind == "f":
        if not (np.isfinite(a).all() and np.array_equal(a, np.round(a))):
            raise ValueError("array is not integer-valued: no int16 hash")
    if a.min() < np.iinfo(np.int16).min or a.max() > np.iinfo(np.int16).max:
        raise ValueError("array outside int16 range")
    return hashlib.sha256(np.ascontiguousarray(a.astype(np.int16)).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_hashes(root: Path) -> dict[str, str]:
    """SHA-256 of every src/*.py and config/config.py (detects modules edited after import)."""
    root = Path(root)
    files = sorted((root / "src").glob("*.py")) + [root / "config" / "config.py"]
    return {str(f.relative_to(root)): sha256_file(f) for f in files}


def git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def ensure_dirs(cfg: Config) -> None:
    """Create the output folders of the project (never touches data folders)."""
    for name in (
        "work",
        "cache",
        "checkpoints",
        "logs",
        "results",
        "tables",
        "quality_checks",
        "run_status",
        "predictions",
        "presentation",
        "figures",
        "processed_cases",
    ):
        cfg.path(name).mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ environment
def environment_report(cfg: Config) -> dict[str, Any]:
    """Write results/environment.json: OS, chip, Python, torch/MPS status, package versions, git commit,
    module hashes, MPS environment variables."""
    import importlib

    import torch

    pk = {}
    for m in (
        "numpy",
        "pandas",
        "scipy",
        "skimage",
        "matplotlib",
        "pydicom",
        "SimpleITK",
        "nibabel",
        "rt_utils",
        "papermill",
        "jupytext",
        "pytest",
    ):
        try:
            mod = importlib.import_module(m)
            pk[m] = getattr(mod, "__version__", None) or (mod.Version_VersionString() if m == "SimpleITK" else "?")
        except Exception as e:  # report, never hide
            pk[m] = f"missing ({type(e).__name__})"
    env = {
        "macos": platform.mac_ver()[0],
        "machine": platform.machine(),
        "chip": subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_recommended_max_memory_GB": round(torch.mps.recommended_max_memory() / 1e9, 2)
        if torch.backends.mps.is_available()
        else None,
        "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "unset"),
        "packages": pk,
        "git_commit": git_commit(Path(cfg.root)),
        "module_hashes": module_hashes(Path(cfg.root)),
    }
    out = cfg.path("results") / "environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=2))
    return env


def mps_operator_smoke_test(cfg: Config) -> pd.DataFrame:
    """Run every operator needed by model, loss and optimiser forward + backward on MPS and CPU, compare outputs
    and gradients (max |Δ|), and write results/tables/device_smoke_test.csv. Status OK / MISMATCH / FAILED."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device("mps")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 4, 12, 12, 8, generator=g)
    tests = {
        "conv3d_k3": (nn.Conv3d(4, 6, 3, padding=1), lambda m, t: m(t)),
        "conv3d_k3_stride2": (nn.Conv3d(4, 6, 3, stride=2, padding=1), lambda m, t: m(t)),
        "conv_transpose3d_k2s2": (nn.ConvTranspose3d(4, 3, 2, stride=2), lambda m, t: m(t)),
        "instance_norm3d_affine": (nn.InstanceNorm3d(4, affine=True), lambda m, t: m(t)),
        "conv3d_k1": (nn.Conv3d(4, 1, 1), lambda m, t: m(t)),
        "leaky_relu": (None, lambda m, t: F.leaky_relu(t, 0.01)),
        "cat_channels": (None, lambda m, t: torch.cat([t, t * 2], 1)),
        "interpolate_trilinear": (
            None,
            lambda m, t: F.interpolate(t, scale_factor=2, mode="trilinear", align_corners=False),
        ),
        "sigmoid": (None, lambda m, t: torch.sigmoid(t)),
        "bce_with_logits": (
            None,
            lambda m, t: F.binary_cross_entropy_with_logits(t, (t > 0).float(), reduction="none"),
        ),
        "soft_dice_terms": (None, lambda m, t: (torch.sigmoid(t) * (t > 0).float()).sum((2, 3, 4))),
    }
    rows = []
    for name, (mod, fn) in tests.items():
        try:
            xc = x.clone().requires_grad_(True)
            yc = fn(mod, xc)
            yc.sum().backward()
            xm = x.clone().to(dev).requires_grad_(True)
            mm = None if mod is None else copy.deepcopy(mod).to(dev)
            ym = fn(mm, xm)
            ym.sum().backward()
            torch.mps.synchronize()
            d_out = float((ym.detach().cpu() - yc.detach()).abs().max())
            d_grad = float((xm.grad.cpu() - xc.grad).abs().max())
            rows.append(
                dict(
                    op=name,
                    status="OK" if (d_out < 1e-3 and d_grad < 1e-3) else "MISMATCH",
                    max_abs_diff_fwd=d_out,
                    max_abs_diff_grad=d_grad,
                    error="",
                )
            )
        except Exception as e:
            rows.append(
                dict(
                    op=name,
                    status="FAILED",
                    max_abs_diff_fwd=np.nan,
                    max_abs_diff_grad=np.nan,
                    error=f"{type(e).__name__}: {str(e)[:200]}",
                )
            )
    try:
        m = nn.Conv3d(1, 2, 3, padding=1).to(dev)
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-5)
        m(torch.randn(1, 1, 8, 8, 8, device=dev)).sum().backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        torch.mps.synchronize()
        rows.append(
            dict(
                op="adamw_step+clip_grad_norm", status="OK", max_abs_diff_fwd=np.nan, max_abs_diff_grad=np.nan, error=""
            )
        )
    except Exception as e:
        rows.append(
            dict(
                op="adamw_step+clip_grad_norm",
                status="FAILED",
                max_abs_diff_fwd=np.nan,
                max_abs_diff_grad=np.nan,
                error=str(e)[:200],
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(cfg.path("tables") / "device_smoke_test.csv", index=False)
    return df


# ------------------------------------------------------------------ run status
class RunStatus:
    """Collects section statuses of one run and writes results/run_status/<run_id>.csv (with module hashes)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rows: list[dict[str, Any]] = []
        self.hashes_at_start = module_hashes(Path(cfg.root))

    def write(self) -> Path:
        out = self.cfg.path("run_status") / f"{self.cfg.run_id}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.rows)
        df["module_hashes"] = json.dumps(self.hashes_at_start)
        df.to_csv(out, index=False)
        return out

    def section(
        self,
        sid: str,
        title: str,
        phase: int,
        role: str,
        requires: Sequence[str] = (),
        files: Sequence[Path] = (),
    ) -> Section:
        """files: artefacts that must already exist (e.g. a checkpoint), otherwise the section is skipped."""
        return Section(self, sid, title, phase, role, requires, files)

    def assert_modules_unchanged(self) -> None:
        """Fail if any src/*.py or config.py changed after this run started (stale imports)."""
        now = module_hashes(Path(self.cfg.root))
        changed = [k for k in now if now[k] != self.hashes_at_start.get(k)]
        if changed:
            raise RuntimeError(f"modules changed after import: {changed} — restart the kernel (fresh papermill run)")


class Section:
    """`with status.section(...) as S: if S.active: ...` — skipped (never bypassed) when the phase exceeds
    PHASE_LIMIT or a prerequisite quality check or artefact is missing; failures are recorded and re-raised."""

    def __init__(self, status: RunStatus, sid, title, phase, role, requires, files=()):
        self.status, self.sid, self.title, self.phase, self.role = status, sid, title, phase, role
        cfg = status.cfg
        self.reason = ""
        if phase > cfg.phase_limit:
            self.reason = f"phase {phase} > PHASE_LIMIT {cfg.phase_limit}"
        else:
            missing = [g for g in requires if not gate_passed(cfg, g)]
            if missing:
                self.reason = "prerequisite quality check not passed (full scope): " + ", ".join(missing)
            else:
                absent = [str(Path(f).name) for f in files if not Path(f).exists()]
                if absent:
                    self.reason = "required artefact missing: " + ", ".join(absent)
        self.active = not self.reason

    def __enter__(self):
        self.t0 = time.time()
        print(f"\n=== {self.sid} [{self.role}] {self.title} — {'RUN' if self.active else 'SKIPPED: ' + self.reason}")
        return self

    def __exit__(self, et, ev, tb):
        st, detail = ("EXECUTED", "") if self.active else ("SKIPPED", self.reason)
        if et is not None:
            st, detail = "FAILED", f"{et.__name__}: {ev}"
        self.status.rows.append(
            dict(
                section=self.sid,
                title=self.title,
                phase=self.phase,
                role=self.role,
                status=st,
                detail=detail,
                duration_s=round(time.time() - self.t0, 1),
            )
        )
        self.status.write()
        return False


# ------------------------------------------------------------------ quality checks
class GateFailure(RuntimeError):
    pass


QUALITY_CHECKS = {
    "data_audit": "Data audit: manifest, DICOM index, RTSTRUCT references, hidden-test inventory",
    "ct_reconstruction": "CT reconstruction: slice order, HU scaling, affine",
    "mask_rasterisation": "Mask rasterisation: contours to voxels, left/right, plausibility",
    "hidden_orientation": "Hidden-test release and orientation",
    "preprocessing": "Preprocessing and its exact inverse",
    "patient_split": "Patient-level split",
    "training_budget": "Model, memory and training-time budget",
    "frozen_recipe": "Frozen recipe validation",
    "submission": "Submission check",
}
# Earlier code names of the quality checks (G0–G8), used in older log rows.
LEGACY_CHECK_IDS = {f"G{i}": k for i, k in enumerate(QUALITY_CHECKS)}


class Gate:
    """Collects checks; :meth:`write` produces results/quality_checks/<check>_<scope>.csv with a '#'-comment header
    (run id, git commit, module hashes, test summary) and raises GateFailure on any critical FAIL."""

    def __init__(self, cfg: Config, gid: str):
        if gid not in QUALITY_CHECKS:
            raise KeyError(f"unknown quality check {gid!r}; expected one of {list(QUALITY_CHECKS)}")
        self.cfg, self.gid, self.scope, self.rows = cfg, gid, cfg.mode, []

    def check(
        self,
        name: str,
        ok: bool | None,
        measured: Any,
        criterion: str,
        critical: bool = True,
        detail: str = "",
        status: str | None = None,
    ) -> None:
        if status is None:
            status = "PASS" if ok else ("FAIL" if critical else "WARN")
        self.rows.append(
            dict(
                check=name,
                critical=critical,
                status=status,
                measured_value=str(measured),
                criterion=criterion,
                detail=detail,
            )
        )

    def skip(self, name: str, criterion: str, reason: str, critical: bool = True) -> None:
        self.check(name, None, "", criterion, critical, reason, status="SKIPPED")

    def tests(self, summary: dict[str, Any]) -> None:
        """Record a pytest summary as a critical check."""
        self.test_summary = summary
        self.check(
            f"pytest {' '.join(summary['files']) or 'tests/ (full suite)'}",
            summary["returncode"] == 0 and summary["failed"] == 0 and summary["errors"] == 0 and summary["passed"] > 0,
            f"{summary['passed']} passed, {summary['failed']} failed, {summary['skipped']} skipped",
            "0 failed",
            detail=summary.get("tail", "")[-300:],
        )

    def write(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        out = self.cfg.path("quality_checks") / f"{self.gid}_{self.scope}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        root = Path(self.cfg.root)
        header = {
            "quality_check": QUALITY_CHECKS[self.gid],
            "run_id": self.cfg.run_id,
            "git_commit": git_commit(root),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "module_hashes": module_hashes(root),
            "tests": getattr(self, "test_summary", None),
        }
        with open(out, "w") as fh:
            for k, v in header.items():
                fh.write(f"# {k}: {json.dumps(v)}\n")
            df.to_csv(fh, index=False)
        fails = df[(df["status"] == "FAIL") & df["critical"].astype(bool)]
        if len(fails):
            raise GateFailure(f"quality check {self.gid} ({self.scope}): critical FAIL in {list(fails['check'])}")
        return df


def gate(cfg: Config, gid: str) -> Gate:
    """Create a quality-check recorder: one CSV per check (see QUALITY_CHECKS) under ``cfg.quality_checks``."""
    return Gate(cfg, gid)


def read_gate(cfg: Config, gid: str, scope: str = "full") -> pd.DataFrame | None:
    f = cfg.path("quality_checks") / f"{gid}_{scope}.csv"
    return pd.read_csv(f, comment="#") if f.exists() else None


def gate_passed(cfg: Config, gid: str) -> bool:
    """Passed only in full scope with every critical check PASS."""
    df = read_gate(cfg, gid, "full")
    if df is None or not len(df):
        return False
    crit = df[df["critical"].astype(str).str.lower() == "true"]
    return bool((crit["status"] == "PASS").all())


def run_pytest(cfg: Config, files: Sequence[str]) -> dict[str, Any]:
    """Run pytest on test files in a subprocess (fresh interpreter, MPS fallback disabled); return counts."""
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
    paths = [f"tests/{f}" for f in files] or ["tests/"]  # [] = full suite
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-q",
        "-rs",
        "--color=no",
        "-p",
        "no:cacheprovider",
        *paths,
    ]
    r = subprocess.run(cmd, cwd=cfg.root, capture_output=True, text=True, env=env)
    import re

    lines = [re.sub(r"\x1b\[[0-9;]*m", "", x) for x in (r.stdout + r.stderr).strip().splitlines()]
    summary = [x for x in lines if re.search(r"\d+ (passed|failed|skipped|errors?)\b|no tests ran", x)]
    tail = summary[-1] if summary else (lines[-1] if lines else "")

    cnt = {
        k: int(m.group(1)) if (m := re.search(rf"(\d+) {k}", tail)) else 0
        for k in ("passed", "failed", "skipped", "errors", "error")
    }
    cnt["errors"] += cnt.pop("error")
    return dict(files=list(files), returncode=r.returncode, tail=tail, **cnt)


# ------------------------------------------------------------------ decision log / experiments
DECISION_COLS = [
    "decision_id",
    "date",
    "phase",
    "question",
    "alternatives_considered",
    "evidence",
    "selected_decision",
    "scientific_justification",
    "status",
    "superseded_by",
]


def log_decision(
    cfg: Config,
    did: str,
    phase: int,
    question: str,
    alternatives: str,
    evidence: str,
    selected: str,
    justification: str,
    status: str = "provisional",
) -> str:
    """Append-only decision log. Identical re-logging is a no-op; a changed decision marks the previous active row
    'superseded' (never deleted) and appends a new versioned row. Returns the active decision id."""
    f = cfg.path("results") / "decision_log.csv"
    df = pd.read_csv(f, dtype=str).fillna("") if f.exists() else pd.DataFrame(columns=DECISION_COLS)
    base = df[df["decision_id"].str.split(".v").str[0] == did]
    active = base[base["status"] != "superseded"]
    if len(active):
        last = active.iloc[-1]
        if last["selected_decision"] == selected and last["status"] == status and last["evidence"] == evidence:
            return last["decision_id"]
        new_id = f"{did}.v{len(base) + 1}"
        df.loc[active.index, "status"] = "superseded"
        df.loc[active.index, "superseded_by"] = new_id
    else:
        new_id = f"{did}.v{len(base) + 1}" if len(base) else did  # every earlier version superseded
    row = dict(
        decision_id=new_id,
        date=time.strftime("%Y-%m-%d"),
        phase=str(phase),
        question=question,
        alternatives_considered=alternatives,
        evidence=evidence,
        selected_decision=selected,
        scientific_justification=justification,
        status=status,
        superseded_by="",
    )
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(f, index=False)
    return new_id


def register_experiment(
    cfg: Config, eid: str, description: str, status: str, result: str = "", notes: str = ""
) -> None:
    """Experiment register: every candidate appears, including 'not run' ones (never discussed as results)."""
    f = cfg.path("results") / "experiments.csv"
    cols = ["experiment_id", "description", "status", "result", "notes", "date"]
    df = pd.read_csv(f, dtype=str).fillna("") if f.exists() else pd.DataFrame(columns=cols)
    df = df[df["experiment_id"] != eid]
    row = dict(
        experiment_id=eid,
        description=description,
        status=status,
        result=result,
        notes=notes,
        date=time.strftime("%Y-%m-%d"),
    )
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(f, index=False)


def write_decisions_markdown(cfg: Config) -> Path:
    """Render results/decision_log.csv as docs/decisions.md: active decisions first, then the superseded history."""
    df = pd.read_csv(cfg.path("results") / "decision_log.csv", dtype=str).fillna("")
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731

    def table(d: pd.DataFrame) -> list[str]:
        rows = ["| ID | Date | Status | Question | Decision |", "|---|---|---|---|---|"]
        rows += [
            f"| {r.decision_id} | {r.date} | {r.status} | {esc(r.question)} | {esc(r.selected_decision)} |"
            for r in d.itertuples()
        ]
        return rows

    active = df[df.status != "superseded"]
    lines = [
        "# Decision log",
        "",
        "Generated from `results/decision_log.csv`, which also holds the alternatives considered, the evidence and the",
        "justification of each row. `APPROVAL-*` rows record sign-offs given before the pipeline became fully",
        "automatic (D-AUTOMATION). Rows are never deleted: a changed decision gets a new versioned row and the old",
        "one is marked superseded.",
        "",
        "## Active decisions",
        "",
        *table(active),
        "",
        "## Superseded",
        "",
        *table(df[df.status == "superseded"]),
        "",
    ]
    out = Path(cfg.root) / "docs" / "decisions.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return out
