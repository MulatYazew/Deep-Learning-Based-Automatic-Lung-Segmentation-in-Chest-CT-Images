"""LCTSC 3D U-Net lung segmentation package.

Import guard (CLAUDE.md §2.1): ``PYTORCH_ENABLE_MPS_FALLBACK`` must be "0" *before* torch is imported, so that an
unsupported MPS operator raises instead of silently running on the CPU. This module never imports torch itself.
"""
import os as _os
import sys as _sys

__version__ = "1.0.0"

if "torch" not in _sys.modules:
    _os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
elif _os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
    raise RuntimeError("torch was imported before src with PYTORCH_ENABLE_MPS_FALLBACK != '0': restart the kernel "
                       "and import src (or set the variable) before torch.")
