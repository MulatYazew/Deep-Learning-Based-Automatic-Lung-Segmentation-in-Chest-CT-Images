"""Metric unit tests: execute the notebook cells tagged `metrics` (plus `dice_binary`) and run their known-answer tests.

The single-notebook rule keeps all functions in LCTSC_3D_UNet_Lung_Segmentation.py; this file only extracts them.
"""
import re
from pathlib import Path

import numpy as np
import pytest

NB = Path(__file__).resolve().parents[1] / "LCTSC_3D_UNet_Lung_Segmentation.py"


def _namespace():
    src = NB.read_text()
    cells = re.split(r"^# %%", src, flags=re.M)
    code = [c.split("\n", 1)[1] for c in cells if c.startswith(' tags=["metrics"]')]
    dice_src = re.search(r"^def dice_binary\(.*?(?=^\S)", src, flags=re.M | re.S).group(0)
    ns = {}
    exec("import numpy as np\nimport scipy.ndimage as ndi\nimport torch\nimport torch.nn.functional as F\n"
         "from typing import *\n" + dice_src, ns)
    for c in code:
        exec(c, ns)
    return ns


NS = _namespace()


@pytest.mark.parametrize("name,ok,detail", NS["run_metric_tests"]())
def test_known_answers(name, ok, detail):
    assert ok, f"{name}: {detail}"


def test_never_average_slices():
    # two patients: per-patient mean differs from pooled Dice (assignment worked example)
    d = NS["dice_binary"]
    A = np.ones((10, 10, 1), bool)
    B = np.zeros((10, 1, 1), bool); B[:] = True
    scores = [d(A, A), d(np.zeros_like(B), B)]
    assert np.mean(scores) == 0.5
