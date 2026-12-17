"""Model: shapes for several patches, forward/backward on CPU and MPS, random initialisation, parameter count."""

import pytest
import torch

from src.losses import dice_bce_loss
from src.model import ResUNet3D, n_params, receptive_field


@pytest.mark.parametrize("shape", [(1, 1, 32, 32, 16), (2, 1, 64, 48, 32), (1, 1, 48, 64, 24)])
def test_shapes_cpu(shape):
    m = ResUNet3D(8, 4)
    out = m(torch.zeros(shape))
    assert tuple(out.shape) == shape


def test_backward_cpu():
    m = ResUNet3D(8, 4)
    x = torch.rand(1, 1, 32, 32, 16)
    y = (torch.rand_like(x) > 0.5).float()
    dice_bce_loss(m(x), y).backward()
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_forward_backward_mps():
    m = ResUNet3D(8, 4).to("mps")
    x = torch.rand(1, 1, 32, 32, 16, device="mps")
    y = (torch.rand_like(x) > 0.5).float()
    loss = dice_bce_loss(m(x), y)
    loss.backward()
    assert torch.isfinite(loss).item()


def test_random_init_differs_by_seed():
    torch.manual_seed(0)
    a = ResUNet3D(8, 4)
    torch.manual_seed(1)
    b = ResUNet3D(8, 4)
    assert not torch.equal(a.enc[0].c1.weight, b.enc[0].c1.weight)
    assert all(torch.count_nonzero(m.bias) == 0 for m in a.modules() if isinstance(m, torch.nn.Conv3d))


def test_param_count_and_rf():
    assert n_params(ResUNet3D(16, 4)) == 1423841  # value reported in the notebook
    assert receptive_field(4) == 82
