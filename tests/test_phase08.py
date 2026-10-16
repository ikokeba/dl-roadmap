"""Phase 8：Patchify とミニ ViT（src/patch.py・src/vit.py）"""

import torch

from src.patch import patchify
from src.vit import ViT, ViT1d


def test_patchify_shape():
    assert patchify(torch.randn(2, 1, 28, 28), patch=4).shape == (2, 49, 16)


def test_patchify_first_patch_is_top_left():
    x = torch.arange(28 * 28, dtype=torch.float).view(1, 1, 28, 28)
    assert torch.equal(patchify(x, patch=4)[0, 0], x[0, 0, :4, :4].reshape(-1))


def test_vit_output_shape():
    assert ViT()(torch.randn(2, 1, 28, 28)).shape == (2, 10)


def test_vit1d_output_shape():
    assert ViT1d(patch=16)(torch.randn(2, 2, 256)).shape == (2, 3)
