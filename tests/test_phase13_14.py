"""Phase 13・14：Unpatchify と AdaLN-Zero の DiT（src/patch.py・src/dit.py）"""

import torch

from src.dit import DiT, DiT1d, DiTBlock, modulate
from src.patch import patchify, patchify1d, unpatchify, unpatchify1d


# ---------------------------------------------------------------- Phase 13
def test_roundtrip_is_exact():
    x = torch.randn(4, 3, 32, 32)
    p = patchify(x, patch=4)                      # (B, N, p*p*C)
    assert p.shape == (4, 64, 48)
    assert torch.equal(unpatchify(p, patch=4, channels=3, size=32), x)


def test_first_patch_is_top_left():
    x = torch.arange(64, dtype=torch.float).view(1, 1, 8, 8)
    assert torch.equal(patchify(x, patch=4)[0, 0], x[0, 0, :4, :4].reshape(-1))


def test_second_patch_is_right_of_first():
    x = torch.arange(64, dtype=torch.float).view(1, 1, 8, 8)
    assert torch.equal(patchify(x, patch=4)[0, 1], x[0, 0, :4, 4:].reshape(-1))


def test_roundtrip_1d_is_exact():
    x = torch.randn(4, 2, 256)
    p = patchify1d(x, patch=16)
    assert p.shape == (4, 16, 32)
    assert torch.equal(unpatchify1d(p, patch=16, channels=2), x)


# ---------------------------------------------------------------- Phase 14
def test_modulate():
    h = torch.ones(2, 5, 4)
    shift, scale = torch.full((2, 4), 0.5), torch.full((2, 4), 1.0)
    assert torch.allclose(modulate(h, shift, scale), torch.full((2, 5, 4), 2.5))


def test_block_is_identity_at_init():             # ゲート α のゼロ初期化
    blk = DiTBlock(dim=128, num_heads=4)
    x, c = torch.randn(2, 64, 128), torch.randn(2, 128)
    assert torch.allclose(blk(x, c), x)


def test_dit_output_is_zero_at_init():             # 最終層のゼロ初期化
    model = DiT(img_size=32, patch=4, in_ch=3, dim=128, depth=4, num_heads=4)
    x, t = torch.randn(2, 3, 32, 32), torch.randint(0, 1000, (2,))
    y = model(x, t)
    assert y.shape == x.shape and torch.all(y == 0)


def test_dit_learns_from_zero_init():
    # ゼロ初期化でも勾配が流れて学習が進む（コラム「ゼロで始めても学習が進む理由」）
    model = DiT(img_size=8, patch=4, in_ch=1, dim=32, depth=2, num_heads=4)
    x, t = torch.randn(4, 1, 8, 8), torch.randint(0, 1000, (4,))
    loss = ((model(x, t) - x) ** 2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert any(g.abs().sum() > 0 for g in grads)


def test_dit1d_shape_and_zero_init():
    model = DiT1d(seq_len=256, patch=16, in_ch=1, dim=64, depth=2, num_heads=4)
    x, t = torch.randn(2, 1, 256), torch.randint(0, 1000, (2,))
    y = model(x, t)
    assert y.shape == x.shape and torch.all(y == 0)
