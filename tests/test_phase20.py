"""Phase 20：Cross-Attention によるテキスト条件付け（src/dit.py）"""

import torch

from src.dit import CrossAttention, TextDiT


def test_cross_attention_shape():
    ca = CrossAttention(dim=64, ctx_dim=32, num_heads=4)
    x, ctx = torch.randn(2, 16, 64), torch.randn(2, 7, 32)
    assert ca(x, ctx).shape == (2, 16, 64)


def test_output_changes_with_text():
    ca = CrossAttention(dim=64, ctx_dim=32, num_heads=4)
    x = torch.randn(2, 16, 64)
    a = ca(x, torch.randn(2, 7, 32))
    b = ca(x, torch.randn(2, 7, 32))
    assert not torch.allclose(a, b)


def test_no_mixing_between_batch():
    ca = CrossAttention(dim=64, ctx_dim=32, num_heads=4)
    x, ctx = torch.randn(2, 16, 64), torch.randn(2, 7, 32)
    ctx2 = ctx.clone()
    ctx2[1] = torch.randn(7, 32)                  # 2つ目のサンプルの文章だけ変える
    a, b = ca(x, ctx), ca(x, ctx2)
    assert torch.allclose(a[0], b[0], atol=1e-6)  # 1つ目の出力は変わらない
    assert not torch.allclose(a[1], b[1])


def test_text_dit_shape_and_zero_init():
    model = TextDiT(img_size=8, patch=4, in_ch=3, dim=32, depth=2, num_heads=4, ctx_dim=16)
    x, t, ctx = torch.randn(2, 3, 8, 8), torch.randint(0, 1000, (2,)), torch.randn(2, 5, 16)
    y = model(x, t, ctx)
    assert y.shape == x.shape and torch.all(y == 0)
