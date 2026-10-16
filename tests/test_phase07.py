"""Phase 7：Transformer Block と位置エンコーディング（src/transformer.py）"""

import torch

from src.transformer import TransformerBlock, sinusoidal_embedding


def test_sinusoidal_shape_and_t0():
    pe = sinusoidal_embedding(torch.arange(50), 64)
    assert pe.shape == (50, 64)
    assert torch.allclose(pe[0, 0::2], torch.zeros(32))    # t = 0 の行：sin = 0
    assert torch.allclose(pe[0, 1::2], torch.ones(32))     # t = 0 の行：cos = 1


def test_sinusoidal_formula():
    pe = sinusoidal_embedding(torch.tensor([7]), 16)
    i = 3
    angle = 7 / 10000 ** (2 * i / 16)
    assert torch.allclose(pe[0, 2 * i], torch.tensor(angle).sin(), atol=1e-5)
    assert torch.allclose(pe[0, 2 * i + 1], torch.tensor(angle).cos(), atol=1e-5)


def test_sinusoidal_accepts_float():
    pe = sinusoidal_embedding(torch.tensor([0.25, 500.0]), 32)   # Phase 19 では小数の t が入る
    assert pe.shape == (2, 32) and pe.dtype == torch.float32


def test_stacked_blocks_keep_shape():
    blocks = torch.nn.Sequential(*[TransformerBlock(dim=64, num_heads=4) for _ in range(6)])
    x = torch.randn(2, 10, 64)
    assert blocks(x).shape == x.shape


def test_block_is_pre_ln_residual():
    # 残差接続があるので、ブロックの出力は入力から大きく離れない（Post-LN だと正規化されて離れる）
    blk = TransformerBlock(dim=64, num_heads=4)
    x = torch.randn(2, 10, 64) * 10 + 5
    y = blk(x)
    assert (y.mean() - x.mean()).abs() < 2.0
