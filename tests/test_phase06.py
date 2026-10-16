"""Phase 6：Attention（src/attention.py）"""

import torch
import torch.nn.functional as F

from src.attention import MultiHeadAttention, scaled_dot_product_attention


def test_matches_pytorch_reference():
    q, k, v = (torch.randn(2, 4, 10, 16) for _ in range(3))
    out, w = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5)
    assert w.shape == (2, 4, 10, 10)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 10), atol=1e-5)


def test_mask_blocks_future():
    q, k, v = (torch.randn(1, 1, 5, 8) for _ in range(3))
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    _, w = scaled_dot_product_attention(q, k, v, mask=mask)
    assert torch.all(w[..., ~mask] == 0)


def test_mha_shape_and_grad():
    mha = MultiHeadAttention(dim=64, num_heads=4)
    x = torch.randn(2, 10, 64)
    y = mha(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert all(p.grad is not None for p in mha.parameters())


def test_mha_layer_names():
    # Phase 21 の LoRA が q_proj・v_proj という名前で層を探す
    mha = MultiHeadAttention(dim=64, num_heads=4)
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        assert isinstance(getattr(mha, name, None), torch.nn.Linear), f"self.{name} を nn.Linear で作る"
