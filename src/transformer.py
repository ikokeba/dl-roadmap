"""Phase 7：Transformer Block と sinusoidal 位置エンコーディング。

`uv run pytest tests/test_phase07.py -v` を通します。
sinusoidal_embedding は第3章以降、拡散ステップ t の埋め込みとしても再利用します。
"""

import torch
import torch.nn as nn

from src.attention import MultiHeadAttention


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """位置（または拡散ステップ）t (N,) を (N, dim) の埋め込みに変換する。dim は偶数。

    PE[pos, 2i]   = sin(pos / 10000^(2i/dim))   … 偶数列が sin
    PE[pos, 2i+1] = cos(pos / 10000^(2i/dim))   … 奇数列が cos
    t は long でも float でもよい（Phase 19 では 0〜1000 の小数が入る）。出力は float32。
    """
    raise NotImplementedError


class FeedForward(nn.Module):
    """Linear(dim → dim × mlp_ratio) → GELU → Linear(→ dim)"""

    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, D) -> (B, L, D)
        raise NotImplementedError


class TransformerBlock(nn.Module):
    """Pre-LN の Transformer Block（このロードマップでは Pre-LN で統一する）。

    x = x + attn(norm1(x))
    x = x + ffn(norm2(x))
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:  # (B, L, D) -> (B, L, D)
        raise NotImplementedError
