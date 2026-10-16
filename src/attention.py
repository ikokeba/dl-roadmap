"""Phase 6：Scaled Dot-Product Attention と Multi-Head Attention。

`nn.MultiheadAttention` や `F.scaled_dot_product_attention` を使わずに自作します。
`uv run pytest tests/test_phase06.py -v` を通します。
ここで作る MultiHeadAttention は Phase 7（Transformer）・Phase 14（DiT）・Phase 21（LoRA）で再利用します。
"""

import torch
import torch.nn as nn


def scaled_dot_product_attention(q, k, v, mask=None):
    """q, k, v: (B, h, L, d)。mask: (L, L) の bool、True の位置だけ参照する。
    戻り値: (出力 (B, h, L, d), Attention重み (B, h, L, L))

    ヒント: マスクする位置のスコアを -inf にしてから softmax すると、その位置の重みはちょうど 0 になる。
    """
    raise NotImplementedError


class MultiHeadAttention(nn.Module):
    """(B, L, D) -> (B, L, D) の Multi-Head Self-Attention。

    約束（Phase 21 の LoRA が名前で層を探すため、この名前で作ること）:
        self.q_proj, self.k_proj, self.v_proj : nn.Linear(dim, dim)   Q・K・V の作成
        self.out_proj                         : nn.Linear(dim, dim)   ヘッドを結合した後の出力
    可視化用に、直近の Attention 重み (B, h, L, L) を self.attn_weights に保存しておくと便利。
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:  # (B, L, D) -> (B, L, D)
        raise NotImplementedError
