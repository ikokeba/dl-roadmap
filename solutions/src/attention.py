"""【解答】Phase 6：Scaled Dot-Product Attention と Multi-Head Attention"""

import math

import torch
import torch.nn as nn


def scaled_dot_product_attention(q, k, v, mask=None):
    """q, k, v: (B, h, L, d)。mask: (L, L) の bool（True の位置だけ参照する）。
    戻り値: (出力 (B, h, L, d), Attention重み (B, h, L, L))
    """
    d_k = q.shape[-1]
    # 類似度 QKᵀ を √d_k で割る。割らないと内積の分散が d_k になり、softmax が飽和して勾配が消える
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # (B, h, L, L)
    if mask is not None:
        # 参照しない位置を -inf にすると、softmax 後の重みがちょうど 0 になる
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)                            # 各行（Query ごと）の和が 1
    return weights @ v, weights                                 # (B, h, L, d), (B, h, L, L)


class MultiHeadAttention(nn.Module):
    """(B, L, D) -> (B, L, D)。D を h 個のヘッドに分け、それぞれで Attention を計算して結合する。"""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, "dim は num_heads で割り切れる必要がある"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # 層の名前は Phase 21 の LoRA が探す名前に合わせる
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_weights = None                                # 可視化用に直近の重みを保存

    def _split(self, t):                                        # (B, L, D) -> (B, h, L, D/h)
        B, L, _ = t.shape
        return t.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self._split(self.q_proj(x)), self._split(self.k_proj(x)), self._split(self.v_proj(x))
        out, w = scaled_dot_product_attention(q, k, v, mask)    # (B, h, L, D/h)
        self.attn_weights = w.detach()
        # transpose した後はメモリが連続していないので、view ではなく reshape を使う
        out = out.transpose(1, 2).reshape(B, L, D)              # (B, L, h, D/h) -> (B, L, D)
        return self.out_proj(out)
