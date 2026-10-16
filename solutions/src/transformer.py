"""【解答】Phase 7：Transformer Block と sinusoidal 位置エンコーディング"""

import torch
import torch.nn as nn

from src.attention import MultiHeadAttention


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t (N,) -> (N, dim)。偶数列が sin、奇数列が cos。

    周波数 1 / 10000^(2i/dim) は、i が小さいほど速く振動し、大きいほどゆっくり振動する。
    いろいろな速さの波を並べるので、近い位置どうしは似た、遠い位置どうしは違うベクトルになる。
    """
    t = t.float().view(-1, 1)                                               # (N, 1)
    i2 = torch.arange(0, dim, 2, dtype=torch.float32, device=t.device)      # 2i = 0, 2, 4, …  (dim/2,)
    angle = t / (10000 ** (i2 / dim))                                       # (N, dim/2) ブロードキャスト
    pe = torch.zeros(t.shape[0], dim, device=t.device)
    pe[:, 0::2] = torch.sin(angle)                                          # 偶数列
    pe[:, 1::2] = torch.cos(angle)                                          # 奇数列
    return pe


class FeedForward(nn.Module):
    """各トークンに独立にかける2層の MLP。中間次元は4倍が標準。"""

    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LN：正規化してから Attention / FFN に通し、元の x に足し戻す。

    残差の通り道（x がそのまま足される経路）に正規化が入らないので、層を深くしても勾配が流れやすい。
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, mlp_ratio)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)     # トークンどうしで情報を混ぜる
        x = x + self.ffn(self.norm2(x))            # 各トークンの中で変換する
        return x
