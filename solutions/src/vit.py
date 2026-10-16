"""【解答】Phase 8：ミニ ViT と 1D ViT"""

import torch
import torch.nn as nn

from src.transformer import TransformerBlock


class ViT(nn.Module):
    """(B, C, H, W) -> (B, num_classes)。

    パッチ埋め込み（stride = kernel の Conv）は「パッチに分けて Linear をかける」のと同じ計算。
    CLS トークンは学習可能な1トークンで、Attention を通じて全パッチの情報を集める「まとめ役」になる。
    """

    def __init__(self, img_size: int = 28, patch: int = 4, in_ch: int = 1, dim: int = 64,
                 depth: int = 6, num_heads: int = 4, num_classes: int = 10):
        super().__init__()
        n = (img_size // patch) ** 2                                   # パッチ数 N（28/4=7 → 49）
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)   # 学習可能な位置埋め込み
        self.blocks = nn.ModuleList([TransformerBlock(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)                                        # (B, D, 7, 7)
        x = x.flatten(2).transpose(1, 2)                               # (B, 49, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)                # (B, 1, D)
        x = torch.cat([cls, x], dim=1) + self.pos_embed                # (B, 50, D)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)[:, 0])                           # CLS トークンの出力で分類


class ViT1d(nn.Module):
    """時系列課題：(B, C, L) -> (B, num_classes)。Conv1d(stride = patch) で長さ p の窓を1トークンにする。"""

    def __init__(self, seq_len: int = 256, patch: int = 16, in_ch: int = 2, dim: int = 64,
                 depth: int = 4, num_heads: int = 4, num_classes: int = 3):
        super().__init__()
        self.patch_embed = nn.Conv1d(in_ch, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len // patch + 1, dim) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).transpose(1, 2)                        # (B, L/p, D)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)[:, 0])
