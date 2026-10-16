"""Phase 8：ミニ ViT（Vision Transformer）による画像分類。

`uv run pytest tests/test_phase08.py -v` を通します。
Phase 7 の TransformerBlock を import して重ねます。
"""

import torch
import torch.nn as nn

from src.transformer import TransformerBlock


class ViT(nn.Module):
    """(B, in_ch, img_size, img_size) -> (B, num_classes) の logits。

    構成: パッチ埋め込み nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
          → (B, N, dim) に並べ替え → 先頭に CLS トークンを連結 → 学習可能な位置埋め込みを加算
          → TransformerBlock × depth → LayerNorm → CLS トークンの出力を nn.Linear で分類
    """

    def __init__(self, img_size: int = 28, patch: int = 4, in_ch: int = 1, dim: int = 64,
                 depth: int = 6, num_heads: int = 4, num_classes: int = 10):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, H, W) -> (B, num_classes)
        raise NotImplementedError


class ViT1d(nn.Module):
    """時系列課題：(B, in_ch, seq_len) -> (B, num_classes) の 1D ViT。

    パッチ埋め込みは patchify1d → nn.Linear(patch × in_ch, dim)、
    または nn.Conv1d(in_ch, dim, kernel_size=patch, stride=patch) で作る。
    """

    def __init__(self, seq_len: int = 256, patch: int = 16, in_ch: int = 2, dim: int = 64,
                 depth: int = 4, num_heads: int = 4, num_classes: int = 3):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, L) -> (B, num_classes)
        raise NotImplementedError
