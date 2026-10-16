"""Phase 8・13：画像と時系列のパッチ分割（Patchify）と、その逆変換（Unpatchify）。

Phase 8 で patchify を、Phase 13 で unpatchify と1次元版を実装します。
`uv run pytest tests/test_phase08.py tests/test_phase13_14.py -v` を通します。

並び順の約束（einops の書き方）:
    patchify   : 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)'   先頭のパッチが画像の左上
    patchify1d : 'b c (n p) -> b n (p c)'
"""

import torch


def patchify(x: torch.Tensor, patch: int) -> torch.Tensor:
    """画像 (B, C, H, W) -> パッチの系列 (B, N, patch × patch × C)。N = (H / patch) × (W / patch)。

    例: (B, 1, 28, 28)、patch=4 -> (B, 49, 16)
    """
    raise NotImplementedError


def unpatchify(p: torch.Tensor, patch: int, channels: int, size: int) -> torch.Tensor:
    """patchify の逆変換。(B, N, patch × patch × C) -> (B, C, size, size)。

    patchify → unpatchify で元の画像と1画素のズレもなく一致すること（torch.equal）。
    """
    raise NotImplementedError


def patchify1d(x: torch.Tensor, patch: int) -> torch.Tensor:
    """時系列 (B, C, L) -> (B, L / patch, patch × C)。（Phase 13 の時系列課題）"""
    raise NotImplementedError


def unpatchify1d(p: torch.Tensor, patch: int, channels: int) -> torch.Tensor:
    """patchify1d の逆変換。(B, N, patch × C) -> (B, C, N × patch)。"""
    raise NotImplementedError
