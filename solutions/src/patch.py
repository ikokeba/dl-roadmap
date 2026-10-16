"""【解答】Phase 8・13：Patchify / Unpatchify

einops.rearrange は「変形の意図」を文字列で書ける。括弧 (h p1) は「h 個の塊 × 塊の中の p1」という意味。
view だけで書くと、行と列を取り違えても Shape は合ってしまうので、完全一致テストで必ず確かめる。
"""

import torch
from einops import rearrange


def patchify(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, N, p·p·C)。パッチは左上から右へ、行ごとに並ぶ（(h w) の順）。"""
    return rearrange(x, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=patch, p2=patch)


def unpatchify(p: torch.Tensor, patch: int, channels: int, size: int) -> torch.Tensor:
    """patchify の逆。h = size / patch を教えれば、残りの軸の大きさは einops が割り出す。"""
    return rearrange(p, "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
                     h=size // patch, p1=patch, p2=patch, c=channels)


def patchify1d(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, C, L) -> (B, L/p, p·C)。1窓の中は「時刻ごとに全チャンネル」の順。"""
    return rearrange(x, "b c (n p) -> b n (p c)", p=patch)


def unpatchify1d(p: torch.Tensor, patch: int, channels: int) -> torch.Tensor:
    """patchify1d の逆。(B, N, p·C) -> (B, C, N·p)。"""
    return rearrange(p, "b n (p c) -> b c (n p)", p=patch, c=channels)
