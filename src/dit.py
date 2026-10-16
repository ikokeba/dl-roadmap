"""DiT（Diffusion Transformer）：Phase 14・17・20。

Phase 14 : modulate・DiTBlock・DiT（AdaLN-Zero）       -> tests/test_phase13_14.py
Phase 16 : 時系列課題の DiT1d                            -> tests/test_phase13_14.py
Phase 17 : DiT にクラス条件（num_classes）を追加          -> tests/test_phase17.py
Phase 20 : CrossAttention と TextDiT（テキスト条件付け） -> tests/test_phase20.py

AdaLN-Zero の約束:
    条件ベクトル c から MLP（SiLU → Linear(dim, 6 × dim)）で shift1, scale1, gate1, shift2, scale2, gate2 を作る。
    この Linear は重みもバイアスもゼロで初期化する（→ 初期状態で各ブロックは恒等写像）。
    LayerNorm は elementwise_affine=False にする。
    最終層（FinalLayer の Linear）もゼロで初期化する（→ 初期状態で DiT の出力はゼロ）。
"""

import torch
import torch.nn as nn

from src.attention import MultiHeadAttention
from src.patch import patchify, patchify1d, unpatchify, unpatchify1d
from src.transformer import FeedForward, sinusoidal_embedding


def modulate(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """h (B, N, D)、shift・scale (B, D) -> h ⊙ (1 + scale) + shift（scale・shift は N 方向にブロードキャスト）"""
    raise NotImplementedError


class TimestepEmbedder(nn.Module):
    """t (B,) -> sinusoidal_embedding -> Linear → SiLU → Linear -> (B, dim)"""

    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        raise NotImplementedError

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class DiTBlock(nn.Module):
    """x (B, N, D) と条件 c (B, D) -> (B, N, D)

    x ← x + gate1 ⊙ Attn(modulate(LN(x), shift1, scale1))
    x ← x + gate2 ⊙ FFN(modulate(LN(x), shift2, scale2))
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class FinalLayer(nn.Module):
    """x (B, N, D) と c (B, D) -> (B, N, out_dim)。LN → modulate（shift, scale を c から作る）→ Linear（ゼロ初期化）"""

    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class DiT(nn.Module):
    """画像 x (B, in_ch, img_size, img_size)、t (B,)、（任意で）クラス y (B,) -> ノイズ予測（x と同じ Shape）。

    patchify → Linear で dim に埋め込み → 位置埋め込み（学習可能でも固定の sinusoidal でもよい）
    → c = t の埋め込み（＋ y の埋め込み）→ DiTBlock × depth → FinalLayer → unpatchify

    Phase 17 で num_classes を指定したときは nn.Embedding(num_classes + 1, dim) を持ち、
    最後の番号 num_classes を「空クラス（条件なし）」とする。y=None なら空クラスとして扱う。
    """

    def __init__(self, img_size: int = 32, patch: int = 4, in_ch: int = 3, dim: int = 384, depth: int = 12,
                 num_heads: int = 6, mlp_ratio: int = 4, num_classes: int | None = None):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError


class DiT1d(nn.Module):
    """時系列課題（Phase 14・16）：x (B, in_ch, seq_len)、t (B,) -> (B, out_ch, seq_len)。

    patchify1d / unpatchify1d を使う以外は DiT と同じ。out_ch=None なら in_ch と同じ。
    """

    def __init__(self, seq_len: int = 256, patch: int = 16, in_ch: int = 1, out_ch: int | None = None,
                 dim: int = 128, depth: int = 6, num_heads: int = 4, mlp_ratio: int = 4,
                 num_classes: int | None = None):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError


# ================================================================ Phase 20：テキスト条件付け
class CrossAttention(nn.Module):
    """Query は画像トークン x (B, N, dim)、Key・Value はテキストトークン ctx (B, M, ctx_dim) -> (B, N, dim)。

    softmax((x W_Q)(ctx W_K)ᵀ / √d_k)(ctx W_V) をヘッドに分けて計算し、out_proj で dim に戻す。
    この層自体はゼロ初期化しない（ゼロ初期化は TextDiTBlock 側で行う）。
    """

    def __init__(self, dim: int, ctx_dim: int, num_heads: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TextDiTBlock(nn.Module):
    """DiTBlock の Self-Attention と FFN の間に Cross-Attention を挟んだブロック。

    x ← x + gate1 ⊙ Attn(modulate(LN(x), shift1, scale1))
    x ← x + CrossAttn(LN(x), ctx)       ※ Cross-Attention の後ろに置く Linear をゼロ初期化する
    x ← x + gate2 ⊙ FFN(modulate(LN(x), shift2, scale2))
    """

    def __init__(self, dim: int, ctx_dim: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, c: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TextDiT(nn.Module):
    """x (B, in_ch, img_size, img_size)、t (B,)、テキスト埋め込み ctx (B, M, ctx_dim) -> ノイズ予測。

    CFG の「条件なし」は空文字列 "" の埋め込みで表す（学習時に約10%の確率で置き換える）。
    """

    def __init__(self, img_size: int = 32, patch: int = 4, in_ch: int = 3, dim: int = 384, depth: int = 12,
                 num_heads: int = 6, ctx_dim: int = 512, mlp_ratio: int = 4):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
