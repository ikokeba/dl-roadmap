"""【解答】DiT（Phase 14・17・20）

AdaLN-Zero の要点:
  - 条件 c（t の埋め込み＋クラスなど）から shift・scale・gate を作る Linear をゼロ初期化する
    → 学習開始時は gate = 0 なので Attention・FFN の出力が足されず、各ブロックは恒等写像になる
  - 最終層もゼロ初期化 → 開始時の出力は 0（「ノイズの平均」を予測している状態）から始まる
  - 損失を gate で微分すると Attention の出力そのものになり 0 ではないので、gate はすぐ育つ
"""
import math
import torch
import torch.nn as nn
from src.attention import MultiHeadAttention
from src.patch import patchify, patchify1d, unpatchify, unpatchify1d
from src.transformer import FeedForward, sinusoidal_embedding


def modulate(h, shift, scale):
    """h (B, N, D) を、条件から作った scale・shift (B, D) で変調する。N 方向にはブロードキャスト。"""
    return h * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """t -> sinusoidal（固定）-> MLP（学習）-> (B, dim)"""

    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.fd = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(sinusoidal_embedding(t, self.fd))


def _zero(l):
    """重みもバイアスも 0 にした層を返す（AdaLN-Zero の「Zero」）"""
    nn.init.zeros_(l.weight)
    nn.init.zeros_(l.bias)
    return l


class DiTBlock(nn.Module):
    """x ← x + gate1·Attn(modulate(LN(x)))、x ← x + gate2·FFN(modulate(LN(x)))"""

    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn, self.ffn = MultiHeadAttention(dim, num_heads), FeedForward(dim, mlp_ratio)
        # LN は elementwise_affine=False（γ・β は条件 c から作る）。6つのベクトルを出す Linear はゼロ初期化
        self.ada = nn.Sequential(nn.SiLU(), _zero(nn.Linear(dim, 6 * dim)))

    def forward(self, x, c):
        s1, g1, a1, s2, g2, a2 = self.ada(c).chunk(6, -1)      # shift・scale・gate × 2
        x = x + a1.unsqueeze(1) * self.attn(modulate(self.n1(x), s1, g1))
        return x + a2.unsqueeze(1) * self.ffn(modulate(self.n2(x), s2, g2))


class FinalLayer(nn.Module):
    """最後の LN → modulate → Linear（ゼロ初期化）でパッチの画素値に戻す"""

    def __init__(self, dim, out_dim):
        super().__init__()
        self.n = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), _zero(nn.Linear(dim, 2 * dim)))
        self.lin = _zero(nn.Linear(dim, out_dim))

    def forward(self, x, c):
        s, g = self.ada(c).chunk(2, -1)
        return self.lin(modulate(self.n(x), s, g))


def _pos(n, dim):
    """固定の sinusoidal 位置埋め込み (1, n, dim)。DiT の論文と同じく学習しない"""
    return sinusoidal_embedding(torch.arange(n), dim).unsqueeze(0)


class _DiTBase(nn.Module):
    """DiT と DiT1d の共通部分。num_classes を渡すとクラス埋め込み（最後の番号＝空クラス）を持つ"""

    def _init(self, n_tok, tok_dim, dim, depth, num_heads, mlp_ratio, num_classes, out_tok_dim):
        self.embed = nn.Linear(tok_dim, dim)
        self.register_buffer("pos", _pos(n_tok, dim))
        self.temb = TimestepEmbedder(dim)
        self.num_classes = num_classes
        if num_classes is not None:
            self.yemb = nn.Embedding(num_classes + 1, dim)
        self.blocks = nn.ModuleList(DiTBlock(dim, num_heads, mlp_ratio) for _ in range(depth))
        self.final = FinalLayer(dim, out_tok_dim)

    def _cond(self, t, y, B, device, extra=None):
        c = self.temb(t)
        if extra is not None:                                  # 数値条件などを足したいとき（時系列課題用）
            c = c + extra
        if self.num_classes is not None:
            if y is None:
                y = torch.full((B,), self.num_classes, device=device, dtype=torch.long)
            c = c + self.yemb(y)
        return c


class DiT(_DiTBase):
    def __init__(self, img_size=32, patch=4, in_ch=3, dim=384, depth=12, num_heads=6, mlp_ratio=4, num_classes=None):
        super().__init__()
        self.p, self.c, self.s = patch, in_ch, img_size
        self._init((img_size // patch) ** 2, patch * patch * in_ch, dim, depth, num_heads, mlp_ratio, num_classes,
                   patch * patch * in_ch)

    def forward(self, x, t, y=None):
        h = self.embed(patchify(x, self.p)) + self.pos
        c = self._cond(t, y, len(x), x.device)
        for b in self.blocks:
            h = b(h, c)
        return unpatchify(self.final(h, c), self.p, self.c, self.s)


class DiT1d(_DiTBase):
    def __init__(self, seq_len=256, patch=16, in_ch=1, out_ch=None, dim=128, depth=6, num_heads=4, mlp_ratio=4,
                 num_classes=None):
        super().__init__()
        self.p, self.oc = patch, out_ch or in_ch
        self._init(seq_len // patch, patch * in_ch, dim, depth, num_heads, mlp_ratio, num_classes, patch * self.oc)

    def forward(self, x, t, y=None, extra=None):
        """extra: (B, dim) の追加の条件ベクトル（例：心拍数の埋め込み）。c に足される"""
        h = self.embed(patchify1d(x, self.p)) + self.pos
        c = self._cond(t, y, len(x), x.device, extra)
        for b in self.blocks:
            h = b(h, c)
        return unpatchify1d(self.final(h, c), self.p, self.oc)


class CrossAttention(nn.Module):
    """Query は画像トークン、Key・Value はテキストトークン。テキストの長さ M と画像の N は違ってよい"""

    def __init__(self, dim, ctx_dim, num_heads):
        super().__init__()
        self.h = num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj, self.v_proj = nn.Linear(ctx_dim, dim), nn.Linear(ctx_dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        B, N, D = x.shape
        M = ctx.shape[1]
        q = self.q_proj(x).view(B, N, self.h, -1).transpose(1, 2)
        k = self.k_proj(ctx).view(B, M, self.h, -1).transpose(1, 2)
        v = self.v_proj(ctx).view(B, M, self.h, -1).transpose(1, 2)
        w = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(-1)
        return self.out_proj((w @ v).transpose(1, 2).reshape(B, N, D))


class TextDiTBlock(DiTBlock):
    """Self-Attention と FFN の間に Cross-Attention を挟む。後ろの Linear（ca_out）をゼロ初期化"""

    def __init__(self, dim, ctx_dim, num_heads, mlp_ratio=4):
        super().__init__(dim, num_heads, mlp_ratio)
        self.nc = nn.LayerNorm(dim)
        self.ca = CrossAttention(dim, ctx_dim, num_heads)
        self.ca_out = _zero(nn.Linear(dim, dim))

    def forward(self, x, c, ctx):
        s1, g1, a1, s2, g2, a2 = self.ada(c).chunk(6, -1)      # shift・scale・gate × 2
        x = x + a1.unsqueeze(1) * self.attn(modulate(self.n1(x), s1, g1))
        x = x + self.ca_out(self.ca(self.nc(x), ctx))
        return x + a2.unsqueeze(1) * self.ffn(modulate(self.n2(x), s2, g2))


class TextDiT(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, dim=384, depth=12, num_heads=6, ctx_dim=512, mlp_ratio=4):
        super().__init__()
        self.p, self.c, self.s = patch, in_ch, img_size
        self.embed = nn.Linear(patch * patch * in_ch, dim)
        self.register_buffer("pos", _pos((img_size // patch) ** 2, dim))
        self.temb = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList(TextDiTBlock(dim, ctx_dim, num_heads, mlp_ratio) for _ in range(depth))
        self.final = FinalLayer(dim, patch * patch * in_ch)

    def forward(self, x, t, ctx):
        h = self.embed(patchify(x, self.p)) + self.pos
        c = self.temb(t)
        for b in self.blocks:
            h = b(h, c, ctx)
        return unpatchify(self.final(h, c), self.p, self.c, self.s)


class TextDiT1d(nn.Module):
    """時系列課題（Phase 20）：1D 版の TextDiT。x (B, in_ch, L)、t、文章埋め込み ctx (B, M, ctx_dim)"""

    def __init__(self, seq_len=256, patch=16, in_ch=2, dim=128, depth=6, num_heads=4, ctx_dim=512, mlp_ratio=4):
        super().__init__()
        self.p, self.c = patch, in_ch
        self.embed = nn.Linear(patch * in_ch, dim)
        self.register_buffer("pos", _pos(seq_len // patch, dim))
        self.temb = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList(TextDiTBlock(dim, ctx_dim, num_heads, mlp_ratio) for _ in range(depth))
        self.final = FinalLayer(dim, patch * in_ch)

    def forward(self, x, t, ctx):
        h = self.embed(patchify1d(x, self.p)) + self.pos
        c = self.temb(t)
        for b in self.blocks:
            h = b(h, c, ctx)
        return unpatchify1d(self.final(h, c), self.p, self.c)
