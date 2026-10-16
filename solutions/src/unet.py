"""【解答】Phase 11：U-Net（2D）と 1D U-Net

2D と 1D で違うのは畳み込みの種類（Conv2d / Conv1d）だけなので、共通の _UNet を作って使い分ける。
"""

import torch
import torch.nn as nn

from src.transformer import sinusoidal_embedding


def _norm(c: int) -> nn.GroupNorm:
    """GroupNorm はバッチサイズに依存しない正規化。グループ数はチャンネル数を割り切る値にする。"""
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


class ResBlock(nn.Module):
    """GroupNorm → SiLU → Conv を2回。間に時間埋め込みを足し、最後に入力を足し戻す（残差）。"""

    def __init__(self, cin: int, cout: int, time_dim: int, conv):
        super().__init__()
        self.norm1, self.conv1 = _norm(cin), conv(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = _norm(cout), conv(cout, cout, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, cout)              # 時間埋め込みをチャンネル数に射影
        self.skip = conv(cin, cout, 1) if cin != cout else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x, temb):
        h = self.conv1(self.act(self.norm1(x)))
        # (B, C) -> (B, C, 1, 1)（1D なら (B, C, 1)）にして足す。全画素に同じ値がブロードキャストされる
        h = h + self.time_proj(temb).view(temb.shape[0], -1, *([1] * (x.dim() - 2)))
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class _UNet(nn.Module):
    def __init__(self, in_ch, out_ch, base_ch, ch_mult, num_res_blocks, time_dim, dims):
        super().__init__()
        conv = nn.Conv2d if dims == 2 else nn.Conv1d
        up_conv = nn.ConvTranspose2d if dims == 2 else nn.ConvTranspose1d
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.stem = conv(in_ch, base_ch, 3, padding=1)

        # ---- エンコーダ：各段で ResBlock を重ね、段の終わりで解像度を半分にする
        chs = [base_ch * m for m in ch_mult]
        self.down_blocks, self.downsamples = nn.ModuleList(), nn.ModuleList()
        c = base_ch
        skip_chs = [c]                                          # Skip Connection で渡す特徴のチャンネル数
        for level, c_out in enumerate(chs):
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResBlock(c, c_out, time_dim, conv))
                c = c_out
                skip_chs.append(c)
            if level < len(chs) - 1:
                self.downsamples.append(conv(c, c, 3, stride=2, padding=1))   # 解像度 1/2
                skip_chs.append(c)

        # ---- ボトルネック
        self.mid = nn.ModuleList([ResBlock(c, c, time_dim, conv), ResBlock(c, c, time_dim, conv)])

        # ---- デコーダ：エンコーダの特徴を torch.cat でつないでから ResBlock に通す
        self.up_blocks, self.upsamples = nn.ModuleList(), nn.ModuleList()
        for level, c_out in reversed(list(enumerate(chs))):
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(ResBlock(c + skip_chs.pop(), c_out, time_dim, conv))
                c = c_out
            if level > 0:
                self.upsamples.append(up_conv(c, c, 4, stride=2, padding=1))   # 解像度 ×2
        self.num_res_blocks, self.num_levels = num_res_blocks, len(chs)
        # 出力層はゼロ初期化しない（t によって出力が変わることをテストで確かめるため）
        self.head = nn.Sequential(_norm(c), nn.SiLU(), conv(c, out_ch, 3, padding=1))

    def forward(self, x, t):
        temb = self.time_mlp(sinusoidal_embedding(t, self.time_dim))   # t -> (B, time_dim)
        h = self.stem(x)
        skips = [h]
        k = 0
        for level in range(self.num_levels):
            for _ in range(self.num_res_blocks):
                h = self.down_blocks[k](h, temb)
                k += 1
                skips.append(h)
            if level < self.num_levels - 1:
                h = self.downsamples[level](h)
                skips.append(h)
        for blk in self.mid:
            h = blk(h, temb)
        k = 0
        for j, level in enumerate(reversed(range(self.num_levels))):
            for _ in range(self.num_res_blocks + 1):
                h = self.up_blocks[k](torch.cat([h, skips.pop()], dim=1), temb)   # チャンネル方向に連結
                k += 1
            if level > 0:
                h = self.upsamples[j](h)
        return self.head(h)


class UNet(_UNet):
    """(B, in_ch, 32, 32) と t (B,) -> (B, out_ch, 32, 32)。ch_mult=(1,2,2,2) で 32→16→8→4。"""

    def __init__(self, in_ch=1, out_ch=1, base_ch=64, ch_mult=(1, 2, 2, 2), num_res_blocks=2, time_dim=256):
        super().__init__(in_ch, out_ch, base_ch, ch_mult, num_res_blocks, time_dim, dims=2)


class UNet1d(_UNet):
    """(B, in_ch, 256) と t (B,) -> (B, out_ch, 256)。256→128→64→32。"""

    def __init__(self, in_ch=1, out_ch=1, base_ch=32, ch_mult=(1, 2, 2, 2), num_res_blocks=2, time_dim=128):
        super().__init__(in_ch, out_ch, base_ch, ch_mult, num_res_blocks, time_dim, dims=1)
