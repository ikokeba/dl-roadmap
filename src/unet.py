"""Phase 11：U-Net と Timestep Embedding（2D 画像用と、時系列課題の 1D 用）。

`uv run pytest tests/test_phase11.py -v` を通します。

構造:
    エンコーダ（解像度を半分にしながらチャンネルを増やす）→ ボトルネック → デコーダ（解像度を戻す）
    同じ解像度どうしを torch.cat（チャンネル方向）で結ぶ Skip Connection
    ResBlock: GroupNorm → SiLU → Conv を2回、入力を足し戻す（チャンネル数が変わるなら 1×1 Conv で合わせる）
    時間注入: t → sinusoidal_embedding → MLP → 各 ResBlock で nn.Linear によりチャンネル数に射影し、
             (B, C, 1, 1) に変形して特徴マップに足す

注意: 出力層をゼロで初期化すると「t が違えば出力が変わる」テストが通らない（出力が常に 0 になる）。
     U-Net では出力層をゼロ初期化しないこと。
"""

import torch
import torch.nn as nn

from src.transformer import sinusoidal_embedding


class UNet(nn.Module):
    """画像 x (B, in_ch, H, W) と t (B,) -> ノイズ予測 (B, out_ch, H, W)。

    ch_mult の長さが解像度の段数。(1, 2, 2, 2) なら 32 → 16 → 8 → 4 と3回半分にする。
    MNIST は transforms.Pad(2) で 32×32 にしてから入れる。
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base_ch: int = 64, ch_mult=(1, 2, 2, 2),
                 num_res_blocks: int = 2, time_dim: int = 256):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class UNet1d(nn.Module):
    """時系列課題：x (B, in_ch, L) と t (B,) -> (B, out_ch, L)。Conv2d を Conv1d に置き換えた版。

    長さ 256 を 256 → 128 → 64 → 32 と3回縮小して元に戻す。
    生成用は in_ch=1、Phase 17 の復元用は x_t に観測信号2チャンネルを重ねた in_ch=3（out_ch はどちらも 1）。
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base_ch: int = 32, ch_mult=(1, 2, 2, 2),
                 num_res_blocks: int = 2, time_dim: int = 128):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
