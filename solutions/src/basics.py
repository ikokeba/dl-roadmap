"""【解答】Phase 1〜2：配列の変形と自動微分"""

import numpy as np
import torch


# ---------------------------------------------------------------- Phase 1：配列の変形
def flat_to_image(x: np.ndarray, channels: int, height: int, width: int) -> np.ndarray:
    """(N, D) -> (B, C, H, W)。

    reshape は「メモリ上の並び順を変えずに、区切り方だけを変える」操作。
    MNIST の 784 次元は「1行目の28画素、2行目の28画素…」の順に並んでいるので、
    (C, H, W) = (1, 28, 28) と区切り直せば、そのまま画像になる。
    """
    return x.reshape(x.shape[0], channels, height, width)          # (N, D) -> (N, C, H, W)


def to_channels_last(x: np.ndarray) -> np.ndarray:
    """(B, C, H, W) -> (B, H, W, C)。

    transpose は軸の順番を入れ替える（＝並び順が変わる）。
    新しい軸の順番を「元の何番目の軸か」で指定する：(0, 2, 3, 1) = (B, H, W, C)。
    """
    return x.transpose(0, 2, 3, 1)                                  # (B, C, H, W) -> (B, H, W, C)


def window_1d(x: np.ndarray, window: int) -> np.ndarray:
    """(N, C, L) -> (N, L/window, window × C)。

    1. reshape で時間軸 L を (n, window) に区切る        : (N, C, n, window)
    2. transpose でチャンネルを最後に回す                : (N, n, window, C)
       → 1窓の中が「時刻ごとに全チャンネル」の順になる
    3. reshape で最後の2軸をつなげる                     : (N, n, window × C)
    """
    n, c, l = x.shape
    x = x.reshape(n, c, l // window, window)                        # (N, C, n, w)
    x = x.transpose(0, 2, 3, 1)                                     # (N, n, w, C)
    return x.reshape(n, l // window, window * c)                    # (N, n, w*C)


# ---------------------------------------------------------------- Phase 2：自動微分
def grad_of_square(x: float) -> float:
    """y = x² の微分を backward で求める（答えは 2x）。"""
    t = torch.tensor(float(x), requires_grad=True)   # 微分したい変数は requires_grad=True で作る
    y = t ** 2                                       # 順伝播：計算グラフが記録される
    y.backward()                                     # 逆伝播：dy/dt が t.grad に入る
    return t.grad.item()


def grad_of_sin_square(x: float) -> float:
    """y = sin(x²) の微分を backward で求める（連鎖律で 2x·cos(x²)）。

    backward は出力側から「cos(u)（sin の局所微分）」×「2x（u = x² の局所微分）」を掛けていく。
    """
    t = torch.tensor(float(x), requires_grad=True)
    torch.sin(t ** 2).backward()
    return t.grad.item()
