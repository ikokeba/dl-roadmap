"""Phase 1〜2：配列の変形と自動微分。

`raise NotImplementedError` の部分を自分で実装し、
`uv run pytest tests/test_phase01.py -v`（Phase 2 は test_phase02.py）を通します。
"""

import numpy as np
import torch


# ---------------------------------------------------------------- Phase 1：配列の変形
def flat_to_image(x: np.ndarray, channels: int, height: int, width: int) -> np.ndarray:
    """(N, D) を (B, C, H, W) に変形する。D = C × H × W。

    例: (64, 784) -> (64, 1, 28, 28)
    """
    raise NotImplementedError


def to_channels_last(x: np.ndarray) -> np.ndarray:
    """(B, C, H, W) を (B, H, W, C) に軸を入れ替える（並び順が変わる）。

    例: (64, 1, 28, 28) -> (64, 28, 28, 1)
    """
    raise NotImplementedError


def window_1d(x: np.ndarray, window: int) -> np.ndarray:
    """時系列 (N, C, L) を長さ window の窓に分け、(N, L/window, window × C) に変形する（時系列課題）。

    手順: (N, C, L) -> (N, C, n, window) -> 軸を入れ替えて (N, n, window, C) -> (N, n, window × C)
    例: (N, 2, 256)、window=16 -> (N, 2, 16, 16) -> (N, 16, 32)
    ※ 1窓の中は「時刻ごとに全チャンネルを並べる」順（Phase 13 の patchify1d と同じ並び）。
    """
    raise NotImplementedError


# ---------------------------------------------------------------- Phase 2：自動微分
def grad_of_square(x: float) -> float:
    """y = x² の x における微分を、torch の自動微分（backward）で求めて float で返す。"""
    raise NotImplementedError


def grad_of_sin_square(x: float) -> float:
    """y = sin(x²) の x における微分を、torch の自動微分（backward）で求めて float で返す。"""
    raise NotImplementedError
