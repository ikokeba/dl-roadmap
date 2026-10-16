"""Phase 1：配列の変形（src/basics.py）"""

import numpy as np

from src.basics import flat_to_image, to_channels_last, window_1d


def test_flat_to_image():
    x = np.random.default_rng(0).standard_normal((64, 784))
    img = flat_to_image(x, 1, 28, 28)
    assert img.shape == (64, 1, 28, 28)
    assert np.array_equal(img[3, 0, 5], x[3, 5 * 28:6 * 28])   # 行ごとに並んでいる


def test_channels_last_matches_moveaxis():
    x = np.random.default_rng(0).standard_normal((64, 3, 28, 28))
    y = to_channels_last(x)
    assert y.shape == (64, 28, 28, 3)
    assert np.array_equal(y, np.moveaxis(x, 1, -1))


def test_full_pipeline():
    x = np.arange(64 * 784).reshape(64, 784)
    y = to_channels_last(flat_to_image(x, 1, 28, 28))
    assert y.shape == (64, 28, 28, 1)
    assert np.array_equal(y, np.moveaxis(x.reshape(64, 1, 28, 28), 1, -1))


def test_window_1d():
    x = np.random.default_rng(0).standard_normal((5, 2, 256))
    w = window_1d(x, 16)
    assert w.shape == (5, 16, 32)
    # 窓 3 の中の時刻 7 のチャンネル 1 は、元の時刻 3 × 16 + 7 のチャンネル 1
    assert w[0, 3, 7 * 2 + 1] == x[0, 1, 3 * 16 + 7]
