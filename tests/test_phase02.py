"""Phase 2：自動微分（src/basics.py）"""

import math

import pytest

from src.basics import grad_of_sin_square, grad_of_square


def test_grad_of_square():
    assert grad_of_square(3.0) == pytest.approx(6.0)
    assert grad_of_square(-1.5) == pytest.approx(-3.0)


@pytest.mark.parametrize("x", [0.0, 1.0, 1.5, -2.0])
def test_grad_of_sin_square(x):
    assert grad_of_sin_square(x) == pytest.approx(2 * x * math.cos(x * x), abs=1e-5)


def test_hand_calculation():
    # 手計算の答え：x = 1.5 のとき 2x·cos(x²) = 3 × cos(2.25) ≈ −1.885
    assert grad_of_sin_square(1.5) == pytest.approx(-1.885, abs=1e-3)
