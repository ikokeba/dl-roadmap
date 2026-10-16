"""Phase 18：cosine スケジュールと v-prediction（src/diffusion.py）"""

import torch

from src.diffusion import eps_from_v, make_cosine_schedule, make_linear_schedule, v_target, x0_from_v

T = 1000


def test_cosine_schedule():
    s = make_cosine_schedule(T)
    ab = s["alpha_bars"]
    assert ab.shape == (T,)
    assert torch.all(ab[1:] < ab[:-1])            # 単調減少
    assert ab[0] > 0.99 and ab[-1] < 1e-3
    assert s["betas"].max() <= 0.999 + 1e-6       # β の頭打ち


def test_cosine_keeps_more_signal_midway():
    # cosine は線形より情報の壊れ方が緩やか（t = 250 で ᾱ が大きい）
    assert make_cosine_schedule(T)["alpha_bars"][250] > make_linear_schedule(T)["alpha_bars"][250]


def test_v_roundtrip():
    s = make_cosine_schedule(T)
    x0, eps = torch.randn(8, 2), torch.randn(8, 2)
    t = torch.randint(0, T, (8,))
    ab = s["alpha_bars"][t].view(-1, 1)
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    v = v_target(x0, eps, t, s)
    assert torch.allclose(x0_from_v(xt, v, t, s), x0, atol=1e-4)
    assert torch.allclose(eps_from_v(xt, v, t, s), eps, atol=1e-4)
