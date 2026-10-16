"""Phase 19：Flow Matching（src/flow.py）"""

import torch

from src.flow import euler_sample, flow_loss, interpolate


def test_interpolation_endpoints():
    x0, eps = torch.randn(4, 1, 8, 8), torch.randn(4, 1, 8, 8)
    assert torch.allclose(interpolate(x0, eps, torch.zeros(4)), x0)
    assert torch.allclose(interpolate(x0, eps, torch.ones(4)), eps)
    mid = interpolate(x0, eps, torch.full((4,), 0.5))
    assert torch.allclose(mid, (x0 + eps) / 2)


def test_flow_loss_is_scalar():
    loss = flow_loss(lambda x, t: torch.zeros_like(x), torch.randn(16, 2))
    assert loss.dim() == 0 and loss.item() > 0


def test_euler_with_ideal_velocity_recovers_x0():
    x0 = torch.tensor([[2.0, -0.5]])

    def ideal(x, t1000):                    # x_t = (1 − t)x0 + tε なら ε − x0 = (x_t − x0) / t
        t = (t1000 / 1000).view(-1, 1)
        return (x - x0) / t

    for steps in (1, 10):
        out = euler_sample(ideal, (1, 2), steps=steps)
        assert torch.allclose(out, x0, atol=1e-4)


def test_hand_calculation_one_step():
    # 手計算：x0 = 2、ε = −1、真の速度 −3。Euler 1 ステップで x0 に戻る
    x0, eps = torch.tensor([[2.0]]), torch.tensor([[-1.0]])
    out = euler_sample(lambda x, t: eps - x0, (1, 1), steps=1, x_T=eps)
    assert torch.allclose(out, x0)
