"""Phase 17：CFG と DDIM（src/diffusion.py・src/dit.py）"""

import torch

from src.diffusion import cfg_combine, ddim_sample, make_linear_schedule
from src.dit import DiT

T = 1000


def test_cfg_w0_is_unconditional():
    u, c = torch.randn(4, 3), torch.randn(4, 3)
    assert torch.allclose(cfg_combine(u, c, 0.0), u)


def test_cfg_w1_is_conditional():
    u, c = torch.randn(4, 3), torch.randn(4, 3)
    assert torch.allclose(cfg_combine(u, c, 1.0), c)


def test_cfg_hand_calculation():
    # 手計算：条件なし 0.2・条件付き 0.5 のとき、w = 3 で 1.1
    assert torch.allclose(cfg_combine(torch.tensor(0.2), torch.tensor(0.5), 3.0), torch.tensor(1.1))


def test_ddim_is_deterministic():
    s = make_linear_schedule(T)
    model = lambda x, t: 0.1 * x                    # 適当な決定論的モデル
    x_T = torch.randn(2, 2)
    a = ddim_sample(model, (2, 2), s, steps=20, x_T=x_T)
    b = ddim_sample(model, (2, 2), s, steps=20, x_T=x_T.clone())
    assert torch.equal(a, b)


def test_ddim_with_oracle_recovers_x0():
    s = make_linear_schedule(T)
    ab = s["alpha_bars"]
    x0 = torch.tensor([[0.3, -0.7]])

    def oracle(x, t):
        a = ab[t].view(-1, 1)
        return (x - a.sqrt() * x0) / (1 - a).sqrt()

    out = ddim_sample(oracle, (1, 2), s, steps=50)
    assert torch.allclose(out, x0, atol=1e-3)


def test_dit_with_class_condition():
    model = DiT(img_size=8, patch=4, in_ch=1, dim=32, depth=2, num_heads=4, num_classes=10)
    x, t = torch.randn(3, 1, 8, 8), torch.randint(0, 1000, (3,))
    assert model(x, t, torch.tensor([0, 5, 10])).shape == x.shape   # 10 は空クラス
    assert model(x, t).shape == x.shape                              # y=None は空クラス扱い
