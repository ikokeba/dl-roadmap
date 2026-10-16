"""Phase 9・10：拡散の順方向・逆方向（src/diffusion.py）

逆過程は「正解のノイズを返す理想のモデル（oracle）」で検証する。
サンプラーの式が正しければ、学習をしなくても x₀ に戻る。
"""

import torch

from src.diffusion import diffusion_loss, extract, make_linear_schedule, p_sample_loop, q_sample

T = 1000


def test_schedule():
    s = make_linear_schedule(T)
    ab = s["alpha_bars"]
    assert ab.shape == (T,) and s["betas"].shape == (T,) and s["alphas"].shape == (T,)
    assert torch.all(ab[1:] < ab[:-1])
    assert ab[0] > 0.999 and ab[-1] < 1e-3


def test_extract_shape():
    a = torch.linspace(0, 1, T)
    t = torch.tensor([0, 10, 999])
    out = extract(a, t, (3, 1, 32, 32))
    assert out.shape == (3, 1, 1, 1)
    assert torch.allclose(out.flatten(), a[t])


def test_q_sample_statistics():
    s = make_linear_schedule(T)
    x0 = torch.full((20000, 2), 0.5)
    t = torch.full((20000,), 300, dtype=torch.long)
    xt = q_sample(x0, t, torch.randn_like(x0), s)
    ab = s["alpha_bars"][300]
    assert torch.allclose(xt.mean(0), ab.sqrt() * 0.5 * torch.ones(2), atol=0.02)
    assert torch.allclose(xt.var(0), (1 - ab) * torch.ones(2), atol=0.03)


def test_diffusion_loss_is_scalar():
    s = make_linear_schedule(T)
    loss = diffusion_loss(lambda x, t: torch.zeros_like(x), torch.randn(16, 2), s)
    assert loss.dim() == 0
    assert 0.5 < loss.item() < 1.5          # ゼロを返すモデルなら E[ε²] = 1 付近


def test_reverse_with_oracle_recovers_x0():
    s = make_linear_schedule(T)
    ab = s["alpha_bars"]
    x0 = torch.tensor([[0.3, -0.7]])

    def oracle(x, t):  # 正解ノイズを返す理想のモデル
        a = ab[t].view(-1, 1)
        return (x - a.sqrt() * x0) / (1 - a).sqrt()

    out = p_sample_loop(oracle, (1, 2), s)
    assert torch.allclose(out, x0, atol=0.05)


def test_trajectory_for_gif():
    s = make_linear_schedule(50)
    out, traj = p_sample_loop(lambda x, t: torch.zeros_like(x), (4, 2), s, return_trajectory=True)
    assert out.shape == (4, 2)
    assert len(traj) >= 2 and traj[-1].shape == (4, 2)
