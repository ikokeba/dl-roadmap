"""【解答】Phase 19：Flow Matching / Rectified Flow

データ x0 とノイズ ε を直線で結び、その上を進む速度 v = ε − x0 を回帰する。
DDPM のような係数表（β・ᾱ）が要らないので、コードが大幅に短くなる。
"""

import torch
import torch.nn.functional as F


def interpolate(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x_t = (1 − t)·x0 + t·ε。t (B,) を x0 の次元数に合わせて (B, 1, 1, …) にする。"""
    tt = t.view(-1, *([1] * (x0.dim() - 1)))
    return (1 - tt) * x0 + tt * eps


def flow_loss(model, x0: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
    """‖v_θ(x_t, 1000t) − (ε − x0)‖²。t を渡さなければ U(0, 1) から引く（logit-normal を渡してもよい）。"""
    if t is None:
        t = torch.rand(x0.shape[0], device=x0.device)
    eps = torch.randn_like(x0)
    return F.mse_loss(model(interpolate(x0, eps, t), t * 1000), eps - x0)


@torch.no_grad()
def euler_sample(model, shape, steps: int = 20, device="cpu", x_T: torch.Tensor | None = None) -> torch.Tensor:
    """t = 1（ノイズ）から 0（データ）へ、x ← x − Δt·v で進む。"""
    x = torch.randn(shape, device=device) if x_T is None else x_T.to(device)
    ts = torch.linspace(1, 0, steps + 1, device=device)
    for t, t_next in zip(ts[:-1], ts[1:]):
        v = model(x, torch.full((shape[0],), t.item() * 1000, device=device)).float()
        x = x - (t - t_next) * v
    return x
