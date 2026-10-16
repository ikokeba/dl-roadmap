"""【解答】拡散モデルのアルゴリズム（Phase 9・10・17・18）

記号: β_t（各ステップで足すノイズの量）、α_t = 1 − β_t、ᾱ_t = α_1 α_2 … α_t（累積）。
t は 0〜T−1 の long。sched は {"betas", "alphas", "alpha_bars"} の辞書（各 (T,)）。
"""

import math

import torch
import torch.nn.functional as F


def _schedule_from_betas(betas: torch.Tensor) -> dict:
    betas = betas.float()
    alphas = 1.0 - betas
    return {"betas": betas, "alphas": alphas, "alpha_bars": torch.cumprod(alphas, dim=0)}


# ================================================================ Phase 9：順方向プロセス
def make_linear_schedule(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> dict:
    """β を等間隔に増やす（DDPM の原論文の設定）。cumprod は float64 で計算して誤差を抑える。"""
    return _schedule_from_betas(torch.linspace(beta_start, beta_end, T, dtype=torch.float64))


def extract(a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    """a (T,) から t (B,) の位置を取り出し、(B, 1, 1, …) にしてバッチの各サンプルに掛けられる形にする。"""
    out = a.to(t.device)[t]                                   # (B,)
    return out.view(-1, *([1] * (len(x_shape) - 1)))          # (B, 1, 1, 1) など


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, sched: dict) -> torch.Tensor:
    """x_t = √ᾱ_t·x0 + √(1−ᾱ_t)·ε（再パラメータ化トリックと同じ形）。

    1ステップずつノイズを足す代わりに、閉形式で任意の t に一気に飛べる。
    """
    ab = extract(sched["alpha_bars"], t, x0.shape)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


# ================================================================ Phase 10：逆方向プロセス
def diffusion_loss(model, x0: torch.Tensor, sched: dict) -> torch.Tensor:
    """ランダムな t でノイズを足し、足したノイズ ε を当てさせる MSE。"""
    T = len(sched["betas"])
    t = torch.randint(0, T, (x0.shape[0],), device=x0.device)
    eps = torch.randn_like(x0)
    return F.mse_loss(model(q_sample(x0, t, eps, sched), t), eps)


@torch.no_grad()
def p_sample_loop(model, shape, sched: dict, device="cpu", return_trajectory: bool = False):
    """DDPM のサンプリング。t = T−1 から 0 まで1ステップずつノイズを取り除く。

    x_{t−1} = 1/√α_t · (x_t − β_t/√(1−ᾱ_t) · ε_θ) + σ_t z、σ_t² = β_t
    """
    T = len(sched["betas"])
    x = torch.randn(shape, device=device)                     # 純粋なノイズ x_T から始める
    traj = [x.cpu()] if return_trajectory else None
    for i in reversed(range(T)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        beta = extract(sched["betas"], t, shape)
        alpha = extract(sched["alphas"], t, shape)
        ab = extract(sched["alpha_bars"], t, shape)
        eps = model(x, t).float()
        x = (x - beta / (1 - ab).sqrt() * eps) / alpha.sqrt() # 予測したノイズを差し引いて平均を求める
        if i > 0:                                             # 最後（t=0 → x0）はノイズを足さない
            x = x + beta.sqrt() * torch.randn_like(x)
        if return_trajectory:
            traj.append(x.cpu())
    return (x, traj) if return_trajectory else x


# ================================================================ Phase 17：CFG と DDIM
def cfg_combine(eps_uncond: torch.Tensor, eps_cond: torch.Tensor, w: float) -> torch.Tensor:
    """ε̃ = ε_uncond + w(ε_cond − ε_uncond)。w > 1 で「条件の方向」へ外挿する。"""
    return eps_uncond + w * (eps_cond - eps_uncond)


@torch.no_grad()
def ddim_sample(model, shape, sched: dict, steps: int = 50, device="cpu", x_T: torch.Tensor | None = None):
    """DDIM（η = 0）。各ステップで x̂0 を推定し、次の時刻 s の「ノイズの乗り方」で付け直す。

    確率的なノイズを足さないので決定論的になり、ステップを大きく飛ばしても破綻しにくい。
    学習（ε の MSE）は q(x_t|x0) にしか依存しないので、DDPM で学習したモデルをそのまま使える。
    """
    T = len(sched["betas"])
    ab_all = sched["alpha_bars"].to(device)
    x = torch.randn(shape, device=device) if x_T is None else x_T.to(device)
    ts = torch.linspace(T - 1, 0, steps).long()               # 降順のステップ列
    for i, ti in enumerate(ts):
        t = torch.full((shape[0],), int(ti), device=device, dtype=torch.long)
        ab_t = ab_all[ti]
        ab_s = ab_all[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)  # 最後は ᾱ = 1
        eps = model(x, t).float()
        x0_hat = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
        x = ab_s.sqrt() * x0_hat + (1 - ab_s).sqrt() * eps
    return x


# ================================================================ Phase 18：cosine と v-prediction
def make_cosine_schedule(T: int = 1000, s: float = 0.008, max_beta: float = 0.999) -> dict:
    """ᾱ_t = f(t)/f(0)、f(t) = cos²((t/T + s)/(1 + s)·π/2)。ᾱ が緩やかに下がるので情報が壊れにくい。"""
    f = lambda t: torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    steps = torch.arange(T + 1, dtype=torch.float64)
    ab = f(steps) / f(torch.tensor(0.0, dtype=torch.float64))
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=max_beta)        # t = T 付近で β → 1 になるのを防ぐ
    return _schedule_from_betas(betas)


def v_target(x0, eps, t, sched):
    """v = √ᾱ·ε − √(1−ᾱ)·x0。t が大きくても小さくも、予測対象の大きさがほぼ一定になる。"""
    ab = extract(sched["alpha_bars"], t, x0.shape)
    return ab.sqrt() * eps - (1 - ab).sqrt() * x0


def x0_from_v(xt, v, t, sched):
    """x̂0 = √ᾱ·x_t − √(1−ᾱ)·v（ᾱ + (1−ᾱ) = 1 を使うと導ける）"""
    ab = extract(sched["alpha_bars"], t, xt.shape)
    return ab.sqrt() * xt - (1 - ab).sqrt() * v


def eps_from_v(xt, v, t, sched):
    """ε̂ = √(1−ᾱ)·x_t + √ᾱ·v"""
    ab = extract(sched["alpha_bars"], t, xt.shape)
    return (1 - ab).sqrt() * xt + ab.sqrt() * v
