"""拡散モデルのアルゴリズム（Phase 9・10・17・18）。

ネットワーク（MLP・U-Net・DiT）に依存しないので、第4章以降はネットワークを差し替えるだけで使い回します。

関数の約束（以降の Phase もこの形で統一）:
    sched = make_linear_schedule(T)  -> {"betas", "alphas", "alpha_bars"}（各 Shape (T,)）
    t は (B,) の long で 0〜T−1（インデックスを 0 始まりで統一する）
    model(x, t) はノイズ ε の予測を返す（x と同じ Shape）

テスト:
    Phase 9・10 : uv run pytest tests/test_phase09_10.py -v
    Phase 17    : uv run pytest tests/test_phase17.py -v
    Phase 18    : uv run pytest tests/test_phase18.py -v
"""

import torch


# ================================================================ Phase 9：順方向プロセス
def make_linear_schedule(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> dict:
    """線形スケジュール。β_t を beta_start から beta_end まで T 段で増やす。

    戻り値: {"betas": β (T,), "alphas": α = 1 − β (T,), "alpha_bars": ᾱ = cumprod(α) (T,)}
    """
    raise NotImplementedError


def extract(a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    """係数の表 a (T,) から t (B,) の位置を取り出し、(B, 1, 1, ...) に変形してバッチに掛けられる形にする。

    例: a (1000,)、t (8,)、x_shape (8, 1, 32, 32) -> (8, 1, 1, 1)
    ※ a と t のデバイスが違ってもよいように、取り出す前に a を t.device に移す。
    """
    raise NotImplementedError


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, sched: dict) -> torch.Tensor:
    """x_t = √ᾱ_t · x0 + √(1 − ᾱ_t) · noise を1回の計算で作る。"""
    raise NotImplementedError


# ================================================================ Phase 10：逆方向プロセス
def diffusion_loss(model, x0: torch.Tensor, sched: dict) -> torch.Tensor:
    """学習の損失 ‖ε − ε_θ(x_t, t)‖² の平均。t は 0〜T−1 から一様に、ε は標準正規分布から引く。"""
    raise NotImplementedError


@torch.no_grad()
def p_sample_loop(model, shape, sched: dict, device="cpu", return_trajectory: bool = False):
    """純粋なノイズ x_T から t = T−1, …, 0 の順に1ステップずつ戻して生成する（DDPM）。

    1ステップ: x_{t−1} = 1/√α_t · (x_t − β_t / √(1 − ᾱ_t) · ε_θ(x_t, t)) + σ_t z、σ_t² = β_t
    最後のステップ（t = 0）ではノイズ z を足さない。
    model(x, t) の t は (B,) の long テンソルで渡す。

    戻り値: 生成結果 (shape)。return_trajectory=True のときは (生成結果, 途中経過のリスト)
            途中経過は GIF 用で、各ステップの x を CPU に移したもの（間引いてもよい）。
    """
    raise NotImplementedError


# ================================================================ Phase 17：CFG と DDIM
def cfg_combine(eps_uncond: torch.Tensor, eps_cond: torch.Tensor, w: float) -> torch.Tensor:
    """Classifier-Free Guidance の合成: ε̃ = ε_uncond + w · (ε_cond − ε_uncond)

    w = 0 で条件なし予測、w = 1 で条件付き予測と一致する（この定義で統一する）。
    """
    raise NotImplementedError


@torch.no_grad()
def ddim_sample(model, shape, sched: dict, steps: int = 50, device="cpu", x_T: torch.Tensor | None = None):
    """DDIM（η = 0、決定論的）で生成する。

    ステップ列: ts = torch.linspace(T − 1, 0, steps).long()（降順）
    各ステップ（t → 次の s）:
        x̂0 = (x_t − √(1 − ᾱ_t) · ε̃) / √ᾱ_t
        x_s = √ᾱ_s · x̂0 + √(1 − ᾱ_s) · ε̃
    最後のステップ（t = 0 の次）は ᾱ_s = 1 とみなし、x̂0 をそのまま返す。
    x_T を渡さなければ torch.randn(shape) から始める。同じ x_T なら必ず同じ結果になる。
    CFG を使うときは、model の代わりに cfg_combine で合成したノイズを返す関数を渡す。
    """
    raise NotImplementedError


# ================================================================ Phase 18：cosine と v-prediction
def make_cosine_schedule(T: int = 1000, s: float = 0.008, max_beta: float = 0.999) -> dict:
    """cosine スケジュール。ᾱ_t = f(t) / f(0)、f(t) = cos²((t/T + s) / (1 + s) · π/2)。

    β_t = 1 − ᾱ_t / ᾱ_{t−1} を max_beta で頭打ちにし、ᾱ を cumprod(1 − β) で計算し直す。
    戻り値の形は make_linear_schedule と同じ。
    """
    raise NotImplementedError


def v_target(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, sched: dict) -> torch.Tensor:
    """v = √ᾱ_t · ε − √(1 − ᾱ_t) · x0"""
    raise NotImplementedError


def x0_from_v(xt: torch.Tensor, v: torch.Tensor, t: torch.Tensor, sched: dict) -> torch.Tensor:
    """x̂0 = √ᾱ_t · x_t − √(1 − ᾱ_t) · v"""
    raise NotImplementedError


def eps_from_v(xt: torch.Tensor, v: torch.Tensor, t: torch.Tensor, sched: dict) -> torch.Tensor:
    """ε̂ = √(1 − ᾱ_t) · x_t + √ᾱ_t · v"""
    raise NotImplementedError
