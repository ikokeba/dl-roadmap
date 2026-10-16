"""Phase 19：Flow Matching / Rectified Flow。

`uv run pytest tests/test_phase19.py -v` を通します。

約束:
    t は連続値 [0, 1]。t = 0 がデータ x0、t = 1 がノイズ ε。
    補間 x_t = (1 − t) · x0 + t · ε、目標の速度 v = ε − x0
    model(x, t × 1000) が速度を返す（× 1000 することで Phase 7 の sinusoidal 埋め込みをそのまま使える）
"""

import torch
import torch.nn.functional as F


def interpolate(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x_t = (1 − t) · x0 + t · ε。t は (B,) で、x0 の次元に合わせてブロードキャストする。"""
    raise NotImplementedError


def flow_loss(model, x0: torch.Tensor) -> torch.Tensor:
    """t ~ U(0, 1)、ε ~ N(0, I) を引き、‖v_θ(x_t, t × 1000) − (ε − x0)‖² の平均を返す。"""
    raise NotImplementedError


@torch.no_grad()
def euler_sample(model, shape, steps: int = 20, device="cpu", x_T: torch.Tensor | None = None) -> torch.Tensor:
    """t = 1（ノイズ）から t = 0（データ）へ Euler 法で steps 回進める。

    ts = torch.linspace(1, 0, steps + 1)
    x ← x − (t − t_next) · v_θ(x, t × 1000)   （model に渡す時刻は (B,) のテンソル）
    x_T を渡さなければ torch.randn(shape) から始める。
    """
    raise NotImplementedError
