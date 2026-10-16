"""【解答】Phase 3：MLP と学習ループ"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class MLP(nn.Module):
    """in_dim -> hidden -> hidden -> out_dim。最後は活性化なし（logits を返す）。"""

    def __init__(self, in_dim: int = 2, hidden: int = 32, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),          # Softmax はかけない（CrossEntropyLoss の中で計算される）
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, in_dim) -> (B, out_dim)
        return self.net(x)


def train_classifier(model: nn.Module, loader: DataLoader, epochs: int = 100, lr: float = 1e-3,
                     device: str = "cpu") -> list[float]:
    """Adam ＋ CrossEntropyLoss で学習し、エポックごとの平均 Loss を返す。"""
    model.to(device).train()                     # Dropout・BatchNorm を学習用の動きにする
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)          # 1. 順伝播 → 2. 損失
            opt.zero_grad()                      # 3. 前のステップの勾配を消す（消さないと足し算される）
            loss.backward()                      # 4. 逆伝播で勾配を計算
            opt.step()                           # 5. パラメータを更新
            total += loss.item() * len(x)
            n += len(x)
        history.append(total / n)
    return history


@torch.no_grad()                                 # 評価では勾配を計算しない（速く・メモリが少ない）
def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    device = next(model.parameters()).device
    pred = model(X.to(device)).argmax(dim=1).cpu()   # 一番大きい logit のクラスが予測
    return (pred == y).float().mean().item()
