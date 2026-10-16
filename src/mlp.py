"""Phase 3：MLP と学習ループ。

`uv run pytest tests/test_phase03.py -v` を通します。
テストは make_moons のデータで train_classifier を実行し、テスト精度 0.95 以上を確かめます。
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class MLP(nn.Module):
    """in_dim -> hidden -> hidden -> out_dim の全結合ネットワーク。

    出力は Softmax 前の値（logits）。CrossEntropyLoss には logits をそのまま渡す。
    """

    def __init__(self, in_dim: int = 2, hidden: int = 32, out_dim: int = 2):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, in_dim) -> (B, out_dim)
        raise NotImplementedError


def train_classifier(model: nn.Module, loader: DataLoader, epochs: int = 100, lr: float = 1e-3,
                     device: str = "cpu") -> list[float]:
    """分類モデルを Adam ＋ CrossEntropyLoss で学習し、エポックごとの平均 Loss のリストを返す。

    学習ループ: 順伝播 → 損失 → zero_grad → backward → step。最初に model.train() を呼ぶ。
    """
    raise NotImplementedError


@torch.no_grad()
def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """正解率（0〜1）を返す。最初に model.eval() を呼ぶ。"""
    raise NotImplementedError
