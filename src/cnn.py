"""Phase 4：CNN（MNIST 分類）と、時系列課題の 1D CNN（rppg_v1 のノイズの種類の分類＝判定器）。

`uv run pytest tests/test_phase04.py -v` を通します。
学習したら重みを保存します（slow テストがこのファイルを読みます）。

    torch.save(model.state_dict(), CKPT_DIR / "phase04_cnn.pt")          # MNIST の CNN
    torch.save(judge.state_dict(), CKPT_DIR / "rppg_judge.pt")           # 時系列の判定器
"""

import torch
import torch.nn as nn


class MNISTCNN(nn.Module):
    """(B, 1, 28, 28) -> (B, 10) の logits を返す2層CNN。

    slow テストは `MNISTCNN()`（引数なし）で作ったモデルに保存済みの重みを読み込むので、
    既定の引数のまま学習・保存すること。
    """

    def __init__(self):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 1, 28, 28) -> (B, 10)
        raise NotImplementedError


class RPPGClassifier1d(nn.Module):
    """時系列課題：観測信号 (B, in_ch, 256) からノイズの種類 (B, num_classes) の logits を返す 1D CNN。

    Conv1d → ReLU → MaxPool1d を数段重ね、AdaptiveAvgPool1d(1) → Linear で分類する。
    """

    def __init__(self, in_ch: int = 2, num_classes: int = 3):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, in_ch, L) -> (B, num_classes)
        raise NotImplementedError
