"""【解答】Phase 4：CNN（MNIST）と 1D CNN（rppg_v1 の判定器）"""

import torch
import torch.nn as nn


class MNISTCNN(nn.Module):
    """2層 CNN。各段の Shape はロードマップの手計算と同じ。

    (B, 1, 28, 28) -Conv(3, pad1)-> (B, 32, 28, 28) -Pool-> (B, 32, 14, 14)
                   -Conv(3)      -> (B, 64, 12, 12) -Pool-> (B, 64, 6, 6) -Flatten-> (B, 2304)
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                        # (B, 64, 6, 6) -> (B, 2304)
            nn.Linear(64 * 6 * 6, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 1, 28, 28) -> (B, 10)
        return self.classifier(self.features(x))


class RPPGClassifier1d(nn.Module):
    """時系列課題：(B, 2, 256) -> (B, 3)。Conv1d を3段重ね、時間方向に平均してから分類する。

    AdaptiveAvgPool1d(1) で長さ方向を1点に潰すので、入力の長さが変わっても動く。
    カーネル 7（32 Hz で約0.2秒）は、脈波の1拍（0.5〜1.2秒）の形をとらえられる長さ。
    """

    def __init__(self, in_ch: int = 2, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),   # 256 -> 128
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),      # 128 -> 64
            nn.Conv1d(64, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),                                                 # (B, 64)
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
