"""【解答】Phase 5：LSTM による系列予測。

`uv run pytest tests/test_phase05.py -v` を通します。
学習したら torch.save(model.state_dict(), CKPT_DIR / "phase05_lstm.pt") で保存します。
"""

import numpy as np
import torch
import torch.nn as nn


def make_sine_dataset(n: int, seq_len: int = 50, noise: float = 0.05, seed: int = 0):
    """周期・振幅・位相をランダムに変えたサイン波から、(過去 seq_len 点, 次の1点) の組を n 個作る。

    戻り値: X (n, seq_len, 1)、y (n, 1)。どちらも float32 の torch.Tensor。
    周期は 20〜60 ステップ、振幅は 0.5〜1.5。入力にだけ標準偏差 noise の雑音を加える。
    （この関数は完成済み。テストと同じデータを作るので変更しないこと）
    """
    rng = np.random.default_rng(seed)
    period = rng.uniform(20, 60, (n, 1))
    amp = rng.uniform(0.5, 1.5, (n, 1))
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    t = np.arange(seq_len + 1)[None, :]
    wave = amp * np.sin(2 * np.pi * t / period + phase)
    x = wave[:, :seq_len] + noise * rng.standard_normal((n, seq_len))
    y = wave[:, seq_len:]
    return (torch.tensor(x, dtype=torch.float32)[..., None],
            torch.tensor(y, dtype=torch.float32))


class SineLSTM(nn.Module):
    """(B, L, 1) -> (B, 1)。LSTM の最後の時刻の隠れ状態から、次の1点を予測する。"""

    def __init__(self, hidden: int = 64, num_layers: int = 1):
        super().__init__()
        # batch_first=True で入力を (B, L, D) の順にする（既定は (L, B, D) なので注意）
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)              # out: (B, L, hidden) … 各時刻の隠れ状態
        return self.head(out[:, -1])       # 最後の時刻 (B, hidden) -> (B, 1)


class RestorationLSTM(nn.Module):
    """時系列課題：観測信号 (B, L, 2) -> 復元した脈波 (B, L, 1)。各時刻の隠れ状態を1次元に射影する。

    bidirectional=True にすると、未来側の情報も使えるので復元が良くなる（オフライン処理向け）。
    """

    def __init__(self, in_dim: int = 2, hidden: int = 64, num_layers: int = 2, bidirectional: bool = True):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers, batch_first=True, bidirectional=bidirectional)
        self.head = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)              # (B, L, hidden × 方向数)
        return self.head(out)              # (B, L, 1)
