"""Phase 5：LSTM による系列予測。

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
    """過去の系列 (B, L, 1) から次の1ステップ (B, 1) を予測する。

    nn.LSTM は必ず batch_first=True で作る。最後の時刻の隠れ状態を nn.Linear で1次元にする。
    slow テストは `SineLSTM()`（引数なし）で作ったモデルに保存済みの重みを読み込む。
    """

    def __init__(self, hidden: int = 64, num_layers: int = 1):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, 1) -> (B, 1)
        raise NotImplementedError
