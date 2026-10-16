"""Phase 5：LSTM（src/lstm.py）

slow テストは学習済みの checkpoints/phase05_lstm.pt を使う。
"""

import pytest
import torch

from src.lstm import SineLSTM, make_sine_dataset
from src.paths import CKPT_DIR


def test_dataset_shape():
    X, y = make_sine_dataset(10, seq_len=50)
    assert X.shape == (10, 50, 1) and y.shape == (10, 1)


def test_output_shape():
    assert SineLSTM()(torch.randn(4, 50, 1)).shape == (4, 1)


def test_uses_batch_first():
    model = SineLSTM()
    lstms = [m for m in model.modules() if isinstance(m, torch.nn.LSTM)]
    assert lstms and all(m.batch_first for m in lstms), "nn.LSTM は batch_first=True で作る"


@pytest.mark.slow
def test_future_mse():
    ckpt = CKPT_DIR / "phase05_lstm.pt"
    if not ckpt.exists():
        pytest.skip(f"{ckpt.name} がありません（ノートブックで学習・保存してから実行）")
    model = SineLSTM()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    X, y = make_sine_dataset(1000, seq_len=50, seed=123)   # 学習に使っていないデータ
    with torch.no_grad():
        mse = torch.nn.functional.mse_loss(model(X), y).item()
    assert mse < 0.01
