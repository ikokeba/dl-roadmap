"""Phase 3：MLP と学習ループ（src/mlp.py）"""

import torch
from sklearn.datasets import make_moons
from torch.utils.data import DataLoader, TensorDataset

from src.mlp import MLP, accuracy, train_classifier


def test_mlp_output_shape():
    assert MLP()(torch.randn(8, 2)).shape == (8, 2)


def test_make_moons_accuracy():
    X, y = make_moons(n_samples=2000, noise=0.2, random_state=0)
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    X_tr, y_tr, X_te, y_te = X[:1600], y[:1600], X[1600:], y[1600:]
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    model = MLP()
    losses = train_classifier(model, loader, epochs=100, lr=1e-3)
    assert len(losses) == 100
    assert losses[-1] < losses[0]                          # Loss が下がっている
    assert accuracy(model, X_te, y_te) >= 0.95
