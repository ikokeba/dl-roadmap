"""Phase 4：CNN（src/cnn.py）

slow テストは学習済みの checkpoints/phase04_cnn.pt を使う。学習後に
`uv run pytest tests/test_phase04.py -v` で確認する。
"""

import pytest
import torch

from src.cnn import MNISTCNN, RPPGClassifier1d
from src.paths import CKPT_DIR, DATA_DIR


def test_output_shape():
    assert MNISTCNN()(torch.randn(2, 1, 28, 28)).shape == (2, 10)


def test_rppg_classifier_shape():
    assert RPPGClassifier1d()(torch.randn(4, 2, 256)).shape == (4, 3)


@pytest.mark.slow
def test_mnist_accuracy():
    ckpt = CKPT_DIR / "phase04_cnn.pt"
    if not ckpt.exists():
        pytest.skip(f"{ckpt.name} がありません（ノートブックで学習・保存してから実行）")
    from torchvision import datasets, transforms
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MNISTCNN().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    test = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transforms.ToTensor())
    loader = torch.utils.data.DataLoader(test, batch_size=1000)
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    assert correct / len(test) >= 0.95
