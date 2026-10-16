"""第0章：環境の動作確認（uv run pytest tests/test_env.py -v）。

NVIDIA GPU が載っている PC では3件すべて PASSED になれば準備完了。
GPU の無い PC（CPU 構成）では3件とも SKIPPED になる（Phase 1〜10 は CPU で進められる）。
"""

import shutil

import pytest
import torch

# nvidia-smi が無い ＝ NVIDIA ドライバが無い PC は CPU 構成として扱う
HAS_NVIDIA = shutil.which("nvidia-smi") is not None
pytestmark = pytest.mark.skipif(not HAS_NVIDIA, reason="NVIDIA GPU が見つからないため CPU 構成として扱います")


def test_torch_is_cuda_build():
    # '+cpu' なら CPU 版が入っている（pyproject.toml の [tool.uv.sources] を見直す）
    assert torch.version.cuda is not None, f"CPU版です: {torch.__version__}"


def test_gpu_available():
    assert torch.cuda.is_available(), "GPUが見えません（ドライバを確認）"
    print("GPU:", torch.cuda.get_device_name(0))


def test_autograd_on_gpu():
    x = torch.randn(1024, 1024, device="cuda", requires_grad=True)
    (x @ x.T).sum().backward()
    assert x.grad.shape == x.shape
