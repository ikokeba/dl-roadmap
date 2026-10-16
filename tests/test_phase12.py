"""Phase 12：U-Net × MNIST の生成品質（FID）

ノートブックで 10,000 枚の FID を測り、次のように記録してから実行する。
    from src.utils import save_metric
    save_metric("phase12_fid", fid)
"""

import pytest

from src.utils import load_metrics


@pytest.mark.slow
def test_fid_mnist():
    metrics = load_metrics()
    if "phase12_fid" not in metrics:
        pytest.skip("outputs/metrics.json に phase12_fid がありません（FID を測って save_metric で記録）")
    assert metrics["phase12_fid"] <= 20
