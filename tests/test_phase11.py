"""Phase 11：U-Net（src/unet.py）"""

import torch

from src.unet import UNet, UNet1d


def test_unet_shape():
    model = UNet(in_ch=1, out_ch=1)
    x, t = torch.randn(8, 1, 32, 32), torch.randint(0, 1000, (8,))
    assert model(x, t).shape == (8, 1, 32, 32)


def test_unet_param_count():
    n = sum(p.numel() for p in UNet(in_ch=1, out_ch=1).parameters())
    print(f"パラメータ数: {n:,}")
    assert 5e5 < n < 5e7, "数百万程度に収まるように"


def test_unet_depends_on_t():
    model = UNet(in_ch=1, out_ch=1).eval()
    x = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        a = model(x, torch.tensor([10, 10]))
        b = model(x, torch.tensor([900, 900]))
    assert not torch.allclose(a, b), "t が違えば出力が変わるはず（時間埋め込みが足されているか確認）"


def test_unet1d_generation_shape():
    model = UNet1d(in_ch=1, out_ch=1)
    assert model(torch.randn(8, 1, 256), torch.randint(0, 1000, (8,))).shape == (8, 1, 256)


def test_unet1d_restoration_shape():
    model = UNet1d(in_ch=3, out_ch=1)   # x_t（1ch）＋ 観測信号（2ch）
    assert model(torch.randn(8, 3, 256), torch.randint(0, 1000, (8,))).shape == (8, 1, 256)
