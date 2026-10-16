"""Phase 16：Latent Diffusion の潜在のスケーリング

ノートブックで全学習データの潜在を計算し、次の形で保存してから実行する。
    torch.save({"latents": z, "scale": scale}, CKPT_DIR / "phase16_latents.pt")
    （z: (N, 4, 8, 8) のスケーリング前の潜在、scale: 掛ける係数 = 1 / z.std()）
"""

import pytest
import torch

from src.paths import CKPT_DIR


@pytest.mark.slow
def test_scaled_latent_std():
    path = CKPT_DIR / "phase16_latents.pt"
    if not path.exists():
        pytest.skip(f"{path.name} がありません（潜在を計算して保存してから実行）")
    d = torch.load(path)
    std = (d["latents"] * d["scale"]).std().item()
    assert 0.8 <= std <= 1.2
