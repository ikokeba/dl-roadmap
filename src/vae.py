"""Phase 15：VAE（変分オートエンコーダ）。

`uv run pytest tests/test_phase15.py -v` を通します。

損失 = 再構成誤差 + kl_weight × KL。可視化用の VAE（潜在2次元）と、Phase 16 で使う
空間構造を残した畳み込み型 VAE（32×32×3 → 8×8×4）の2つを作ります。
畳み込み型では KL の重みを小さく（1e-3〜1e-4 倍）しないと復元画像がぼやける。
"""

import torch
import torch.nn as nn


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """z = μ + σ ⊙ ε、σ = exp(0.5 · logσ²)、ε ~ N(0, I)。mu・logvar と同じ Shape を返す。"""
    raise NotImplementedError


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """N(μ, σ²) と N(0, I) の KL = ½ Σ_j (μ_j² + σ_j² − log σ_j² − 1)。

    先頭の軸（バッチ）以外をすべて足し合わせ、Shape (B,) で返す。
    例: μ = 1、σ = 1 の1次元なら 0.5。
    """
    raise NotImplementedError


class VAE(nn.Module):
    """可視化用：MNIST (B, 1, 28, 28) を latent_dim 次元に圧縮する全結合 VAE。

    encode(x) -> (mu, logvar) 各 (B, latent_dim)
    decode(z) -> (B, 1, 28, 28)（出力は Sigmoid で 0〜1）
    forward(x) -> (再構成, mu, logvar)
    """

    def __init__(self, latent_dim: int = 2, hidden: int = 512):
        super().__init__()
        raise NotImplementedError

    def encode(self, x):
        raise NotImplementedError

    def decode(self, z):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class ConvVAE(nn.Module):
    """Phase 16 用：画像 (B, in_ch, 32, 32) -> 潜在 (B, latent_ch, 8, 8) の畳み込み VAE。

    encode(x) -> (mu, logvar) 各 (B, latent_ch, 8, 8)
    decode(z) -> (B, in_ch, 32, 32)（画素値は [−1, 1] のまま扱う）
    forward(x) -> (再構成, mu, logvar)
    """

    def __init__(self, in_ch: int = 3, latent_ch: int = 4, base_ch: int = 64):
        super().__init__()
        raise NotImplementedError

    def encode(self, x):
        raise NotImplementedError

    def decode(self, z):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class ConvVAE1d(nn.Module):
    """時系列課題：脈波 (B, 1, 256) -> 潜在 (B, 4, 32) の 1D 畳み込み VAE（Conv1d で 256 → 128 → 64 → 32）。

    encode / decode / forward の約束は ConvVAE と同じ。
    """

    def __init__(self, in_ch: int = 1, latent_ch: int = 4, base_ch: int = 32):
        super().__init__()
        raise NotImplementedError

    def encode(self, x):
        raise NotImplementedError

    def decode(self, z):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError
