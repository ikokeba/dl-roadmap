"""【解答】Phase 15：VAE

エンコーダは「点」ではなく「分布 N(μ, σ²)」を出す。そこから再パラメータ化で z をサンプルし、デコーダで戻す。
KL 項は各分布を N(0, I) に近づけるので、潜在空間がすき間なく埋まり、格子点をデコードしても意味のある画像になる。
"""

import torch
import torch.nn as nn


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """z = μ + σ·ε。乱数 ε をネットワークの外に出すので、μ と logσ² に勾配が流れる。"""
    std = torch.exp(0.5 * logvar)               # logσ² を出力させると σ > 0 が自動で保証される
    return mu + std * torch.randn_like(std)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(N(μ, σ²) || N(0, 1)) = ½ Σ (μ² + σ² − logσ² − 1)。バッチ以外の軸を足して (B,) を返す。"""
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).flatten(1).sum(dim=1)


class VAE(nn.Module):
    """可視化用：MNIST を2次元に圧縮する全結合 VAE。出力は Sigmoid で [0, 1]。"""

    def __init__(self, latent_dim: int = 2, hidden: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 2 * latent_dim))          # μ と logσ² をまとめて出す
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 784), nn.Sigmoid())

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=-1)
        return mu, logvar

    def decode(self, z):
        return self.decoder(z).view(-1, 1, 28, 28)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(reparameterize(mu, logvar)), mu, logvar


class ConvVAE(nn.Module):
    """(B, 3, 32, 32) -> 潜在 (B, 4, 8, 8)。空間構造を残すので、潜在の上で DiT が使える。"""

    def __init__(self, in_ch: int = 3, latent_ch: int = 4, base_ch: int = 64):
        super().__init__()
        c = base_ch
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, 2 * c, 4, stride=2, padding=1), nn.SiLU(),          # 32 -> 16
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * c, 2 * c, 4, stride=2, padding=1), nn.SiLU(),      # 16 -> 8
            nn.Conv2d(2 * c, 2 * latent_ch, 3, padding=1),                   # μ と logσ²
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_ch, 2 * c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(2 * c, 2 * c, 4, stride=2, padding=1), nn.SiLU(),   # 8 -> 16
            nn.Conv2d(2 * c, c, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(c, c, 4, stride=2, padding=1), nn.SiLU(),           # 16 -> 32
            nn.Conv2d(c, in_ch, 3, padding=1),                                     # 画素値は [−1, 1] のまま
        )

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return mu, logvar.clamp(-30, 20)                 # exp の桁あふれを防ぐ

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(reparameterize(mu, logvar)), mu, logvar


class ConvVAE1d(nn.Module):
    """時系列課題：脈波 (B, 1, 256) -> 潜在 (B, 4, 32)（値の数は半分）。"""

    def __init__(self, in_ch: int = 1, latent_ch: int = 4, base_ch: int = 32):
        super().__init__()
        c = base_ch
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, c, 5, padding=2), nn.SiLU(),
            nn.Conv1d(c, c, 4, stride=2, padding=1), nn.SiLU(),              # 256 -> 128
            nn.Conv1d(c, 2 * c, 4, stride=2, padding=1), nn.SiLU(),          # 128 -> 64
            nn.Conv1d(2 * c, 2 * c, 4, stride=2, padding=1), nn.SiLU(),      # 64 -> 32
            nn.Conv1d(2 * c, 2 * latent_ch, 3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(latent_ch, 2 * c, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose1d(2 * c, 2 * c, 4, stride=2, padding=1), nn.SiLU(),   # 32 -> 64
            nn.ConvTranspose1d(2 * c, c, 4, stride=2, padding=1), nn.SiLU(),       # 64 -> 128
            nn.ConvTranspose1d(c, c, 4, stride=2, padding=1), nn.SiLU(),           # 128 -> 256
            nn.Conv1d(c, in_ch, 5, padding=2),
        )

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return mu, logvar.clamp(-30, 20)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(reparameterize(mu, logvar)), mu, logvar
