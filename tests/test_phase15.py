"""Phase 15：VAE（src/vae.py）"""

import math

import torch

from src.vae import VAE, ConvVAE, ConvVAE1d, kl_divergence, reparameterize


def test_reparameterize_statistics():
    mu = torch.full((200000,), 1.0)
    logvar = torch.full((200000,), math.log(4.0))    # σ = 2
    z = reparameterize(mu, logvar)
    assert abs(z.mean().item() - 1.0) < 0.02
    assert abs(z.var().item() - 4.0) < 0.05


def test_reparameterize_has_gradient():
    mu, logvar = torch.zeros(4, 2, requires_grad=True), torch.zeros(4, 2, requires_grad=True)
    reparameterize(mu, logvar).sum().backward()
    assert mu.grad is not None and logvar.grad is not None


def test_kl_zero_for_standard_normal():
    kl = kl_divergence(torch.zeros(3, 8), torch.zeros(3, 8))
    assert kl.shape == (3,)
    assert torch.allclose(kl, torch.zeros(3))


def test_kl_hand_calculation():
    # 手計算：μ = 1・σ = 1 なら 0.5、μ = 0・σ = 2 なら ½(4 − ln4 − 1) ≈ 0.807
    assert torch.allclose(kl_divergence(torch.ones(1, 1), torch.zeros(1, 1)), torch.tensor([0.5]))
    kl = kl_divergence(torch.zeros(1, 1), torch.full((1, 1), math.log(4.0)))
    assert abs(kl.item() - 0.5 * (4 - math.log(4) - 1)) < 1e-4


def test_vae_shapes():
    recon, mu, logvar = VAE(latent_dim=2)(torch.rand(4, 1, 28, 28))
    assert recon.shape == (4, 1, 28, 28) and mu.shape == (4, 2) and logvar.shape == (4, 2)


def test_conv_vae_keeps_spatial_structure():
    vae = ConvVAE(in_ch=3, latent_ch=4)
    mu, logvar = vae.encode(torch.randn(2, 3, 32, 32))
    assert mu.shape == (2, 4, 8, 8) and logvar.shape == (2, 4, 8, 8)
    assert vae.decode(mu).shape == (2, 3, 32, 32)


def test_conv_vae1d_shapes():
    vae = ConvVAE1d()
    mu, _ = vae.encode(torch.randn(2, 1, 256))
    assert mu.shape == (2, 4, 32)
    assert vae.decode(mu).shape == (2, 1, 256)
