"""model.py 완료 기준"""
import pytest

torch = pytest.importorskip("torch")

from kamp_ad.model import DenseAutoencoder  # noqa: E402


def test_autoencoder_keeps_shape():
    model = DenseAutoencoder(window=10, n_features=3, hidden=32, latent=4)
    x = torch.randn(8, 10, 3)
    assert model(x).shape == x.shape


def test_gradients_flow():
    model = DenseAutoencoder(window=10, n_features=3, hidden=32, latent=4)
    x = torch.randn(8, 10, 3)
    loss = torch.nn.functional.mse_loss(model(x), x)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
