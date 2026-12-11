"""train.py, evaluate.reconstruction_errors 완료 기준 (작은 사인파로 빠르게)"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from kamp_ad.dataset import WindowDataset  # noqa: E402
from kamp_ad.evaluate import reconstruction_errors  # noqa: E402
from kamp_ad.model import DenseAutoencoder  # noqa: E402
from kamp_ad.train import train_autoencoder  # noqa: E402
from kamp_ad.windows import make_windows  # noqa: E402


def _sine_windows():
    t = np.linspace(0, 40 * np.pi, 4000)
    series = np.stack([np.sin(t), np.cos(t)], axis=1)
    X, _ = make_windows(series, window=20, stride=5)
    return X


def test_training_reduces_loss_and_returns_history():
    torch.manual_seed(0)
    X = _sine_windows()
    train_loader = DataLoader(WindowDataset(X[:-50]), batch_size=32, shuffle=True)
    val_loader = DataLoader(WindowDataset(X[-50:]), batch_size=32)
    model = DenseAutoencoder(window=20, n_features=2, hidden=64, latent=8)
    hist = train_autoencoder(model, train_loader, val_loader, epochs=15, lr=1e-3, patience=20, device="cpu")
    assert len(hist["train_loss"]) == len(hist["val_loss"]) > 0
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert 0 <= hist["best_epoch"] < len(hist["val_loss"])


def test_anomaly_has_larger_reconstruction_error():
    torch.manual_seed(0)
    X = _sine_windows()
    model = DenseAutoencoder(window=20, n_features=2, hidden=64, latent=8)
    loader = DataLoader(WindowDataset(X), batch_size=32, shuffle=True)
    train_autoencoder(model, loader, DataLoader(WindowDataset(X[-50:]), batch_size=32), epochs=20, lr=1e-3,
                      patience=20, device="cpu")
    weird = X[:5].copy()
    weird[:, 10:, :] += 3.0  # 윈도 후반에 계단 이상
    errors = reconstruction_errors(model, DataLoader(WindowDataset(np.concatenate([X[:5], weird])), batch_size=10))
    assert errors.shape == (10,)
    assert errors[5:].mean() > errors[:5].mean()


def test_reconstruction_errors_max_reduction_catches_single_point_spike():
    torch.manual_seed(0)
    X = _sine_windows()
    model = DenseAutoencoder(window=20, n_features=2, hidden=64, latent=8)
    loader = DataLoader(WindowDataset(X), batch_size=32, shuffle=True)
    train_autoencoder(model, loader, DataLoader(WindowDataset(X[-50:]), batch_size=32), epochs=20, lr=1e-3,
                      patience=20, device="cpu")
    spiked = X[:5].copy()
    spiked[:, 10, :] += 5.0  # 윈도 안 딱 한 지점만 튐 — 평균엔 거의 안 보이지만 max엔 뚜렷해야 함
    loader_mixed = DataLoader(WindowDataset(np.concatenate([X[:5], spiked])), batch_size=10)
    mean_errors = reconstruction_errors(model, loader_mixed, reduction="mean")
    max_errors = reconstruction_errors(model, loader_mixed, reduction="max")
    mean_gap = mean_errors[5:].mean() - mean_errors[:5].mean()
    max_gap = max_errors[5:].mean() - max_errors[:5].mean()
    assert max_gap > mean_gap  # 한 지점 튐은 max 집계가 평균 집계보다 더 뚜렷하게 잡아야 한다
