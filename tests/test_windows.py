"""windows.py, dataset.py 완료 기준"""
import numpy as np
import pytest

from kamp_ad.windows import make_windows


def test_window_count_and_content():
    values = np.arange(100, dtype=float).reshape(-1, 1)
    X, y = make_windows(values, window=10, stride=5)
    assert X.shape == (19, 10, 1)
    assert y is None
    np.testing.assert_array_equal(X[1, :, 0], np.arange(5, 15))


def test_window_label_is_any_anomaly():
    values = np.zeros((20, 2))
    labels = np.zeros(20, dtype=int)
    labels[12] = 1
    _, y = make_windows(values, window=5, stride=5, labels=labels)
    assert y.tolist() == [0, 0, 1, 0]


def test_too_short_series_gives_empty():
    X, _ = make_windows(np.zeros((3, 2)), window=5, stride=1)
    assert X.shape == (0, 5, 2)


def test_window_dataset_returns_float32():
    torch = pytest.importorskip("torch")
    from kamp_ad.dataset import WindowDataset

    ds = WindowDataset(np.random.rand(4, 5, 2))
    assert len(ds) == 4
    x = ds[0]
    assert x.dtype == torch.float32 and tuple(x.shape) == (5, 2)

    ds_labeled = WindowDataset(np.random.rand(4, 5, 2), np.array([0, 1, 0, 0]))
    x, y = ds_labeled[1]
    assert float(y) == 1.0
