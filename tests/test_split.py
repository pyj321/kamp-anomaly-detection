"""split.py 완료 기준"""
import numpy as np
import pandas as pd
import pytest

from kamp_ad.split import apply_scaler, fit_scaler, time_ordered_split


def _shuffled_frame(n: int = 100) -> pd.DataFrame:
    t = pd.date_range("2024-01-01", periods=n, freq="min")
    df = pd.DataFrame({"t": t, "a": np.arange(n, dtype=float)})
    return df.sample(frac=1, random_state=0)  # 일부러 섞어서 넘긴다


def test_split_is_time_ordered_and_disjoint():
    train, val, test = time_ordered_split(_shuffled_frame(), "t", (0.6, 0.2, 0.2))
    assert len(train) + len(val) + len(test) == 100
    assert train["t"].is_monotonic_increasing
    assert train["t"].max() < val["t"].min()
    assert val["t"].max() < test["t"].min()


def test_split_sizes_follow_ratios():
    train, val, test = time_ordered_split(_shuffled_frame(), "t", (0.6, 0.2, 0.2))
    assert (len(train), len(val), len(test)) == (60, 20, 20)


def test_scaler_uses_train_statistics_only():
    train = np.array([[0.0], [2.0], [4.0]])
    val = np.array([[100.0]])
    mean, std = fit_scaler(train)
    assert mean[0] == pytest.approx(2.0)
    assert apply_scaler(val, mean, std)[0, 0] == pytest.approx((100.0 - 2.0) / std[0])


def test_scaler_handles_constant_column():
    train = np.array([[5.0, 1.0], [5.0, 2.0]])
    mean, std = fit_scaler(train)
    assert np.isfinite(apply_scaler(train, mean, std)).all()
