"""stress.py 완료 기준 — 전부 순수 함수"""
import numpy as np
import pytest

from kamp_ad.stress import flatten_slope, level_shift, missing_tail, pct_shift, spike, stuck_tail, weak_profile


def test_level_shift():
    c = np.array([1.0, 2.0, 3.0])
    assert level_shift(c, 5.0).tolist() == [6.0, 7.0, 8.0]


def test_spike_only_at_indices_and_does_not_mutate_input():
    c = np.zeros(5)
    out = spike(c, [1, 3], 10.0)
    assert out.tolist() == [0.0, 10.0, 0.0, 10.0, 0.0]
    assert c.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_pct_shift():
    c = np.array([10.0, 20.0])
    assert pct_shift(c, 0.1).tolist() == pytest.approx([11.0, 22.0])
    assert pct_shift(c, -0.1).tolist() == pytest.approx([9.0, 18.0])


def test_flatten_slope_fully_flat_keeps_mean():
    c = np.array([0.0, 1.0, 2.0, 3.0, 4.0])  # 기울기 1인 직선
    out = flatten_slope(c, keep_frac=0.0)
    assert out == pytest.approx(np.full(5, c.mean()))


def test_flatten_slope_identity_at_keep_frac_one():
    c = np.array([5.0, 3.0, 1.0, -1.0])
    assert flatten_slope(c, keep_frac=1.0) == pytest.approx(c)


def test_stuck_tail():
    c = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stuck_tail(c, 2).tolist() == [1.0, 2.0, 3.0, 3.0, 3.0]
    assert stuck_tail(c, 0).tolist() == c.tolist()


def test_missing_tail():
    c = np.array([1.0, 2.0, 3.0])
    out = missing_tail(c, 1)
    assert out[:2].tolist() == [1.0, 2.0]
    assert np.isnan(out[-1])


def test_weak_profile_adds_scaled_diff():
    c = np.array([10.0, 10.0])
    diff = np.array([2.0, 4.0])
    assert weak_profile(c, diff, 0.5).tolist() == [11.0, 12.0]
