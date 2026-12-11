"""evaluate.py 완료 기준 (reconstruction_errors는 test_train.py에서)"""
import numpy as np
import pytest

from kamp_ad.evaluate import choose_threshold, compute_metrics, is_judgable, separation_margin, separation_ratio


def test_metrics_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.8])
    m = compute_metrics(y, s, threshold=0.5)
    for key in ("precision", "recall", "f1", "pr_auc", "roc_auc", "n_pred_anomaly"):
        assert key in m
    assert m["f1"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["n_pred_anomaly"] == 2


def test_quantile_threshold_matches_numpy():
    s = np.linspace(0, 1, 101)
    assert choose_threshold(s, method="quantile", q=0.95) == pytest.approx(np.quantile(s, 0.95))


def test_f1_threshold_uses_validation_labels():
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    y = np.array([0, 0, 0, 1, 1])
    th = choose_threshold(s, method="f1", val_labels=y)
    assert 0.3 < th <= 0.7  # 점수 >= 임계값이면 이상


def test_separation_ratio_well_separated():
    y = np.array([0, 0, 1, 1])
    s = np.array([1.0, 2.0, 10.0, 20.0])
    assert separation_ratio(y, s) == pytest.approx(5.0)  # 10(이상 최솟값) / 2(정상 최댓값)


def test_separation_ratio_below_one_when_overlapping():
    y = np.array([0, 0, 1, 1])
    s = np.array([1.0, 15.0, 10.0, 20.0])
    assert separation_ratio(y, s) < 1.0


def test_separation_margin_is_standardized_gap():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.0, 1.0, 2.0, 10.0, 12.0])  # 정상 std=pytest.approx(0.8165)
    margin = separation_margin(y, s)
    assert margin == pytest.approx((10.0 - 2.0) / np.std([0.0, 1.0, 2.0]))


def test_separation_margin_negative_when_overlapping():
    y = np.array([0, 0, 1, 1])
    s = np.array([1.0, 15.0, 10.0, 20.0])
    assert separation_margin(y, s) < 0


def test_is_judgable_true_without_missing():
    assert is_judgable(np.array([[1.0, 2.0], [3.0, 4.0]])) is True


def test_is_judgable_false_with_any_missing():
    arr = np.array([[1.0, 2.0], [np.nan, 4.0]])
    assert is_judgable(arr) is False
