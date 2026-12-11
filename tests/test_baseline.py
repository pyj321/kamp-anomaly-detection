"""baseline.py 완료 기준"""
import numpy as np

from kamp_ad.baseline import fit_isolation_forest, flatten_windows, isolation_forest_scores, rule_scores


def test_flatten_windows_shape():
    assert flatten_windows(np.zeros((7, 10, 3))).shape == (7, 30)


def test_outlier_scores_higher():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, size=(300, 4))
    outlier = np.full((1, 4), 8.0)
    model = fit_isolation_forest(normal, seed=0)
    scores = isolation_forest_scores(model, np.vstack([normal[:5], outlier]))
    assert scores[-1] > scores[:5].max()  # 클수록 이상


def test_rule_scores_averages_chosen_feature():
    # (로트 2개, window 2, 센서 2개) — feature_index=0인 채널의 평균을 점수로 쓴다
    X = np.array([[[1.0, 100.0], [3.0, 200.0]], [[5.0, 0.0], [5.0, 0.0]]])
    scores = rule_scores(X, feature_index=0)
    assert scores.tolist() == [2.0, 5.0]


def test_rule_scores_picks_feature_by_index():
    X = np.array([[[0.0, 10.0], [0.0, 20.0]]])
    assert rule_scores(X, feature_index=1)[0] == 15.0


def test_rule_scores_direction_flips_sign():
    X = np.array([[[2.0], [4.0]]])  # 평균 3.0
    assert rule_scores(X, feature_index=0, direction=1.0)[0] == 3.0
    assert rule_scores(X, feature_index=0, direction=-1.0)[0] == -3.0
