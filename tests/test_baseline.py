"""baseline.py 완료 기준"""
import numpy as np

from kamp_ad.baseline import fit_isolation_forest, flatten_windows, isolation_forest_scores


def test_flatten_windows_shape():
    assert flatten_windows(np.zeros((7, 10, 3))).shape == (7, 30)


def test_outlier_scores_higher():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, size=(300, 4))
    outlier = np.full((1, 4), 8.0)
    model = fit_isolation_forest(normal, seed=0)
    scores = isolation_forest_scores(model, np.vstack([normal[:5], outlier]))
    assert scores[-1] > scores[:5].max()  # 클수록 이상
