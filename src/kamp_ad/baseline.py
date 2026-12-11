"""기준 모델: IsolationForest. 완료 기준: tests/test_baseline.py

오토인코더가 "의미 있게 나은지" 판단하려면 비교 대상이 필요하다. 가장 단순하고 빠른 비교 대상.
"""
from __future__ import annotations

import numpy as np


def flatten_windows(X: np.ndarray) -> np.ndarray:
    """(윈도 수, window, 센서 수) → (윈도 수, window × 센서 수)"""
    n_windows = X.shape[0]
    return X.reshape(n_windows, -1)


def fit_isolation_forest(X_train: np.ndarray, seed: int = 42, **kwargs):
    """정상 학습 윈도(평탄화된 2차원)로 sklearn.ensemble.IsolationForest를 학습해 돌려준다."""
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(random_state=seed, **kwargs)
    model.fit(X_train)
    return model


def isolation_forest_scores(model, X: np.ndarray) -> np.ndarray:
    """이상 점수. **클수록 이상**이 되게 방향을 맞춘다 (오토인코더 복원 오차와 같은 방향).

    힌트: model.score_samples(X)는 클수록 정상이다.
    """
    return -model.score_samples(X)
