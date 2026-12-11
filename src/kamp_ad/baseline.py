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

    model.score_samples(X)는 클수록 정상이다.
    """
    return -model.score_samples(X)


def rule_scores(X: np.ndarray, feature_index: int = 0, direction: float = 1.0) -> np.ndarray:
    """규칙 기준선: 로트(윈도) 안 한 센서 채널의 평균값을 이상 점수로 쓴다.

    X: (로트 수, window, 센서 수). feature_index로 어떤 센서를 쓸지 고른다.
    direction=1.0이면 평균이 클수록 이상(예: 온도), -1.0이면 평균이 작을수록 이상(예: 전류)
    — 두 경우 다 "점수가 클수록 이상"이라는 전체 규칙을 지키도록 부호를 맞춘다.
    "모델 없이 센서 하나의 평균만 봐도 이상이 잡히는가"를 확인하는 비교 대상이다.
    """
    return direction * X[:, :, feature_index].mean(axis=1)
