"""시간순 분할과 정규화. 완료 기준: tests/test_split.py

원칙 (docs/02_method_notes.md 1·2절)
- 섞지 않는다. 시간순으로 정렬한 뒤 앞에서부터 자른다
- 정규화 통계(평균·표준편차)는 학습 구간에서만 구한다
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_ordered_split(
    df: pd.DataFrame, time_col: str, ratios: tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """time_col 기준으로 정렬한 뒤 train / val / test로 나눈다.

    - 크기: train = int(n * ratios[0]), val = int(n * ratios[1]), test = 나머지
    - 입력 df가 섞여 들어와도 결과는 시간순이어야 한다
    - 힌트: sort_values(..., kind="stable"), reset_index(drop=True), iloc
    """
    ordered = df.sort_values(time_col, kind="stable").reset_index(drop=True)
    n = len(ordered)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train = ordered.iloc[:n_train]
    val = ordered.iloc[n_train : n_train + n_val]
    test = ordered.iloc[n_train + n_val :]
    return train, val, test


def fit_scaler(train_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """학습 구간 값(행=시점, 열=센서)으로 열별 평균·표준편차를 구한다.

    - 표준편차가 0인 열(상수)은 1로 바꿔 0으로 나누지 않게 한다
    - 결측이 있으면 무시하고 계산한다 (np.nanmean, np.nanstd)
    """
    mean = np.nanmean(train_values, axis=0)
    std = np.nanstd(train_values, axis=0)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def apply_scaler(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(values - mean) / std. 검증·시험 구간에도 학습 구간 통계를 그대로 쓴다."""
    return (values - mean) / std
