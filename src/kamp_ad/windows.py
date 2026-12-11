"""시계열 → 윈도 배열. 완료 기준: tests/test_windows.py"""
from __future__ import annotations

import numpy as np


def make_windows(
    values: np.ndarray, window: int, stride: int, labels: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """values(시점 수 × 센서 수)를 길이 window, 간격 stride로 잘라 쌓는다.

    반환
    - X: (윈도 수, window, 센서 수)
    - y: labels가 있으면 (윈도 수,) — 윈도 안에 0이 아닌 라벨이 하나라도 있으면 1, 없으면 0
         labels가 None이면 None
    규칙
    - i번째 윈도는 values[i*stride : i*stride + window]
    - 끝에 window보다 짧게 남는 부분은 버린다 → 윈도 수 = (n - window) // stride + 1
    - n < window면 빈 배열 (0, window, 센서 수)
    """
    n, n_features = values.shape
    n_windows = max(0, (n - window) // stride + 1)

    X = np.stack([values[i * stride : i * stride + window] for i in range(n_windows)]) if n_windows else np.zeros(
        (0, window, n_features)
    )

    y = None
    if labels is not None:
        y = np.array(
            [int((labels[i * stride : i * stride + window] != 0).any()) for i in range(n_windows)], dtype=int
        )
    return X, y
