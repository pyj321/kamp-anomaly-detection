"""합성 이상 주입 함수. 전부 순수 함수 — 로트 하나의 원본 단위(섭씨·암페어) 곡선을 받아
변형된 곡선을 돌려준다. 원본은 바꾸지 않는다.

**이 함수들이 만드는 데이터는 합성(synthetic)이다.** 실제 이상 사례가 아니다.
시험 구간 "정상" 로트의 복사본에만 적용하고, 학습·임계값 결정에는 쓰지 않는다
(`scripts/stress_test.py` 참고). 실제 데이터 결과와 섞어서 보고하지 않는다.
"""
from __future__ import annotations

import numpy as np


def level_shift(curve: np.ndarray, delta: float) -> np.ndarray:
    """전체 구간에 delta를 더한다 (예: 온도 레벨 상승)."""
    return curve + delta


def spike(curve: np.ndarray, indices, delta: float) -> np.ndarray:
    """지정한 지점(indices)에만 delta를 더한다 (순간 튐). 원본은 바꾸지 않는다."""
    out = curve.copy()
    out[list(indices)] = out[list(indices)] + delta
    return out


def pct_shift(curve: np.ndarray, pct: float) -> np.ndarray:
    """전체 구간을 원래 값 대비 (1+pct)배 한다 (예: 전류가 평균 대비 ±pct% 이탈)."""
    return curve * (1.0 + pct)


def flatten_slope(curve: np.ndarray, keep_frac: float) -> np.ndarray:
    """평균은 그대로 두고, 선형 추세(기울기) 성분만 keep_frac배로 줄인다.

    keep_frac=1.0이면 원본과 같고, 0.0이면 추세가 완전히 평평해진다(남은 잔차는 그대로 둠).
    """
    t = np.arange(len(curve), dtype=float)
    slope, _ = np.polyfit(t, curve, 1)
    trend = curve.mean() + slope * (t - t.mean())
    residual = curve - trend
    new_trend = curve.mean() + keep_frac * slope * (t - t.mean())
    return new_trend + residual


def stuck_tail(curve: np.ndarray, n: int) -> np.ndarray:
    """마지막 n개 지점을 그 바로 앞 값으로 고착시킨다 (센서가 끝에서 멈춘 것처럼)."""
    out = curve.copy()
    if n > 0:
        out[-n:] = out[-(n + 1)]
    return out


def missing_tail(curve: np.ndarray, n: int) -> np.ndarray:
    """마지막 n개 지점을 결측(NaN)으로 바꾼다."""
    out = curve.astype(float).copy()
    if n > 0:
        out[-n:] = np.nan
    return out


def weak_profile(curve: np.ndarray, diff: np.ndarray, alpha: float) -> np.ndarray:
    """실제 이상의 약한 버전: 정상·이상 평균 프로필의 차이(diff, 시점별)를 alpha배만큼 더한다."""
    return curve + alpha * diff
