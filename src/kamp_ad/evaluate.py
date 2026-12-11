"""점수·임계값·지표. 완료 기준: tests/test_evaluate.py

규칙: 점수가 클수록 이상. 점수 >= 임계값이면 이상으로 판정.
"""
from __future__ import annotations

import numpy as np
import torch


def reconstruction_errors(model, loader, device: str = "cpu", reduction: str = "mean") -> np.ndarray:
    """윈도별 복원 오차 = 이상 점수. 모양: (윈도 수,)

    - model.eval(), torch.no_grad()
    - 배치가 (x, y)면 x만 쓴다
    - reduction="mean"(기본): ((x-복원)**2)를 window·센서 축으로 평균 — 순간적인 튐은 평균에 묻힐 수 있다
    - reduction="max": 윈도 안에서 오차가 가장 큰 한 지점(센서×시점)만 본다 — 순간 튐 탐지 실험용(D-01x)
    """
    if reduction not in ("mean", "max"):
        raise ValueError(f"알 수 없는 reduction: {reduction}")
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            x = x.to(device)
            recon = model(x)
            sq_err = (x - recon) ** 2
            if reduction == "mean":
                agg = sq_err.mean(dim=tuple(range(1, x.dim())))
            else:
                agg = sq_err.reshape(sq_err.shape[0], -1).max(dim=1).values
            errors.append(agg.cpu().numpy())
    return np.concatenate(errors)


def choose_threshold(
    val_scores: np.ndarray, method: str = "quantile", q: float = 0.99, val_labels: np.ndarray | None = None
) -> float:
    """검증 구간에서 임계값을 정한다. 시험 구간 점수를 넣지 않는다.

    - "quantile": val_scores의 q 분위수 (호출하는 쪽이 정상 윈도 점수만 넘긴다)
    - "f1": val_labels로 F1이 가장 높아지는 임계값 (후보: val_scores의 고유값)
    """
    if method == "quantile":
        return float(np.quantile(val_scores, q))

    if method == "f1":
        from sklearn.metrics import f1_score

        candidates = np.unique(val_scores)
        best_threshold, best_f1 = float(candidates[0]), -1.0
        for th in candidates:
            pred = (val_scores >= th).astype(int)
            f1 = f1_score(val_labels, pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_threshold = f1, float(th)
        return best_threshold

    raise ValueError(f"알 수 없는 method: {method}")


def is_judgable(raw: np.ndarray) -> bool:
    """로트의 원본 센서 배열에 결측(NaN)이 있으면 판정 불가로 본다.

    점수가 NaN이면 `score >= threshold` 비교가 조용히 False(=정상 처리)로 빠져버린다.
    그 사고를 막기 위해, 점수를 매기기 전에 입력 자체를 먼저 이 함수로 걸러낸다.
    """
    return not np.isnan(raw).any()


def separation_ratio(y_true: np.ndarray, scores: np.ndarray) -> float:
    """시험 구간 최근접 분리 배수 = 가장 낮은 이상 점수 / 가장 높은 정상 점수.

    평균끼리 비교하는 "몇 배 차이" 대신, 두 분포가 실제로 겹치는지 보는 지표다.
    1보다 작으면 정상 중 최댓값이 이상 중 최솟값보다 커서 두 분포가 겹친다는 뜻이다.
    """
    normal_max = float(scores[y_true == 0].max())
    anomaly_min = float(scores[y_true == 1].min())
    return anomaly_min / normal_max


def separation_margin(y_true: np.ndarray, scores: np.ndarray) -> float:
    """분리 여유 = (이상 최솟값 − 정상 최댓값) ÷ 정상 점수 표준편차.

    separation_ratio(배수)는 점수가 0을 가로지르면(음수 포함) 의미가 깨지고,
    점수 스케일이 모델마다 달라 서로 비교하기도 어렵다. 이 지표는 "정상 점수가
    흩어진 폭" 단위로 표준화해서, 모델 간에 직접 비교할 수 있게 한다.
    음수면 두 분포가 겹친다(정상 최댓값이 이상 최솟값보다 큼).
    """
    normal = scores[y_true == 0]
    normal_max = float(normal.max())
    anomaly_min = float(scores[y_true == 1].min())
    normal_std = float(normal.std())
    return (anomaly_min - normal_max) / normal_std


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """반환 키: precision, recall, f1, pr_auc, roc_auc, threshold, n_windows, n_true_anomaly, n_pred_anomaly

    - pr_auc: sklearn.metrics.average_precision_score(y_true, scores)
    - roc_auc: 이상과 정상이 둘 다 있을 때만 계산, 아니면 None
    - precision·recall·f1: (scores >= threshold)로 판정한 결과. zero_division=0
    """
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    pred = (scores >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true)) > 1

    return {
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_both_classes else None,
        "threshold": float(threshold),
        "n_windows": int(len(y_true)),
        "n_true_anomaly": int(np.sum(y_true)),
        "n_pred_anomaly": int(np.sum(pred)),
    }
