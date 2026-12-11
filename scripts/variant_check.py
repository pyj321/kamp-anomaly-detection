"""오토인코더 변형 실험 두 가지 — 결론이 바뀔 수 있는지 확인한다 (D-014).

    python scripts/variant_check.py      (= make variant-check)

a) normal_only_scaler: 정규화 평균·표준편차를 학습 구간 "정상 로트만"으로 계산
   (기본은 학습 구간 전체 — 이상 로트도 섞여 들어가 표준편차가 커져 있었다)
b) max_reduction: 로트 점수를 복원오차 "평균" 대신 "윈도 안 가장 큰 지점의 오차"로 계산
   (순간 튐이 평균에 묻히는지 확인)

세 가지(기본/변형a/변형b)를 모두 실제 데이터로 평가하고, 스트레스 테스트 핵심 유형(②순간
튐, ⑥약한 이상)만 다시 돌려 요약한다. 결과는 results/variant_check.csv에 남긴다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kamp_ad import evaluate  # noqa: E402
from kamp_ad.config import RESULTS_DIR, ROOT, load_config  # noqa: E402

import run_experiment as R  # noqa: E402
import stress_test as ST  # noqa: E402

VARIANTS = [
    ("baseline", dict(normal_only_scaler=False, ae_reduction="mean")),
    ("a_normal_only_scaler", dict(normal_only_scaler=True, ae_reduction="mean")),
    ("b_max_reduction", dict(normal_only_scaler=False, ae_reduction="max")),
]


def main() -> None:
    cfg = load_config()
    ds, exp = cfg["dataset"], cfg["experiment"]
    rows = []
    stress_rows = []

    for name, kwargs in VARIANTS:
        print(f"\n=== {name} 학습 중 ===")
        b = R.fit_models(cfg, **kwargs)
        s_te_all = b["score_all"](b["X_te"])
        for m in R.MODELS:
            metrics = evaluate.compute_metrics(b["y_te"], s_te_all[m], b["thresholds"][m])
            rows.append({"variant": name, "model": m, **{k: metrics[k] for k in
                         ("precision", "recall", "f1", "pr_auc", "n_pred_anomaly", "n_true_anomaly")}})

        # 스트레스 핵심 유형만: ②순간 튐(4지점×10℃, 가장 심한 것), ⑥약한 이상(전체)
        cols = b["cols"]
        train_normal = ST.get_lot_curves(b["train_df"], ds, cols, label_filter=0)
        train_anomaly = ST.get_lot_curves(b["train_df"], ds, cols, label_filter=1)
        diff_profile = {c: ST.mean_profile(train_anomaly, c) - ST.mean_profile(train_normal, c) for c in cols}
        test_normal = ST.get_lot_curves(b["test_df"], ds, cols, label_filter=0)
        specs = [s for s in ST.build_injections(diff_profile) if s[0] in ("2_spike_temp", "6_weak_profile")]
        for type_key, size_label, fn in specs:
            detected = {m: [] for m in R.MODELS}
            for lot in test_normal:
                scores = ST.score_curves(fn(lot["curves"]), cols, b)
                for m in R.MODELS:
                    detected[m].append((scores is not None) and (scores[m] >= b["thresholds"][m]))
            for m in R.MODELS:
                rate = sum(detected[m]) / len(detected[m])
                stress_rows.append({"variant": name, "type": type_key, "size": size_label, "model": m, "탐지율": rate})

    metrics_df = pd.DataFrame(rows)
    stress_df = pd.DataFrame(stress_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(RESULTS_DIR / "variant_check_metrics.csv", index=False, encoding="utf-8-sig")
    stress_df.to_csv(RESULTS_DIR / "variant_check_stress.csv", index=False, encoding="utf-8-sig")

    print("\n=== 실제 데이터 시험 지표 (변형별 나란히) ===")
    pivot = metrics_df.pivot(index="model", columns="variant", values="f1")[
        ["baseline", "a_normal_only_scaler", "b_max_reduction"]
    ]
    print(pivot.round(3).to_string())
    print("\n(정밀도·재현율·PR-AUC 등 전체는 results/variant_check_metrics.csv)")

    print("\n=== ②순간 튐(4지점×+10℃, 가장 쉬운 조건)·⑥약한 이상(α=0.05) 탐지율 ===")
    for type_key, size_label in [("2_spike_temp", "4지점×+10°C"), ("6_weak_profile", "α=0.05")]:
        sub = stress_df[(stress_df["type"] == type_key) & (stress_df["size"] == size_label)]
        p = sub.pivot(index="model", columns="variant", values="탐지율")[
            ["baseline", "a_normal_only_scaler", "b_max_reduction"]
        ]
        print(f"\n[{type_key} / {size_label}]")
        print(p.round(3).to_string())

    print(f"\n저장: {(RESULTS_DIR / 'variant_check_metrics.csv').relative_to(ROOT)}, "
          f"{(RESULTS_DIR / 'variant_check_stress.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
