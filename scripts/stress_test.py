"""합성 이상 스트레스 테스트 — "규칙은 못 잡는데 모델은 잡는 이상이 있는가"를 확인한다.

    python scripts/stress_test.py       (= make stress)

실제 데이터로 4개 모델(rule_temp, rule_current, iforest, ae)을 한 번 학습한 뒤(run_experiment.fit_models),
시험 구간 **정상** 로트의 복사본에 합성 이상(kamp_ad.stress)을 주입해 유형×크기별 탐지율을 비교한다.

원칙:
- 주입은 시험 구간 정상 로트에만 한다. 학습·임계값 결정에는 합성 데이터를 쓰지 않는다.
- 임계값은 fit_models()가 실제 데이터(검증 정상 점수 quantile)로 이미 정한 값을 그대로 쓴다.
- 합성 데이터 결과는 실제 데이터 결과와 분리해서 보고한다(results/stress_test.csv).

산출물: results/stress_test.csv(유형×크기×모델 탐지율), reports/figures/stress_test.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kamp_ad import quality, split, stress  # noqa: E402
from kamp_ad.config import REPORTS_DIR, RESULTS_DIR, ROOT, load_config  # noqa: E402

import run_experiment as R  # noqa: E402

MODELS = ["rule_temp", "rule_current", "iforest", "ae"]
TEMP, CUR = "temp", "current"


def get_lot_curves(df: pd.DataFrame, ds: dict, cols: list[str], label_filter: int | None = None):
    """로트별 원본 단위 곡선을 뽑는다. 반환: [{"key":..., "curves": {col: (window,) array}, "label": 0/1}, ...]"""
    group_cols, time_col, label_col = ds["group_cols"], ds["time_col"], ds.get("label_col")
    out = []
    for key, g in df.sort_values(time_col).groupby(group_cols, sort=False):
        label = int((g[label_col] != ds["normal_label"]).any()) if label_col else 0
        if label_filter is not None and label != label_filter:
            continue
        out.append({"key": key, "curves": {c: g[c].to_numpy(dtype=float) for c in cols}, "label": label})
    return out


def mean_profile(lots: list[dict], col: str) -> np.ndarray:
    return np.mean([lot["curves"][col] for lot in lots], axis=0)


def score_curves(curves: dict[str, np.ndarray], cols: list[str], bundle: dict):
    """주입된 로트 하나를 점수 매긴다. NaN이 남아있으면(결측 주입, cleaning 전) None을 돌려준다."""
    arr = np.stack([curves[c] for c in cols], axis=1)  # (window, n_features)
    if np.isnan(arr).any():
        return None
    scaled = split.apply_scaler(arr, bundle["mean"], bundle["std"])
    X = scaled[None, :, :]
    scores = bundle["score_all"](X)
    return {m: float(scores[m][0]) for m in MODELS}


def build_injections(diff_profile: dict[str, np.ndarray]):
    """(유형, 크기, 주입함수) 목록. 각 유형 안에서는 '약한 것 → 심한 것' 순서로 둔다(50% 교차점 탐색용)."""
    specs: list[tuple[str, str, callable]] = []

    for d in [1, 2, 5, 10]:
        specs.append(("1_level_temp", f"+{d}°C", lambda c, d=d: {**c, TEMP: stress.level_shift(c[TEMP], d)}))

    spike_points = {1: [18], 2: [12, 24], 4: [4, 13, 22, 31]}
    for n, idxs in spike_points.items():
        for d in [5, 10]:
            specs.append((
                "2_spike_temp", f"{n}지점×+{d}°C",
                lambda c, idxs=idxs, d=d: {**c, TEMP: stress.spike(c[TEMP], idxs, d)},
            ))

    for pct in [0.05, 0.10, 0.20]:
        specs.append((
            "3a_current_drop", f"-{int(pct * 100)}%",
            lambda c, pct=pct: {**c, CUR: stress.pct_shift(c[CUR], -pct)},
        ))
    for pct in [0.05, 0.10, 0.20]:
        specs.append((
            "3b_current_rise", f"+{int(pct * 100)}%",
            lambda c, pct=pct: {**c, CUR: stress.pct_shift(c[CUR], pct)},
        ))

    for keep in [0.75, 0.5, 0.25, 0.0]:
        specs.append((
            "4_flatten_temp", f"기울기 {int(keep * 100)}%만 유지",
            lambda c, keep=keep: {**c, TEMP: stress.flatten_slope(c[TEMP], keep)},
        ))

    for n in [3, 6, 12]:
        specs.append((
            "5a_stuck", f"마지막 {n}개 고착",
            lambda c, n=n: {**c, TEMP: stress.stuck_tail(c[TEMP], n), CUR: stress.stuck_tail(c[CUR], n)},
        ))
    for n in [3, 6, 12]:
        specs.append((
            "5b_missing", f"마지막 {n}개 결측",
            lambda c, n=n: {**c, TEMP: stress.missing_tail(c[TEMP], n), CUR: stress.missing_tail(c[CUR], n)},
        ))

    for a in [0.005, 0.01, 0.02, 0.03, 0.05, 0.1]:
        specs.append((
            "6_weak_profile", f"α={a}",
            lambda c, a=a: {
                TEMP: stress.weak_profile(c[TEMP], diff_profile[TEMP], a),
                CUR: stress.weak_profile(c[CUR], diff_profile[CUR], a),
            },
        ))
    return specs


def lot_stuck_min_run(train_normal_lots: list[dict], cols: list[str]) -> int:
    """로트(36행) 단위 고착 기준을 다시 정한다: 학습 구간 '정상' 로트에서 실제 관측된
    최장 연속 동일값 길이보다 한 걸음 위로 잡는다.

    quality.yaml의 stuck_min_run(30)은 하루 전체(1,548행) 스캔용 전역 기준이라, 로트 하나(36행)
    안의 고착을 보는 데는 너무 높다(D-013).
    """
    longest = 0
    for lot in train_normal_lots:
        for c in cols:
            longest = max(longest, quality.longest_constant_run(pd.Series(lot["curves"][c])))
    return longest + 1


def run_quality_and_cleaning_check(normal_lots: list[dict], stuck_min_run: int) -> pd.DataFrame:
    """⑤ 전용: (보정한 로트 단위 기준으로) quality.py가 고착/결측을 잡는지, cleaning 전/후 점수 변화."""
    rows = []
    for kind, n in [("stuck", 3), ("stuck", 6), ("stuck", 12), ("missing", 3), ("missing", 6), ("missing", 12)]:
        run_lengths, null_rates = [], []
        for lot in normal_lots:
            if kind == "stuck":
                c = stress.stuck_tail(lot["curves"][TEMP], n)
                run_lengths.append(quality.longest_constant_run(pd.Series(c)))
            else:
                c = stress.missing_tail(lot["curves"][TEMP], n)
                null_rates.append(pd.Series(c).isna().mean())
        if kind == "stuck":
            longest = float(np.mean(run_lengths))
            flagged = longest >= stuck_min_run
            rows.append({"kind": kind, "n": n, "longest_run_평균": longest,
                         "로트_단위_stuck_min_run": stuck_min_run, "quality_py_플래그": flagged})
        else:
            null_rate = float(np.mean(null_rates))
            flagged = null_rate > 0.05  # quality.flags()의 결측 기준(전역 기준 그대로 적용, n/36 기준 충분히 민감)
            rows.append({"kind": kind, "n": n, "null_rate_평균": round(null_rate, 4),
                         "결측_플래그_기준(5%)": 0.05, "quality_py_플래그": flagged})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    ds, exp = cfg["dataset"], cfg["experiment"]
    print("실제 데이터로 4개 모델 학습 중 (rule_temp, rule_current, iforest, ae)...")
    bundle = R.fit_models(cfg)
    cols = bundle["cols"]

    # 1) 진단에 필요한 재료: 학습 구간 정상/이상 평균 프로필 차이, 시험 구간 정상 로트
    train_normal = get_lot_curves(bundle["train_df"], ds, cols, label_filter=0)
    train_anomaly = get_lot_curves(bundle["train_df"], ds, cols, label_filter=1)
    diff_profile = {c: mean_profile(train_anomaly, c) - mean_profile(train_normal, c) for c in cols}
    test_normal = get_lot_curves(bundle["test_df"], ds, cols, label_filter=0)
    print(f"학습 구간 정상 {len(train_normal)}개 · 이상 {len(train_anomaly)}개 로트로 평균 프로필 차이 계산")
    print(f"시험 구간 정상 로트 {len(test_normal)}개에 합성 이상 주입")

    # 2) 원본(손대지 않은 시험 정상 로트) 오탐률 — 비교 기준
    baseline_rows = []
    for lot in test_normal:
        scores = score_curves(lot["curves"], cols, bundle)
        for m in MODELS:
            baseline_rows.append({"model": m, "detected": scores[m] >= bundle["thresholds"][m]})
    baseline = pd.DataFrame(baseline_rows).groupby("model")["detected"].mean().rename("오탐률(원본)")
    print("\n=== 원본(변형 없음) 오탐률 ===")
    print(baseline.to_string())

    # 3) 유형×크기×모델 탐지율
    specs = build_injections(diff_profile)
    rows = []
    for type_key, size_label, fn in specs:
        for lot in test_normal:
            modified = fn(lot["curves"])
            scores = score_curves(modified, cols, bundle)
            for m in MODELS:
                detected = (scores is not None) and (scores[m] >= bundle["thresholds"][m])
                rows.append({"type": type_key, "size": size_label, "model": m, "detected": bool(detected)})
    result = pd.DataFrame(rows)
    summary = result.groupby(["type", "size", "model"], sort=False)["detected"].mean().rename("탐지율").reset_index()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "stress_test.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {(RESULTS_DIR / 'stress_test.csv').relative_to(ROOT)}")

    # 4) 유형별 "탐지율이 처음 50%를 넘는 크기" (유형 안에서는 정의 순서 = 약한 것→심한 것)
    print("\n=== 유형별 탐지율 50% 돌파 크기 ===")
    crossing_rows = []
    for type_key in dict.fromkeys(s[0] for s in specs):  # 순서 보존 unique
        sizes_in_order = [s[1] for s in specs if s[0] == type_key]
        row = {"type": type_key}
        for m in MODELS:
            crossed = None
            for size_label in sizes_in_order:
                rate = summary[(summary["type"] == type_key) & (summary["size"] == size_label)
                                & (summary["model"] == m)]["탐지율"]
                if len(rate) and rate.iloc[0] > 0.5:
                    crossed = size_label
                    break
            row[m] = crossed if crossed is not None else "못 넘음"
        crossing_rows.append(row)
    crossing = pd.DataFrame(crossing_rows)
    print(crossing.to_string(index=False))
    crossing.to_csv(RESULTS_DIR / "stress_test_crossing.csv", index=False, encoding="utf-8-sig")

    # 5) ⑤ 전용 — 보정한 로트 단위 고착 기준으로 quality.py가 잡는지, cleaning 전/후 점수
    stuck_min_run = lot_stuck_min_run(train_normal, cols)
    print(f"\n로트 단위 고착 기준 보정: 학습 정상 로트 최장 연속 동일값 {stuck_min_run - 1} → 기준 {stuck_min_run}으로 설정(D-013)")
    qc = run_quality_and_cleaning_check(test_normal, stuck_min_run)
    print("\n=== ⑤ 품질 점검이 고착/결측을 잡는가 (보정된 기준) ===")
    print(qc.to_string(index=False))

    print("\n=== ⑤b 결측: cleaning 전(=판정 불가) vs 후(채운 뒤 탐지율) ===")
    for n in [3, 6, 12]:
        before_judgable = all(
            score_curves({**lot["curves"], TEMP: stress.missing_tail(lot["curves"][TEMP], n),
                          CUR: stress.missing_tail(lot["curves"][CUR], n)}, cols, bundle) is None
            for lot in test_normal
        )
        after_rows = []
        for lot in test_normal:
            modified = {TEMP: stress.missing_tail(lot["curves"][TEMP], n), CUR: stress.missing_tail(lot["curves"][CUR], n)}
            cleaned = {c: pd.Series(modified[c]).ffill().bfill().to_numpy() for c in cols}
            scores = score_curves(cleaned, cols, bundle)
            for m in MODELS:
                after_rows.append({"model": m, "detected": scores[m] >= bundle["thresholds"][m]})
        after = pd.DataFrame(after_rows).groupby("model")["detected"].mean()
        print(f"n={n:2d}: cleaning 전 = 전부 판정 불가(확인: {before_judgable}) / 후 = "
              + " ".join(f"{m}={after[m]:.2f}" for m in MODELS))

    # 6) 그림 — ①②④⑥(약한 이상)의 탐지율 곡선
    _make_figure(summary)
    print(f"\n그림 저장: reports/figures/stress_test.png")


def _make_figure(summary: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.rcParams["font.family"] = "AppleGothic"
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt

    plot_types = [
        ("1_level_temp", "① 온도 레벨 상승"),
        ("4_flatten_temp", "④ 기울기 평탄화"),
        ("6_weak_profile", "⑥ 실제 이상의 약한 버전"),
    ]
    colors = {"rule_temp": "#4a90a4", "rule_current": "#6aa84f", "iforest": "#d9822b", "ae": "#c0392b"}

    fig, axes = plt.subplots(1, len(plot_types), figsize=(13, 4))
    for ax, (type_key, title) in zip(axes, plot_types):
        sub = summary[summary["type"] == type_key]
        sizes = list(dict.fromkeys(sub["size"]))
        x = range(len(sizes))
        for m in MODELS:
            rates = [sub[(sub["size"] == s) & (sub["model"] == m)]["탐지율"].iloc[0] for s in sizes]
            ax.plot(x, rates, marker="o", label=m, color=colors[m])
        ax.axhline(0.5, color="k", ls=":", lw=1)
        ax.set_xticks(list(x))
        ax.set_xticklabels(sizes, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("탐지율")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("합성 이상 스트레스 테스트 — 유형별 탐지율", fontsize=12)
    fig.tight_layout()
    REPORTS_DIR.joinpath("figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS_DIR / "figures" / "stress_test.png", dpi=150)


if __name__ == "__main__":
    main()
