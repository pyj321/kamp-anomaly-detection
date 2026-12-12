"""보고서용 그림을 지금 기본값(D-017, 정상 로트만 정규화)으로 다시 그린다.

    python scripts/make_figures.py      (= make figures)

기존 세 그림(reports/figures/*.png, stress_test.png 제외)은 첫 커밋 당시
오토인코더 기본값(정규화: 학습 구간 전체) 기준으로 그려진 채 남아 있었다.
fit_models()를 한 번 돌려 지금 기본값으로 다시 뽑는다.

산출물: reports/figures/training_curve.png, test_score_trace.png, error_analysis_ae.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kamp_ad.config import REPORTS_DIR, ROOT, load_config  # noqa: E402

import run_experiment as R  # noqa: E402


def _setup_matplotlib():
    import matplotlib

    matplotlib.rcParams["font.family"] = "AppleGothic"
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["axes.formatter.use_mathtext"] = False
    # 로그 축 눈금(10^-1 등)은 mathtext로 그려지는데, 기본 fontset이 한글 폰트를
    # 따라가면서 마이너스 글리프가 깨진다. 눈금은 아래 _plain_log_yaxis()로 일반
    # 숫자로 바꾸지만, 남는 mathtext가 있어도 깨지지 않게 fontset을 고정해 둔다.
    matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
    import matplotlib.pyplot as plt

    return plt


def _plain_log_yaxis(ax, ticks: list[float]) -> None:
    """로그 y축 눈금을 10^-1 같은 지수 표기 대신 일반 숫자(0.1, 1, 10)로 보여준다."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

    labels = [f"{t:g}" for t in ticks]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(labels))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_training_curve(bundle: dict, out_path: Path) -> None:
    plt = _setup_matplotlib()
    hist = bundle["ae_history"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(hist["train_loss"], label="학습 손실", color="#2a78d6")
    ax.plot(hist["val_loss"], label="홀드아웃 손실", color="#eb6834")
    ax.axvline(hist["best_epoch"], color="gray", linestyle="--", linewidth=1, label=f"best={hist['best_epoch']}")
    ax.set_yscale("log")
    _plain_log_yaxis(ax, [0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0])
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (로그 스케일)")
    ax.set_title("오토인코더 학습 곡선 (정규화: 정상 로트만, D-017)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_test_score_trace(bundle: dict, out_path: Path) -> None:
    plt = _setup_matplotlib()
    s_te_all = bundle["score_all"](bundle["X_te"])
    s_te_lot, y_te_lot, t_te_lot, k_te_lot = R.aggregate_to_lot(
        s_te_all["ae"], bundle["y_te"], bundle["t_te"], bundle["k_te"]
    )
    th = bundle["thresholds"]["ae"]
    order = np.argsort(t_te_lot)
    scores, labels = s_te_lot[order], y_te_lot[order]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(scores))
    colors = np.where(labels == 1, "#d03b3b", "#0ca30c")
    ax.scatter(x, np.clip(scores, 1e-3, None), c=colors, s=14)
    ax.axhline(th, color="gray", linestyle="--", linewidth=1, label=f"임계값={th:.3f}")
    ax.set_yscale("log")
    _plain_log_yaxis(ax, [0.01, 0.1, 1, 10, 100])
    ax.set_xlabel("시험 구간 로트 (시간순)")
    ax.set_ylabel("오토인코더 복원오차 (로그 스케일)")
    ax.set_title("시험 구간 점수 분포 — 정상(초록) vs 이상(빨강)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_error_analysis(bundle: dict, cfg: dict, out_path: Path) -> None:
    plt = _setup_matplotlib()
    ds = cfg["dataset"]
    cols = bundle["cols"]
    temp_idx = cols.index("temp")

    s_te_all = bundle["score_all"](bundle["X_te"])
    th_ae, th_if = bundle["thresholds"]["ae"], bundle["thresholds"]["iforest"]
    s_ae_lot, y_lot, _, k_lot = R.aggregate_to_lot(s_te_all["ae"], bundle["y_te"], bundle["t_te"], bundle["k_te"])
    s_if_lot, _, _, _ = R.aggregate_to_lot(s_te_all["iforest"], bundle["y_te"], bundle["t_te"], bundle["k_te"])

    fp_ae = {k_lot[i] for i in range(len(k_lot)) if y_lot[i] == 0 and s_ae_lot[i] >= th_ae}
    fp_if = {k_lot[i] for i in range(len(k_lot)) if y_lot[i] == 0 and s_if_lot[i] >= th_if}
    common_fp = sorted(fp_ae & fp_if)
    if not common_fp:
        print("공통 오탐 로트가 없어 error_analysis_ae.png를 그릴 수 없습니다.")
        return
    fp_date, fp_proc = common_fp[0]

    test_df = bundle["test_df"]
    day_rows = test_df[test_df[ds["group_cols"][0]] == fp_date]

    def curve(proc: int) -> np.ndarray:
        g = day_rows[day_rows[ds["group_cols"][1]] == proc].sort_values(ds["time_col"])
        return g[cols[temp_idx]].to_numpy(dtype=float)

    fp_curve = curve(fp_proc)
    normal_proc = None
    for cand in (fp_proc - 1, fp_proc + 1):
        g = day_rows[day_rows[ds["group_cols"][1]] == cand]
        if len(g) and (g[ds["label_col"]] == ds["normal_label"]).all():
            normal_proc = cand
            break
    normal_curve = curve(normal_proc) if normal_proc is not None else None

    anomaly_rows = test_df[test_df[ds["label_col"]] != ds["normal_label"]]
    anomaly_rows = anomaly_rows[anomaly_rows[ds["group_cols"][0]] != fp_date]
    anomaly_curve = None
    if len(anomaly_rows):
        a_date, a_proc = anomaly_rows.iloc[0][ds["group_cols"][0]], int(anomaly_rows.iloc[0][ds["group_cols"][1]])
        g = test_df[(test_df[ds["group_cols"][0]] == a_date) & (test_df[ds["group_cols"][1]] == a_proc)]
        anomaly_curve = g.sort_values(ds["time_col"])[cols[temp_idx]].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    t = np.arange(len(fp_curve)) * 5
    if normal_curve is not None:
        ax.plot(t, normal_curve, color="#0ca30c", label=f"정상 (로트{normal_proc}, 같은 날)")
    ax.plot(t, fp_curve, color="#c98100", label=f"오탐 — IsolationForest·AE 공통 (로트{fp_proc}, {fp_date})")
    if anomaly_curve is not None:
        ax.plot(np.arange(len(anomaly_curve)) * 5, anomaly_curve, color="#d03b3b",
                label=f"진짜 이상 (로트{a_proc}, {a_date})")
    ax.set_xlabel("경과 시간(초)")
    ax.set_ylabel("온도(℃)")
    ax.set_title("오류 분석 — 공통 오탐 로트의 온도 곡선 비교")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"공통 오탐 로트: {common_fp}")


def main() -> None:
    cfg = load_config()
    print("실제 데이터로 4개 모델 학습 중 (그림용, 지금 기본값)...")
    bundle = R.fit_models(cfg)

    out_dir = REPORTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_training_curve(bundle, out_dir / "training_curve.png")
    print(f"저장: {(out_dir / 'training_curve.png').relative_to(ROOT)}")

    plot_test_score_trace(bundle, out_dir / "test_score_trace.png")
    print(f"저장: {(out_dir / 'test_score_trace.png').relative_to(ROOT)}")

    plot_error_analysis(bundle, cfg, out_dir / "error_analysis_ae.png")
    print(f"저장: {(out_dir / 'error_analysis_ae.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
