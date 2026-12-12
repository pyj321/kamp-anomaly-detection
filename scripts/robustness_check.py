"""“F1 1.0이 너무 완벽하다”는 지적에 대한 점검을 전부 다시 돌린다 (D-019~D-021).

    python scripts/robustness_check.py      (= make robustness)

보고서 6.4·6.5절과 결과 페이지 첫 화면("분할 4가지 모두 놓친 이상 0건")의 근거다.
다섯 가지를 차례로 확인한다:

  ① 겹침 전수 확인  — 전체 1,419로트에서 정상·이상의 로트 평균이 겹치는지, 온도 규칙이
                     F1=1.0이 되는 임계값 구간은 얼마나 넓은지
  ② 신뢰구간        — 시험 이상 20개로 얻은 재현율·정밀도 20/20의 95% Clopper-Pearson 구간
  ③ 롤링 평가       — 날짜 기준으로 분할을 바꿔가며(3폴드) F1·오탐이 얼마나 흔들리는지
  ④ 임계값 비교     — quantile(q=0.99) vs "검증 정상 최댓값~이상 최솟값 중간점"
  ⑤ 전조 분석       — 이상 블록 시작 직전 정상 로트가 일반 정상 분포에서 벗어나는지

산출물: results/robustness_rolling.csv, results/robustness_threshold.csv,
       results/robustness_precursor.csv

재현성 주의: ③④의 폴드별 오토인코더는 전역 난수 상태에 의존한다. 기본 분할은
fit_models()가 내부에서 시드를 다시 고정하므로 독립적이고, 폴드 묶음은 바로 앞에서
set_seed()를 한 번 호출한 뒤 정의된 순서대로 연달아 학습한다.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kamp_ad import baseline, evaluate, split  # noqa: E402
from kamp_ad.config import READINGS_PARQUET, RESULTS_DIR, ROOT, get_device, load_config, set_seed  # noqa: E402

import run_experiment as R  # noqa: E402

PRECURSOR_OFFSETS = [1, 2, 3]  # 이상 블록 시작 직전 몇 번째 정상 로트까지 볼지


# ---------------------------------------------------------------- ① 겹침 전수 확인
def check_overlap(cfg: dict) -> dict:
    ds = cfg["dataset"]
    df = pd.read_parquet(READINGS_PARQUET)
    lot = (
        df.groupby(ds["group_cols"])
        .agg(temp_mean=("temp", "mean"), current_mean=("current", "mean"),
             label=(ds["label_col"], "max"))
        .reset_index()
    )
    normal, anom = lot[lot.label == 0], lot[lot.label == 1]
    t_norm_max, t_anom_min = float(normal.temp_mean.max()), float(anom.temp_mean.min())
    c_norm_min, c_anom_max = float(normal.current_mean.min()), float(anom.current_mean.max())

    print("\n=== ① 겹침 전수 확인 (전체 로트) ===")
    print(f"로트 수: 전체 {len(lot):,} (정상 {len(normal):,} / 이상 {len(anom):,})")
    print(f"온도 로트평균 — 정상 [{normal.temp_mean.min():.2f}, {t_norm_max:.2f}] "
          f"vs 이상 [{t_anom_min:.2f}, {anom.temp_mean.max():.2f}]  겹침: {t_norm_max >= t_anom_min}")
    print(f"전류 로트평균 — 정상 [{c_norm_min:.2f}, {normal.current_mean.max():.2f}] "
          f"vs 이상 [{anom.current_mean.min():.2f}, {c_anom_max:.2f}]  겹침: {c_norm_min <= c_anom_max}")
    print(f"온도 규칙이 F1=1.0이 되는 임계값 구간: {t_norm_max:.2f}℃ < cutoff <= {t_anom_min:.2f}℃ "
          f"(폭 {t_anom_min - t_norm_max:.2f}℃)")
    return {"temp_gap": t_anom_min - t_norm_max, "temp_norm_max": t_norm_max, "temp_anom_min": t_anom_min}


# ---------------------------------------------------------------- ② 신뢰구간
def clopper_pearson(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """이항 비율의 정확 신뢰구간. 전부 맞힌 경우(x==n)에도 상한이 1로 닫혀 의미가 있다."""
    from scipy.stats import beta

    lower = float(beta.ppf(alpha / 2, x, n - x + 1)) if x > 0 else 0.0
    upper = float(beta.ppf(1 - alpha / 2, x + 1, n - x)) if x < n else 1.0
    return lower, upper


def check_interval(n_anomaly: int = 20) -> tuple[float, float]:
    lo, hi = clopper_pearson(n_anomaly, n_anomaly)
    print("\n=== ② 표본 크기 — 95% Clopper-Pearson 신뢰구간 ===")
    print(f"재현율·정밀도 {n_anomaly}/{n_anomaly} → [{lo:.4f}, {hi:.4f}]  (보고서 표기: [{lo:.3f}, {hi:.3f}])")
    return lo, hi


# ---------------------------------------------------------------- ③④ 공용 — 폴드 학습/평가
def midpoint_threshold(normal_va: np.ndarray, anomaly_va: np.ndarray, model: str) -> float | None:
    """검증 구간 '정상 최댓값'과 '이상 최솟값'의 중간점. 복원오차(ae)는 로그 중간점.

    검증 구간에 이상 로트가 없으면 계산할 수 없어 None을 돌려준다.
    """
    if len(anomaly_va) == 0:
        return None
    n_max, a_min = float(normal_va.max()), float(anomaly_va.min())
    if model == "ae" and n_max > 0 and a_min > 0:
        return math.exp((math.log(n_max) + math.log(a_min)) / 2)
    return (n_max + a_min) / 2


def train_split(cfg: dict, df: pd.DataFrame, cols: list[str],
                train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """한 분할을 학습하고 검증·시험 로트 점수를 돌려준다 (fit_models()와 같은 절차)."""
    from torch.utils.data import DataLoader

    from kamp_ad.dataset import WindowDataset
    from kamp_ad.model import DenseAutoencoder
    from kamp_ad.train import train_autoencoder

    ds, exp = cfg["dataset"], cfg["experiment"]
    scaler_rows = train_df[train_df[ds["label_col"]] == ds["normal_label"]]
    mean, std = split.fit_scaler(scaler_rows[cols].to_numpy(dtype=float))

    X_tr, y_tr, _, _ = R.to_windows(train_df, cols, mean, std, ds, exp)
    X_va, y_va, t_va, k_va = R.to_windows(val_df, cols, mean, std, ds, exp)
    X_te, y_te, t_te, k_te = R.to_windows(test_df, cols, mean, std, ds, exp)
    X_tr_normal = X_tr[y_tr == 0]

    iforest_model = baseline.fit_isolation_forest(baseline.flatten_windows(X_tr_normal), seed=exp["seed"])

    device = get_device(exp.get("device", "auto"))
    ae_cfg = exp["autoencoder"]
    ae_model = DenseAutoencoder(window=exp["window"], n_features=len(cols),
                                hidden=ae_cfg["hidden"], latent=ae_cfg["latent"])
    n_stop = max(1, int(len(X_tr_normal) * 0.1))
    fit_loader = DataLoader(WindowDataset(X_tr_normal[:-n_stop]), batch_size=ae_cfg["batch_size"], shuffle=True)
    stop_loader = DataLoader(WindowDataset(X_tr_normal[-n_stop:]), batch_size=ae_cfg["batch_size"])
    train_autoencoder(ae_model, fit_loader, stop_loader, epochs=ae_cfg["epochs"], lr=ae_cfg["lr"],
                      patience=ae_cfg["patience"], device=device)
    ae_model.eval()

    def score_all(X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for variant, (feature, direction) in R.RULE_SPECS.items():
            out[variant] = baseline.rule_scores(X, cols.index(feature), direction)
        out["iforest"] = baseline.isolation_forest_scores(iforest_model, baseline.flatten_windows(X))
        out["ae"] = evaluate.reconstruction_errors(ae_model, DataLoader(WindowDataset(X), batch_size=256), device)
        return out

    s_va_raw, s_te_raw = score_all(X_va), score_all(X_te)
    s_va, s_te = {}, {}
    for m in R.MODELS:
        s_va[m], y_va_lot, _, _ = R.aggregate_to_lot(s_va_raw[m], y_va, t_va, k_va)
        s_te[m], y_te_lot, _, _ = R.aggregate_to_lot(s_te_raw[m], y_te, t_te, k_te)
    return {"s_va": s_va, "y_va": y_va_lot, "s_te": s_te, "y_te": y_te_lot}


def evaluate_split(name: str, shape: str, scored: dict, q: float) -> tuple[list[dict], list[dict]]:
    """한 분할에 대해 ③(q=0.99 지표)과 ④(임계값 두 방식 비교) 행을 만든다."""
    rolling_rows, threshold_rows = [], []
    s_va, y_va, s_te, y_te = scored["s_va"], scored["y_va"], scored["s_te"], scored["y_te"]
    for m in R.MODELS:
        normal_va, anomaly_va = s_va[m][y_va == 0], s_va[m][y_va == 1]
        th_q = evaluate.choose_threshold(normal_va, method="quantile", q=q)
        met_q = evaluate.compute_metrics(y_te, s_te[m], th_q)
        fp_q = int(((s_te[m] >= th_q) & (y_te == 0)).sum())
        rolling_rows.append({
            "분할": name, "학습/검증/시험": shape, "model": m, "시험_이상수": int(y_te.sum()),
            "f1": met_q["f1"], "precision": met_q["precision"], "recall": met_q["recall"],
            "오탐": fp_q, "예측수": met_q["n_pred_anomaly"], "임계값": th_q,
        })
        threshold_rows.append({"분할": name, "model": m, "임계값방식": "quantile_q99",
                               "임계값": th_q, "f1": met_q["f1"], "오탐": fp_q})

        th_mid = midpoint_threshold(normal_va, anomaly_va, m)
        if th_mid is None:
            threshold_rows.append({"분할": name, "model": m, "임계값방식": "midpoint",
                                   "임계값": None, "f1": None, "오탐": "계산 불가(검증에 이상 없음)"})
            continue
        met_mid = evaluate.compute_metrics(y_te, s_te[m], th_mid)
        fp_mid = int(((s_te[m] >= th_mid) & (y_te == 0)).sum())
        threshold_rows.append({"분할": name, "model": m, "임계값방식": "midpoint",
                               "임계값": th_mid, "f1": met_mid["f1"], "오탐": fp_mid})
    return rolling_rows, threshold_rows


# ---------------------------------------------------------------- ⑤ 전조 분석
def check_precursor(cfg: dict, bundle: dict) -> pd.DataFrame:
    """이상 블록(연속된 이상 로트)의 첫 로트 직전 정상 로트들이 일반 정상 분포에서 벗어나는지."""
    ds = cfg["dataset"]
    date_col, proc_col = ds["group_cols"]
    cols, mean, std = bundle["cols"], bundle["mean"], bundle["std"]
    df, _ = R.prepare(cfg, False)

    rows = []
    for (d, p), g in df.groupby(ds["group_cols"], sort=False):
        g = g.sort_values(ds["time_col"])
        scaled = split.apply_scaler(g[cols].to_numpy(dtype=float), mean, std)
        s = bundle["score_all"](scaled[None, :, :])
        rows.append({date_col: d, proc_col: p,
                     "label": int((g[ds["label_col"]] != ds["normal_label"]).any()),
                     "temp_mean": float(g["temp"].mean()), "current_mean": float(g["current"].mean()),
                     **{m: float(s[m][0]) for m in R.MODELS}})
    lots = pd.DataFrame(rows).sort_values([date_col, proc_col]).reset_index(drop=True)

    # 이상 블록의 첫 로트를 찾아, 그 앞 1~3번째 '정상' 로트를 전조 후보로 모은다
    cand = []
    for d, g in lots.groupby(date_col, sort=False):
        g = g.sort_values(proc_col).reset_index(drop=True)
        labels = g["label"].to_numpy()
        i = 0
        while i < len(labels):
            if labels[i] == 1:
                start = i
                while i < len(labels) and labels[i] == 1:
                    i += 1
                for k in PRECURSOR_OFFSETS:
                    j = start - k
                    if j >= 0 and labels[j] == 0:
                        cand.append({"offset": -k, **g.loc[j].to_dict()})
            else:
                i += 1
    cand = pd.DataFrame(cand)

    metrics = ["temp_mean", "current_mean", *R.MODELS]
    normal_all = lots[lots.label == 0]
    out = []
    print("\n=== ⑤ 전조 분석 (이상 블록 시작 직전 정상 로트) ===")
    print(f"전조 후보 {len(cand)}개 · 비교 기준: 전체 정상 로트 {len(normal_all):,}개")
    for off in [-k for k in PRECURSOR_OFFSETS]:
        sub = cand[cand.offset == off]
        if sub.empty:
            continue
        line = []
        for metric in metrics:
            ref = normal_all[metric].to_numpy()
            vals = sub[metric].to_numpy()
            z = (vals - ref.mean()) / ref.std()
            pct = (ref[:, None] < vals[None, :]).mean(axis=0)
            out.append({"offset": off, "n": len(sub), "지표": metric,
                        "z_평균": z.mean(), "z_최대절대값": np.abs(z).max(),
                        "정상분포_백분위_평균": pct.mean(), "정상분포_백분위_최대": pct.max(),
                        "90백분위_초과수": int((pct > 0.9).sum())})
            line.append(f"{metric}: z={z.mean():+.2f} 백분위={pct.mean():.0%}")
        print(f"  offset {off} (n={len(sub)}) — " + " · ".join(line[:2]))
        print("      모델 점수 — " + " · ".join(line[2:]))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()
    ds, exp = cfg["dataset"], cfg["experiment"]
    q = exp["threshold"]["q"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    check_overlap(cfg)
    check_interval()

    # 기본 분할 — fit_models()가 내부에서 시드를 고정하므로 앞뒤 난수 상태와 무관하다
    print("\n기본 분할 학습 중...")
    bundle = R.fit_models(cfg)
    cols = bundle["cols"]
    df, _ = R.prepare(cfg, False)
    X_va, y_va, t_va, k_va = R.to_windows(bundle["val_df"], cols, bundle["mean"], bundle["std"], ds, exp)
    s_va_raw = bundle["score_all"](X_va)
    s_te_raw = bundle["score_all"](bundle["X_te"])
    s_va, s_te = {}, {}
    for m in R.MODELS:
        s_va[m], y_va_lot, _, _ = R.aggregate_to_lot(s_va_raw[m], y_va, t_va, k_va)
        s_te[m], y_te_lot, _, _ = R.aggregate_to_lot(s_te_raw[m], bundle["y_te"], bundle["t_te"], bundle["k_te"])
    base_scored = {"s_va": s_va, "y_va": y_va_lot, "s_te": s_te, "y_te": y_te_lot}

    n_tr = bundle["train_df"][ds["group_cols"][0]].nunique()
    n_va = bundle["val_df"][ds["group_cols"][0]].nunique()
    n_te = bundle["test_df"][ds["group_cols"][0]].nunique()
    rolling_rows, threshold_rows = evaluate_split("기본분할", f"{n_tr}일/{n_va}일/{n_te}일", base_scored, q)

    # 롤링 폴드 — 여기서 시드를 다시 고정하고, 정의된 순서대로 연달아 학습한다
    day = pd.to_datetime(df[ds["group_cols"][0]]).dt.normalize()
    days = sorted(day.unique())
    folds = [
        ("폴드1", days[0:13], days[13:17], days[17:21]),
        ("폴드2", days[0:19], days[19:23], days[23:27]),
        ("폴드3", days[0:25], days[25:29], days[29:33]),
    ]
    set_seed(exp["seed"])
    for name, tr_days, va_days, te_days in folds:
        print(f"{name} 학습 중 (학습 {len(tr_days)}일/검증 {len(va_days)}일/시험 {len(te_days)}일)...")
        scored = train_split(
            cfg, df, cols,
            df[day.isin(set(tr_days))], df[day.isin(set(va_days))], df[day.isin(set(te_days))],
        )
        shape = f"{len(tr_days)}일/{len(va_days)}일/{len(te_days)}일"
        r_rows, t_rows = evaluate_split(name, shape, scored, q)
        rolling_rows += r_rows
        threshold_rows += t_rows

    rolling = pd.DataFrame(rolling_rows)
    threshold = pd.DataFrame(threshold_rows)

    print("\n=== ③ 날짜 롤링 평가 (임계값: 검증 정상 quantile q=0.99) ===")
    for name in rolling["분할"].unique():
        sub = rolling[rolling["분할"] == name]
        shape = sub["학습/검증/시험"].iloc[0]
        cells = " | ".join(f"{r.model} F1 {r.f1:.3f}(FP{r.오탐})" for r in sub.itertuples())
        print(f"  {name} ({shape}, 시험 이상 {sub['시험_이상수'].iloc[0]}개): {cells}")
    print(f"  재현율: {rolling['recall'].min():.3f} ~ {rolling['recall'].max():.3f} "
          f"({len(rolling)}개 조합 전부 1.000 = {bool((rolling['recall'] == 1.0).all())})")

    print("\n=== ④ 임계값 비교 (quantile q=0.99 → 정상-이상 중간점) ===")
    for name in threshold["분할"].unique():
        sub = threshold[threshold["분할"] == name]
        cells = []
        for m in R.MODELS:
            qrow = sub[(sub.model == m) & (sub.임계값방식 == "quantile_q99")].iloc[0]
            mrow = sub[(sub.model == m) & (sub.임계값방식 == "midpoint")].iloc[0]
            cells.append(f"{m} FP {qrow.오탐}→{mrow.오탐}")
        print(f"  {name}: " + " | ".join(cells))
    mid = threshold[threshold.임계값방식 == "midpoint"]
    mid_ok = mid[mid.f1.notna()]
    print(f"  중간점 적용 시 {len(mid_ok)}개 조합 전부 F1 1.000·오탐 0건 = "
          f"{bool((mid_ok.f1 == 1.0).all() and (mid_ok.오탐 == 0).all())}")

    precursor = check_precursor(cfg, bundle)

    rolling.to_csv(RESULTS_DIR / "robustness_rolling.csv", index=False, encoding="utf-8-sig")
    threshold.to_csv(RESULTS_DIR / "robustness_threshold.csv", index=False, encoding="utf-8-sig")
    precursor.to_csv(RESULTS_DIR / "robustness_precursor.csv", index=False, encoding="utf-8-sig")
    for f in ("robustness_rolling.csv", "robustness_threshold.csv", "robustness_precursor.csv"):
        print(f"저장: {(RESULTS_DIR / f).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
