"""추론 경로 — 학습해 둔 모델로 "하루치 원본 CSV"에 점수를 매긴다.

    python scripts/score_day.py --day 2021-10-27        (= make score DAY=2021-10-27)
    python scripts/score_day.py --replay                (= make replay, 날짜별 드리프트 모니터링)

처음 실행하면 실제 데이터로 4개 모델(rule_temp, rule_current, iforest, ae)을 한 번 학습해
`models/prod/`에 저장해 두고, 다음부터는 그걸 그대로 불러와 쓴다(재학습 없음).

출력은 4층 구조다(D-015):
  1) quality_flag  — 결측·고착이면 여기서 멈추고 "판정 불가"로 남긴다. 모델에 안 넘긴다.
  2) rule_alert    — 온도 상승·전류 하락처럼 "알려진 이상 패턴"에 대한 경보 (로트 요약 규칙)
  3) model_alert   — 방향을 모르는 변화를 잡는 감시 (IsolationForest·오토인코더)
  4) 설명          — 경보가 어디서 왔는지(어느 규칙, 또는 오토인코더의 어느 센서·몇 초 지점)

--replay는 라벨 없이(운영 중엔 정답을 모르므로) 그날 **전체 로트 점수의 중앙값**을 검증 구간
기준과 비교해, 기준 점검 신호가 시험 구간 중 언제 켜지는지 보여준다(규칙은 학습 자체가 없어 "재학습"이라는 말은 맞지 않다).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kamp_ad import evaluate, quality, split  # noqa: E402
from kamp_ad.config import DATA_RAW, MODELS_DIR, RESULTS_DIR, ROOT, load_config  # noqa: E402
from kamp_ad.load import normalize_columns, parse_ampm_datetime, read_csv_auto, renamed_columns  # noqa: E402

import run_experiment as R  # noqa: E402

PROD_TAG = "prod"
TEST_DATES = ["2021-10-18", "2021-10-19", "2021-10-20", "2021-10-21", "2021-10-22",
              "2021-10-25", "2021-10-26", "2021-10-27"]
REPLAY_K = 2.0  # 신호 켜짐 기준: 검증 구간 일별 중앙값의 평균 ± REPLAY_K * 표준편차 바깥이면 "신호 켜짐"(D-016)


def ensure_bundle(cfg: dict) -> dict:
    """models/prod/가 있으면 그대로 불러오고, 없으면 한 번 학습해서 저장해 둔다.

    추론은 CPU에서도 충분히 빠르다. fit_models()가 MPS에서 학습했더라도 여기서는 항상
    CPU로 고정해 디바이스 불일치를 피한다.
    """
    import torch
    from torch.utils.data import DataLoader

    from kamp_ad import baseline
    from kamp_ad.dataset import WindowDataset

    if (MODELS_DIR / PROD_TAG / "thresholds.json").exists():
        bundle = R.load_bundle(PROD_TAG)
    else:
        print(f"models/{PROD_TAG}/ 이 없어 처음 한 번 학습합니다...")
        bundle = R.fit_models(cfg)
        R.save_bundle(bundle, cfg, PROD_TAG)
        ds = cfg["dataset"]
        bundle["val_dates"] = sorted(
            pd.to_datetime(bundle["val_df"][ds["group_cols"][0]]).dt.strftime("%Y-%m-%d").unique().tolist()
        )
        print(f"저장: models/{PROD_TAG}/")

    cols = bundle["cols"]
    iforest_model = bundle["iforest_model"]
    ae_model = bundle["ae_model"].to("cpu")
    ae_model.eval()
    bundle["ae_model"], bundle["device"] = ae_model, "cpu"

    def score_all_cpu(X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for variant, (feature, direction) in R.RULE_SPECS.items():
            out[variant] = baseline.rule_scores(X, cols.index(feature), direction)
        out["iforest"] = baseline.isolation_forest_scores(iforest_model, baseline.flatten_windows(X))
        loader = DataLoader(WindowDataset(X), batch_size=256)
        out["ae"] = evaluate.reconstruction_errors(ae_model, loader, "cpu")
        return out

    bundle["score_all"] = score_all_cpu
    return bundle


def load_raw_day(day: str, cfg: dict) -> pd.DataFrame:
    """원본 센서 CSV 한 파일(하루치)을 읽어 load.py와 같은 방식으로 정제한다."""
    ds = cfg["dataset"]
    fname = f"kemp-abh-sensor-{day.replace('-', '.')}.csv"
    path = DATA_RAW / "sensor_5process" / fname
    if not path.exists():
        raise SystemExit(f"원본 파일 없음: {path}")
    df, _ = read_csv_auto(path, ds.get("encoding", "auto"))
    cols, _ = normalize_columns(renamed_columns(df.columns, cfg))
    df.columns = cols
    dt_cfg = ds["datetime"]
    df[dt_cfg["out_col"]] = parse_ampm_datetime(df[dt_cfg["date_col"]], df[dt_cfg["ampm_time_col"]])
    return df


def sensor_breakdown(window_scaled: np.ndarray, recon: np.ndarray, cols: list[str]) -> str:
    """오토인코더 복원오차를 센서×시점으로 나눠, 오차가 가장 큰 지점을 "센서@초(오차)" 문자열로."""
    err = (window_scaled - recon) ** 2
    flat_idx = int(np.argmax(err))
    t_idx, f_idx = divmod(flat_idx, err.shape[1])
    return f"{cols[f_idx]}@{t_idx * 5}s(오차 {err[t_idx, f_idx]:.4f})"


def score_day_lots(day: str, cfg: dict, bundle: dict) -> pd.DataFrame:
    """로트별 4층 판정(품질 → 규칙 → 모델 → 설명). 저장·출력은 score_day()가 한다."""
    import torch

    ds, exp = cfg["dataset"], cfg["experiment"]
    df = load_raw_day(day, cfg)
    cols = bundle["cols"]
    group_cols, time_col = ds["group_cols"], ds["time_col"]
    stuck_min_run = bundle["stuck_min_run"]

    rows = []
    for key, g in df.sort_values(time_col).groupby(group_cols, sort=False):
        if len(g) != exp["window"]:
            print(f"[주의] 로트 {key} 행 수 {len(g)} != window {exp['window']}, 건너뜀")
            continue
        date_val = key[0] if isinstance(key, tuple) else day
        process_val = key[-1] if isinstance(key, tuple) else key
        row: dict = {"date": date_val, "process": process_val}
        raw = g[cols].to_numpy(dtype=float)

        # 1층 — 품질 게이트. 결측·고착이면 여기서 멈춘다(판정 불가 또는 보류). 모델에 절대 안 넘긴다.
        if not evaluate.is_judgable(raw):
            row.update({"quality_flag": "결측", "rule_alert": None, "model_alert": None,
                        "설명": "원본에 결측이 있어 판정 불가 — 정상으로 넘기지 않음"})
            rows.append(row)
            continue
        stuck_cols = [c for i, c in enumerate(cols) if quality.longest_constant_run(pd.Series(raw[:, i])) >= stuck_min_run]
        if stuck_cols:
            row.update({"quality_flag": f"고착({','.join(stuck_cols)})", "rule_alert": None, "model_alert": None,
                        "설명": f"센서 고착 의심(연속 동일값 ≥{stuck_min_run}) — 모델 판정 보류"})
            rows.append(row)
            continue
        row["quality_flag"] = "정상"

        scaled = split.apply_scaler(raw, bundle["mean"], bundle["std"])
        X = scaled[None, :, :]
        scores = {m: float(bundle["score_all"](X)[m][0]) for m in R.MODELS}
        alerts = {m: scores[m] >= bundle["thresholds"][m] for m in R.MODELS}
        for m in R.MODELS:
            row[f"score_{m}"] = scores[m]

        # 2층 — 규칙 경고: 알려진 이상 패턴(온도 상승 또는 전류 하락)
        row["rule_alert"] = bool(alerts["rule_temp"] or alerts["rule_current"])
        # 3층 — 모델 경고: 방향을 모르는 변화를 잡는 감시
        row["model_alert"] = bool(alerts["iforest"] or alerts["ae"])

        # 4층 — 설명
        bits = []
        if alerts["rule_temp"]:
            bits.append("온도 상승(규칙)")
        if alerts["rule_current"]:
            bits.append("전류 하락(규칙)")
        if alerts["ae"]:
            with torch.no_grad():
                recon = bundle["ae_model"](torch.as_tensor(X, dtype=torch.float32)).numpy()[0]
            bits.append("오토인코더 " + sensor_breakdown(scaled, recon, cols))
        if alerts["iforest"] and not alerts["ae"]:
            bits.append("IsolationForest만 경보(오토인코더는 조용함)")
        row["설명"] = "; ".join(bits)
        rows.append(row)

    out = pd.DataFrame(rows)
    score_cols = [f"score_{m}" for m in R.MODELS if f"score_{m}" in out.columns]
    ordered = ["date", "process", "quality_flag", "rule_alert", "model_alert", "설명", *score_cols]
    return out[[c for c in ordered if c in out.columns]]


def score_day(day: str, cfg: dict, bundle: dict) -> pd.DataFrame:
    out = score_day_lots(day, cfg, bundle)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"alerts_{day}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    n_rule = int(out["rule_alert"].sum()) if "rule_alert" in out else 0
    n_model = int(out["model_alert"].sum()) if "model_alert" in out else 0
    n_bad = int((out["quality_flag"] != "정상").sum())
    print(f"{day}: 로트 {len(out)}개 — 품질 보류/판정불가 {n_bad}건, 규칙 경보 {n_rule}건, 모델 경보 {n_model}건 "
          f"→ {out_path.relative_to(ROOT)}")
    return out


def replay(cfg: dict, bundle: dict) -> None:
    """라벨 없이: 그날 전체 로트 점수의 중앙값을, 검증 구간 기준과 비교해 기준 점검 신호를 본다."""
    val_dates = bundle["val_dates"]

    def day_medians(day: str) -> dict[str, float]:
        out = score_day_lots(day, cfg, bundle)
        judged = out[out["quality_flag"] == "정상"]
        return {m: float(judged[f"score_{m}"].median()) for m in R.MODELS}

    print(f"검증 구간 {len(val_dates)}일로 기준 분포 계산 중: {val_dates}")
    val_medians = pd.DataFrame([day_medians(d) for d in val_dates], index=val_dates)
    ref_mean, ref_std = val_medians.mean(), val_medians.std(ddof=0)

    rows = []
    for day in TEST_DATES:
        meds = day_medians(day)
        row = {"date": day}
        for m in R.MODELS:
            lo, hi = ref_mean[m] - REPLAY_K * ref_std[m], ref_mean[m] + REPLAY_K * ref_std[m]
            signal = not (lo <= meds[m] <= hi)
            row[f"{m}_중앙값"] = meds[m]
            row[f"{m}_신호켜짐"] = signal
        rows.append(row)
    summary = pd.DataFrame(rows)

    print("\n=== 검증 구간 기준(일별 전체 로트 중앙값의 평균±표준편차) ===")
    print(pd.DataFrame({"평균": ref_mean, f"±{REPLAY_K}·표준편차": REPLAY_K * ref_std}).round(5).to_string())
    print(f"\n=== 시험 구간 날짜별 기준 점검 신호 (기준 밖이면 켜짐, k={REPLAY_K}) ===")
    print(summary.round(5).to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "replay_summary.csv"
    summary.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n저장: {out_path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", help="YYYY-MM-DD, 예: 2021-10-27")
    parser.add_argument("--replay", action="store_true", help="라벨 없이 날짜별 드리프트 모니터링")
    args = parser.parse_args()
    if not args.day and not args.replay:
        raise SystemExit("--day YYYY-MM-DD 또는 --replay 중 하나는 필요합니다")

    cfg = load_config()
    bundle = ensure_bundle(cfg)
    if args.replay:
        replay(cfg, bundle)
    else:
        score_day(args.day, cfg, bundle)


if __name__ == "__main__":
    main()
