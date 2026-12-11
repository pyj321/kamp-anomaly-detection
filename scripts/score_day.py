"""추론 경로 — 학습해 둔 모델로 "하루치 원본 CSV"에 점수를 매긴다.

    python scripts/score_day.py --day 2021-10-27        (= make score DAY=2021-10-27)
    python scripts/score_day.py --replay                (= make replay, 시험 구간 날짜를 하루씩)

처음 실행하면 실제 데이터로 4개 모델(rule_temp, rule_current, iforest, ae)을 한 번 학습해
`models/prod/`에 저장해 두고, 다음부터는 그걸 그대로 불러와 쓴다(재학습 없음).

산출물: results/alerts_<날짜>.csv — 로트별 점수·경보 여부·(오토인코더는) 어느 센서·몇 초 지점이
오차를 만들었는지(C: 경고 설명). --replay는 추가로 results/replay_summary.csv를 남긴다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kamp_ad import split  # noqa: E402
from kamp_ad.config import DATA_RAW, MODELS_DIR, RESULTS_DIR, ROOT, load_config  # noqa: E402
from kamp_ad.load import normalize_columns, parse_ampm_datetime, read_csv_auto, renamed_columns  # noqa: E402

import run_experiment as R  # noqa: E402

PROD_TAG = "prod"
# 시험 구간 날짜(2단계 A·D-004 분할과 동일) — --replay가 순서대로 돈다
TEST_DATES = ["2021-10-18", "2021-10-19", "2021-10-20", "2021-10-21", "2021-10-22",
              "2021-10-25", "2021-10-26", "2021-10-27"]


def ensure_bundle(cfg: dict) -> dict:
    """models/prod/가 있으면 그대로 불러오고, 없으면 한 번 학습해서 저장해 둔다.

    추론은(학습과 달리) 작은 배치를 CPU에서 돌려도 충분히 빠르다. fit_models()가 MPS에서
    학습했더라도, 여기서는 항상 CPU로 고정해 디바이스 불일치를 피한다.
    """
    import torch
    from torch.utils.data import DataLoader

    from kamp_ad import baseline, evaluate
    from kamp_ad.dataset import WindowDataset

    if (MODELS_DIR / PROD_TAG / "thresholds.json").exists():
        bundle = R.load_bundle(PROD_TAG)  # load_bundle은 이미 device="cpu"
    else:
        print(f"models/{PROD_TAG}/ 이 없어 처음 한 번 학습합니다...")
        bundle = R.fit_models(cfg)
        R.save_bundle(bundle, cfg, PROD_TAG)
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


def sensor_breakdown(window_scaled: np.ndarray, recon: np.ndarray, cols: list[str], time_col_values) -> str:
    """오토인코더 복원오차를 센서×시점으로 나눠, 오차가 가장 큰 지점을 "센서@초" 문자열로 돌려준다."""
    err = (window_scaled - recon) ** 2  # (window, 센서)
    flat_idx = int(np.argmax(err))
    t_idx, f_idx = divmod(flat_idx, err.shape[1])
    sensor = cols[f_idx]
    second = t_idx * 5  # 5초 주기
    return f"{sensor}@{second}s(오차 {err[t_idx, f_idx]:.4f})"


def score_day(day: str, cfg: dict, bundle: dict) -> pd.DataFrame:
    ds, exp = cfg["dataset"], cfg["experiment"]
    df = load_raw_day(day, cfg)
    cols = bundle["cols"]
    group_cols, time_col = ds["group_cols"], ds["time_col"]

    rows = []
    for key, g in df.sort_values(time_col).groupby(group_cols, sort=False):
        if len(g) != exp["window"]:
            print(f"[주의] 로트 {key} 행 수 {len(g)} != window {exp['window']}, 건너뜀")
            continue
        raw = g[cols].to_numpy(dtype=float)
        scaled = split.apply_scaler(raw, bundle["mean"], bundle["std"])
        X = scaled[None, :, :]
        scores = {m: float(bundle["score_all"](X)[m][0]) for m in R.MODELS}
        alerts = {m: scores[m] >= bundle["thresholds"][m] for m in R.MODELS}

        row = {"date": key[0] if isinstance(key, tuple) else day, "process": key[-1] if isinstance(key, tuple) else key}
        for m in R.MODELS:
            row[f"score_{m}"] = scores[m]
            row[f"alert_{m}"] = alerts[m]

        # C: 경고 설명 — 오토인코더가 경고했으면 어느 센서·몇 초 지점이 오차를 만들었는지
        if alerts["ae"]:
            with_ae = bundle["ae_model"]
            import torch

            with torch.no_grad():
                recon = with_ae(torch.as_tensor(X, dtype=torch.float32)).numpy()[0]
            row["ae_설명"] = sensor_breakdown(scaled, recon, cols, g[time_col].to_numpy())
        else:
            row["ae_설명"] = ""
        rows.append(row)

    out = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"alerts_{day}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"{day}: 로트 {len(out)}개, 경보(ae) {int(out['alert_ae'].sum())}건 → {out_path.relative_to(ROOT)}")
    return out


def replay(cfg: dict, bundle: dict) -> None:
    """시험 구간 날짜를 하루씩 돌려, 날짜별 경보 수·정상 로트 점수 분포를 본다 (재학습 드리프트 진단)."""
    import pandas as pd

    labels = pd.read_parquet(ROOT / "data" / "interim" / "readings.parquet")[["date", "process", "label"]].drop_duplicates()

    rows = []
    for day in TEST_DATES:
        out = score_day(day, cfg, bundle)
        merged = out.merge(labels, left_on=["date", "process"], right_on=["date", "process"], how="left")
        normal = merged[merged["label"] == 0]
        row = {"date": day, "로트_수": len(merged)}
        for m in R.MODELS:
            row[f"경보_{m}"] = int(merged[f"alert_{m}"].sum())
            row[f"정상_점수_중앙값_{m}"] = float(normal[f"score_{m}"].median())
            row[f"정상_점수_99pct_{m}"] = float(normal[f"score_{m}"].quantile(0.99))
        rows.append(row)
    summary = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "replay_summary.csv"
    summary.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n저장: {out_path.relative_to(ROOT)}")
    print(summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", help="YYYY-MM-DD, 예: 2021-10-27")
    parser.add_argument("--replay", action="store_true", help="시험 구간 날짜를 하루씩 재생")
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
