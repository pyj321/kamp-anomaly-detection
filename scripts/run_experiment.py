"""실험 한 번: 분할 → 정규화 → 윈도 → 모델 → 임계값 → 평가 → 저장.

    python scripts/run_experiment.py --model rule_temp         규칙 기준선 (로트 평균 온도)
    python scripts/run_experiment.py --model rule_current      규칙 기준선 (로트 평균 전류, 낮을수록 이상)
    python scripts/run_experiment.py --model iforest          기준 모델
    python scripts/run_experiment.py --model ae               오토인코더
    python scripts/run_experiment.py --model ae --clean       품질 처리 규칙(cleaning.py) 적용 후

split·windows·dataset·baseline·model·train·evaluate를 이어 붙여 끝까지 돈다.
결과: results/run_<태그>/ (metrics.json, scores_test.parquet, config.yaml), results/runs.csv (실험 비교표)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kamp_ad import evaluate, split, windows
from kamp_ad.config import (
    MODELS_DIR,
    READINGS_PARQUET,
    RESULTS_DIR,
    ROOT,
    get_device,
    load_config,
    sensor_columns,
    set_seed,
)


def prepare(cfg: dict, use_clean: bool) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(READINGS_PARQUET)
    cols = sensor_columns(df, cfg)
    if use_clean:
        from kamp_ad.cleaning import apply_cleaning

        df = apply_cleaning(df, cfg, cols)
        cols = sensor_columns(df, cfg)  # 처리 규칙이 컬럼을 뺐을 수 있다
    else:
        # 최소 처리: 결측만 앞뒤 값으로 메운다. 품질 문제를 제대로 다루는 건 --clean.
        df[cols] = df[cols].ffill().bfill()
    return df, cols


def split_by_date(df: pd.DataFrame, date_col: str, ratios: tuple[float, float, float]):
    """날짜(하루) 단위로 split.time_ordered_split을 적용 → 로트가 날짜 경계에서 잘리지 않는다.

    하루 1행짜리 표를 만들어 날짜 경계만 구하고, 그 경계로 원본 df를 거른다.
    분할 비율·정렬 규칙 자체는 전부 split.py에 있다.
    """
    day = pd.to_datetime(df[date_col]).dt.normalize()
    days = pd.DataFrame({date_col: day.unique()})
    tr_d, va_d, te_d = split.time_ordered_split(days, date_col, ratios)
    tr_set, va_set, te_set = (set(d[date_col]) for d in (tr_d, va_d, te_d))
    return df[day.isin(tr_set)], df[day.isin(va_set)], df[day.isin(te_set)]


def to_windows(part: pd.DataFrame, cols: list[str], mean, std, ds: dict, exp: dict):
    """로트(group_cols)별로 윈도를 만든다. 로트 경계를 넘어 윈도가 섞이지 않게 그룹 안에서만 자른다.

    반환: X, y, end_times, keys(로트를 식별하는 group_cols 값 튜플 — 로트 단위 평가·오류 분석용)
    """
    group_cols, time_col, label_col = ds["group_cols"], ds["time_col"], ds.get("label_col")
    Xs, ys, ends, keys = [], [], [], []
    for key, g in part.sort_values(time_col).groupby(group_cols, sort=False):
        values = split.apply_scaler(g[cols].to_numpy(dtype=float), mean, std)
        labels = (g[label_col].to_numpy() != ds["normal_label"]).astype(int) if label_col else None
        X, y = windows.make_windows(values, exp["window"], exp["stride"], labels)
        if len(X) == 0:
            continue
        Xs.append(X)
        ys.append(y if y is not None else np.zeros(len(X), dtype=int))
        ends.append(g[time_col].to_numpy()[exp["window"] - 1 :: exp["stride"]][: len(X)])
        keys.extend([key] * len(X))
    n_feat = len(cols)
    if not Xs:
        return (np.zeros((0, exp["window"], n_feat)), None if label_col is None else np.zeros(0, dtype=int),
                np.zeros(0), [])
    X = np.concatenate(Xs)
    y = np.concatenate(ys) if label_col else None
    end_times = np.concatenate(ends)
    return X, y, end_times, keys


def aggregate_to_lot(scores: np.ndarray, y, end_times: np.ndarray, keys: list[tuple]):
    """같은 로트(키)의 윈도가 여럿이면 점수는 최댓값, 라벨은 하나라도 1이면 1로 모은다 (평가 = 로트 단위, D-004).

    window == stride == 로트 길이면 로트당 윈도가 1개라 이 함수는 사실상 통과만 시키지만,
    나중에 window를 줄여도(로트당 윈도 여러 개) 평가 단위가 로트로 유지되게 한다.
    """
    df = pd.DataFrame({"key": keys, "score": scores, "end_time": end_times})
    agg = {"score": "max", "end_time": "max"}
    if y is not None:
        df["y"] = y
        agg["y"] = "max"
    g = df.groupby("key", sort=False).agg(agg).reset_index()
    y_out = g["y"].to_numpy() if y is not None else None
    return g["score"].to_numpy(), y_out, g["end_time"].to_numpy(), g["key"].tolist()


def score_iforest(X_tr, X_va, X_te, exp):
    from kamp_ad import baseline

    model = baseline.fit_isolation_forest(baseline.flatten_windows(X_tr), seed=exp["seed"])
    s_va = baseline.isolation_forest_scores(model, baseline.flatten_windows(X_va))
    s_te = baseline.isolation_forest_scores(model, baseline.flatten_windows(X_te))
    return s_va, s_te, {}


# 규칙 기준선 두 가지: 온도는 평균이 높을수록, 전류는 평균이 낮을수록 이상(D-010)
RULE_SPECS: dict[str, tuple[str, float]] = {
    "rule_temp": ("temp", 1.0),
    "rule_current": ("current", -1.0),
}
MODELS: list[str] = ["rule_temp", "rule_current", "iforest", "ae"]


def score_rule(variant: str, X_va, X_te, cols, exp):
    """학습 없이, 로트 평균(온도 또는 전류)을 그대로 이상 점수로 쓰는 규칙 기준선. 임계값·평가는 다른 모델과 동일하게 간다."""
    from kamp_ad import baseline

    feature, direction = RULE_SPECS[variant]
    idx = cols.index(feature)
    s_va = baseline.rule_scores(X_va, idx, direction)
    s_te = baseline.rule_scores(X_te, idx, direction)
    return s_va, s_te, {"rule_feature": feature, "rule_direction": direction}


def score_autoencoder(X_tr, X_va, X_te, exp, n_features: int, tag: str):
    from torch.utils.data import DataLoader

    from kamp_ad.dataset import WindowDataset
    from kamp_ad.model import DenseAutoencoder
    from kamp_ad.train import train_autoencoder

    ae = exp["autoencoder"]
    device = get_device(exp.get("device", "auto"))
    model = DenseAutoencoder(window=exp["window"], n_features=n_features, hidden=ae["hidden"], latent=ae["latent"])
    # 조기 종료용 손실은 학습 구간 끝 10%(정상 윈도)로 본다. 검증 구간 라벨은 임계값에만 쓴다.
    n_stop = max(1, int(len(X_tr) * 0.1))
    fit_loader = DataLoader(WindowDataset(X_tr[:-n_stop]), batch_size=ae["batch_size"], shuffle=True)
    stop_loader = DataLoader(WindowDataset(X_tr[-n_stop:]), batch_size=ae["batch_size"])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    history = train_autoencoder(
        model, fit_loader, stop_loader,
        epochs=ae["epochs"], lr=ae["lr"], patience=ae["patience"], device=device,
        save_path=MODELS_DIR / f"{tag}.pt",
    )

    def loader(X):
        return DataLoader(WindowDataset(X), batch_size=256)

    s_va = evaluate.reconstruction_errors(model, loader(X_va), device)
    s_te = evaluate.reconstruction_errors(model, loader(X_te), device)
    return s_va, s_te, {"history": history, "device": device}


def fit_models(
    cfg: dict, use_clean: bool = False, normal_only_scaler: bool = True, ae_reduction: str = "mean"
) -> dict:
    """4개 모델(rule_temp, rule_current, iforest, ae)을 실제 데이터로 한 번에 학습하고,
    스트레스 테스트·추론 경로(score_day.py)가 재사용할 산출물 묶음을 돌려준다.

    normal_only_scaler: 정규화 평균·표준편차를 어디서 구할지. 기본(True)은 학습 구간 "정상 로트만"
        — 이상 로트가 정규화 통계에 섞여 표준편차가 커지는 문제를 없앤다(D-014, 전체 기본값으로 채택: D-017).
        False를 넘기면 이전 기본값(학습 구간 전체)으로 돌아간다 — variant_check.py의 비교용.
    ae_reduction: 오토인코더 복원오차 집계 방식("mean" 또는 "max"). D-01x 변형 실험용.

    반환 키: ds, exp, cols, mean, std, iforest_model, ae_model, device, thresholds(모델별 dict),
    score_all(윈도 배열 하나를 받아 4개 모델 점수를 전부 내는 함수), train_df/val_df/test_df.
    """
    from torch.utils.data import DataLoader

    from kamp_ad import baseline
    from kamp_ad.dataset import WindowDataset
    from kamp_ad.model import DenseAutoencoder
    from kamp_ad.train import train_autoencoder

    ds, exp = cfg["dataset"], cfg["experiment"]
    set_seed(exp["seed"])
    df, cols = prepare(cfg, use_clean)
    r = exp["split"]
    ratios = (r["train"], r["val"], r["test"])
    if exp.get("split_unit") == "date":
        train_df, val_df, test_df = split_by_date(df, ds["group_cols"][0], ratios)
    else:
        train_df, val_df, test_df = split.time_ordered_split(df, ds["time_col"], ratios)

    if normal_only_scaler and ds.get("label_col"):
        scaler_rows = train_df[train_df[ds["label_col"]] == ds["normal_label"]]
    else:
        scaler_rows = train_df
    mean, std = split.fit_scaler(scaler_rows[cols].to_numpy(dtype=float))

    X_tr, y_tr, _, _ = to_windows(train_df, cols, mean, std, ds, exp)
    X_va, y_va, t_va, k_va = to_windows(val_df, cols, mean, std, ds, exp)
    X_te, y_te, t_te, k_te = to_windows(test_df, cols, mean, std, ds, exp)
    X_tr_normal = X_tr[y_tr == 0] if y_tr is not None else X_tr

    iforest_model = baseline.fit_isolation_forest(baseline.flatten_windows(X_tr_normal), seed=exp["seed"])

    device = get_device(exp.get("device", "auto"))
    ae_cfg = exp["autoencoder"]
    ae_model = DenseAutoencoder(
        window=exp["window"], n_features=len(cols), hidden=ae_cfg["hidden"], latent=ae_cfg["latent"]
    )
    n_stop = max(1, int(len(X_tr_normal) * 0.1))
    fit_loader = DataLoader(WindowDataset(X_tr_normal[:-n_stop]), batch_size=ae_cfg["batch_size"], shuffle=True)
    stop_loader = DataLoader(WindowDataset(X_tr_normal[-n_stop:]), batch_size=ae_cfg["batch_size"])
    ae_history = train_autoencoder(
        ae_model, fit_loader, stop_loader,
        epochs=ae_cfg["epochs"], lr=ae_cfg["lr"], patience=ae_cfg["patience"], device=device,
    )
    ae_model.eval()

    def score_all(X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for variant, (feature, direction) in RULE_SPECS.items():
            out[variant] = baseline.rule_scores(X, cols.index(feature), direction)
        out["iforest"] = baseline.isolation_forest_scores(iforest_model, baseline.flatten_windows(X))
        loader = DataLoader(WindowDataset(X), batch_size=256)
        out["ae"] = evaluate.reconstruction_errors(ae_model, loader, device, reduction=ae_reduction)
        return out

    s_va_all = score_all(X_va)
    thresholds = {}
    q = exp["threshold"]["q"]
    for name, s_va in s_va_all.items():
        s_va_lot, y_va_lot, _, _ = aggregate_to_lot(s_va, y_va, t_va, k_va)
        normal_va = s_va_lot[y_va_lot == 0]
        thresholds[name] = evaluate.choose_threshold(normal_va, method="quantile", q=q)

    # 로트 단위 고착 기준(D-013): 학습 구간 "정상" 로트에서 실제 관측된 최장 연속 동일값 + 1.
    # quality.yaml의 stuck_min_run(30)은 하루 전체(1,548행) 스캔용이라 로트 하나(36행)엔 너무 높다.
    from kamp_ad import quality as quality_mod

    normal_train_rows = train_df[train_df[ds["label_col"]] == ds["normal_label"]] if ds.get("label_col") else train_df
    longest = 0
    for _, g in normal_train_rows.groupby(ds["group_cols"], sort=False):
        for c in cols:
            longest = max(longest, quality_mod.longest_constant_run(g[c]))
    stuck_min_run = longest + 1

    return {
        "ds": ds, "exp": exp, "cols": cols, "mean": mean, "std": std,
        "iforest_model": iforest_model, "ae_model": ae_model, "device": device,
        "thresholds": thresholds, "score_all": score_all, "stuck_min_run": stuck_min_run,
        "train_df": train_df, "val_df": val_df, "test_df": test_df,
        "X_te": X_te, "y_te": y_te, "t_te": t_te, "k_te": k_te,
        "normal_only_scaler": normal_only_scaler, "ae_reduction": ae_reduction, "ae_history": ae_history,
    }


def save_bundle(bundle: dict, cfg: dict, tag: str) -> Path:
    """fit_models()의 산출물(모델·정규화 평균/표준편차·임계값·설정)을 models/<tag>/에 함께 저장한다."""
    import joblib
    import torch

    out = MODELS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle["iforest_model"], out / "iforest.joblib")
    torch.save(bundle["ae_model"].state_dict(), out / "ae.pt")
    np.savez(out / "scaler.npz", mean=bundle["mean"], std=bundle["std"])
    (out / "thresholds.json").write_text(json.dumps(bundle["thresholds"], indent=2), encoding="utf-8")
    (out / "cols.json").write_text(json.dumps(bundle["cols"], ensure_ascii=False), encoding="utf-8")
    ae_cfg = bundle["exp"]["autoencoder"]
    ds = bundle["ds"]
    val_dates = sorted(pd.to_datetime(bundle["val_df"][ds["group_cols"][0]]).dt.strftime("%Y-%m-%d").unique().tolist())
    meta = {
        "window": bundle["exp"]["window"], "hidden": ae_cfg["hidden"], "latent": ae_cfg["latent"],
        "stuck_min_run": bundle["stuck_min_run"], "val_dates": val_dates,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


def load_bundle(tag: str) -> dict:
    """save_bundle()로 저장한 산출물을 불러와 score_all(X)를 쓸 수 있는 묶음으로 되돌린다."""
    import joblib
    import torch
    from torch.utils.data import DataLoader

    from kamp_ad import baseline
    from kamp_ad.dataset import WindowDataset
    from kamp_ad.model import DenseAutoencoder

    folder = MODELS_DIR / tag
    cols = json.loads((folder / "cols.json").read_text(encoding="utf-8"))
    thresholds = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    npz = np.load(folder / "scaler.npz")
    mean, std = npz["mean"], npz["std"]
    iforest_model = joblib.load(folder / "iforest.joblib")
    ae_model = DenseAutoencoder(window=meta["window"], n_features=len(cols), hidden=meta["hidden"], latent=meta["latent"])
    ae_model.load_state_dict(torch.load(folder / "ae.pt", map_location="cpu"))
    ae_model.eval()
    device = "cpu"

    def score_all(X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for variant, (feature, direction) in RULE_SPECS.items():
            out[variant] = baseline.rule_scores(X, cols.index(feature), direction)
        out["iforest"] = baseline.isolation_forest_scores(iforest_model, baseline.flatten_windows(X))
        loader = DataLoader(WindowDataset(X), batch_size=256)
        out["ae"] = evaluate.reconstruction_errors(ae_model, loader, device)
        return out

    return {
        "cols": cols, "mean": mean, "std": std, "thresholds": thresholds,
        "iforest_model": iforest_model, "ae_model": ae_model, "device": device, "score_all": score_all,
        "stuck_min_run": meta["stuck_min_run"], "val_dates": meta["val_dates"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["rule_temp", "rule_current", "iforest", "ae"], required=True)
    parser.add_argument("--clean", action="store_true", help="cleaning.apply_cleaning 적용")
    args = parser.parse_args()

    cfg = load_config()
    ds, exp = cfg["dataset"], cfg["experiment"]
    if not ds.get("time_col"):
        raise SystemExit("configs/dataset.yaml의 time_col을 먼저 채우세요 (docs/00_data_check.md)")
    set_seed(exp["seed"])
    tag = f"{args.model}{'_clean' if args.clean else ''}_{datetime.now():%m%d_%H%M%S}"

    # 1) 데이터 준비 → 2) 날짜 단위 시간순 분할(로트가 경계에서 안 잘리게) → 3) 학습 구간 통계로 정규화
    df, cols = prepare(cfg, args.clean)
    r = exp["split"]
    ratios = (r["train"], r["val"], r["test"])
    if exp.get("split_unit") == "date":
        train_df, val_df, test_df = split_by_date(df, ds["group_cols"][0], ratios)
    else:
        train_df, val_df, test_df = split.time_ordered_split(df, ds["time_col"], ratios)
    # 정규화 통계는 학습 구간 "정상 로트만"으로 구한다(D-017, fit_models()와 동일 기본값).
    if ds.get("label_col"):
        scaler_rows = train_df[train_df[ds["label_col"]] == ds["normal_label"]]
    else:
        scaler_rows = train_df
    mean, std = split.fit_scaler(scaler_rows[cols].to_numpy(dtype=float))

    # 4) 로트별 윈도 → 학습은 정상 윈도만 (윈도를 먼저 만든 뒤 고른다)
    X_tr, y_tr, _, _ = to_windows(train_df, cols, mean, std, ds, exp)
    X_va, y_va, t_va, k_va = to_windows(val_df, cols, mean, std, ds, exp)
    X_te, y_te, t_te, k_te = to_windows(test_df, cols, mean, std, ds, exp)
    if y_tr is not None:
        X_tr = X_tr[y_tr == 0]
    print(f"센서 {len(cols)}개 · 로트 수 — 학습(정상) {len(X_tr):,} / 검증 {len(X_va):,} / 시험 {len(X_te):,}")
    if y_va is not None:
        print(f"이상 로트 — 검증 {int(y_va.sum()):,} / 시험 {int(y_te.sum()):,}")
        if y_va.sum() == 0 or y_te.sum() == 0:
            print("[주의] 검증 또는 시험 구간에 이상이 없음 → 분할 비율 조정 필요 (docs/02_method_notes.md 1절)")

    # 5) 모델 학습·점수 (윈도 단위)
    if args.model in RULE_SPECS:
        s_va, s_te, extra = score_rule(args.model, X_va, X_te, cols, exp)
    elif args.model == "iforest":
        s_va, s_te, extra = score_iforest(X_tr, X_va, X_te, exp)
    else:
        s_va, s_te, extra = score_autoencoder(X_tr, X_va, X_te, exp, len(cols), tag)

    # 5b) 로트 단위로 모은다 (평가 단위 = 로트, D-004). window==stride==로트 길이면 1:1이라 영향 없음.
    if exp.get("eval_unit") == "lot":
        s_va, y_va, _, k_va = aggregate_to_lot(s_va, y_va, t_va, k_va)
        s_te, y_te, t_te, k_te = aggregate_to_lot(s_te, y_te, t_te, k_te)

    # 6) 임계값은 검증 구간에서
    th_cfg = exp["threshold"]
    if th_cfg["method"] == "f1" and y_va is not None:
        threshold = evaluate.choose_threshold(s_va, method="f1", val_labels=y_va)
    else:
        normal_va = s_va[y_va == 0] if y_va is not None else s_va
        threshold = evaluate.choose_threshold(normal_va, method="quantile", q=th_cfg["q"])

    # 7) 평가 — 시험 구간은 여기서 한 번만
    metrics: dict = {"tag": tag, "model": args.model, "clean": args.clean, "sensor_cols": cols,
                     "threshold": float(threshold)}
    if y_va is not None:
        metrics["val"] = evaluate.compute_metrics(y_va, s_va, threshold)
        metrics["test"] = evaluate.compute_metrics(y_te, s_te, threshold)
    metrics.update(extra)

    # 8) 저장
    out = RESULTS_DIR / f"run_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    lot_cols = {f"lot_{c}": [k[i] for k in k_te] for i, c in enumerate(ds["group_cols"])}
    pd.DataFrame(
        {
            "end_time": t_te,
            **lot_cols,
            "score": s_te,
            "label": y_te if y_te is not None else np.nan,
            "pred": (s_te >= threshold).astype(int),
            "threshold": float(threshold),
        }
    ).to_parquet(out / "scores_test.parquet", index=False)

    row = {"tag": tag, "model": args.model, "clean": args.clean, "window": exp["window"],
           "stride": exp["stride"], "threshold": float(threshold)}
    for part in ("val", "test"):
        for key in ("pr_auc", "f1", "precision", "recall"):
            row[f"{part}_{key}"] = metrics.get(part, {}).get(key)
    runs = RESULTS_DIR / "runs.csv"
    pd.DataFrame([row]).to_csv(runs, mode="a", header=not runs.exists(), index=False)

    print(json.dumps({k: metrics.get(k) for k in ("threshold", "val", "test")}, ensure_ascii=False, indent=2, default=str))
    print(f"저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
