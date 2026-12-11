"""적재된 데이터 품질 점검 → reports/quality_report.md, results/quality_columns.csv

    python -m kamp_ad.quality

보는 것: 컬럼별 결측·고착(같은 값 연속)·상수 여부, 시간 중복·누락, 라벨 분포·이상 구간 수.
결과를 보고 처리 규칙은 cleaning.py에서 직접 정한다.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from kamp_ad.config import READINGS_PARQUET, REPORTS_DIR, RESULTS_DIR, ROOT, load_config, sensor_columns


# ---------------------------------------------------------------- 컬럼

def _run_ids(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    valid = s.notna()
    change = s.ne(s.shift()) | ~valid
    return change.cumsum(), valid


def longest_constant_run(s: pd.Series) -> int:
    """같은 값이 연속으로 이어진 가장 긴 길이(행). 결측은 끊김으로 본다."""
    if s.empty:
        return 0
    run_id, valid = _run_ids(s)
    lengths = run_id[valid].value_counts()
    return int(lengths.max()) if not lengths.empty else 0


def constant_run_share(s: pd.Series, min_run: int) -> float:
    """min_run행 이상 같은 값이 이어진 구간에 속한 행의 비율 (센서 고착 의심)."""
    if s.empty:
        return 0.0
    run_id, valid = _run_ids(s)
    ids = run_id[valid]
    sizes = ids.map(ids.value_counts())
    return float((sizes >= min_run).sum() / len(s))


def column_profile(df: pd.DataFrame, cols: list[str], min_run: int) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        rows.append(
            {
                "column": c,
                "null_rate": float(s.isna().mean()),
                "n_unique": int(s.nunique(dropna=True)),
                "min": s.min(),
                "max": s.max(),
                "mean": s.mean(),
                "std": s.std(),
                "zero_share": float((s == 0).mean()),
                "longest_run": longest_constant_run(s),
                "stuck_share": constant_run_share(s, min_run),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 시간·라벨

def time_profile(df: pd.DataFrame, time_col: str, gap_factor: float = 3) -> dict[str, Any]:
    t = pd.to_datetime(df[time_col], errors="coerce")
    out: dict[str, Any] = {
        "n_rows": int(len(t)),
        "n_unparsed": int(t.isna().sum()),
        "start": t.min(),
        "end": t.max(),
        "is_sorted": bool(t.dropna().is_monotonic_increasing),
        "n_duplicated": int(t.dropna().duplicated().sum()),
    }
    diffs = t.dropna().sort_values().diff().dropna()
    diffs = diffs[diffs > pd.Timedelta(0)]
    if diffs.empty:
        out.update(median_interval=None, n_gaps=0, max_gap=None, gap_examples=[])
        return out
    median = diffs.median()
    gaps = diffs[diffs > gap_factor * median]
    sorted_t = t.dropna().sort_values()
    examples = []
    for idx in gaps.sort_values(ascending=False).head(5).index:
        pos = sorted_t.index.get_loc(idx)
        examples.append((sorted_t.iloc[pos - 1], sorted_t.loc[idx], diffs.loc[idx]))
    out.update(median_interval=median, n_gaps=int(len(gaps)), max_gap=gaps.max() if len(gaps) else None,
               gap_examples=examples)
    return out


def lot_label_profile(df: pd.DataFrame, label_col: str, group_cols: list[str], normal_label: Any = 0) -> dict[str, Any]:
    """로트(group_cols) 단위 이상 비율. 행 단위 label_profile과 달리 '로트 개수'로 센다 (평가 단위와 맞춤, D-004)."""
    lot = df.groupby(group_cols)[label_col].max()
    is_anom = (lot != normal_label) & lot.notna()
    return {
        "n_lots": int(len(lot)),
        "n_anomaly_lots": int(is_anom.sum()),
        "anomaly_lot_share": float(is_anom.mean()),
    }


def label_profile(df: pd.DataFrame, label_col: str, normal_label: Any = 0) -> dict[str, Any]:
    y = df[label_col]
    is_anom = (y != normal_label) & y.notna()
    starts = is_anom & ~is_anom.shift(fill_value=False)
    seg_id = starts.cumsum().where(is_anom)
    seg_lengths = seg_id.dropna().value_counts()
    return {
        "value_counts": y.value_counts(dropna=False).to_dict(),
        "anomaly_rows": int(is_anom.sum()),
        "anomaly_share": float(is_anom.mean()),
        "n_segments": int(starts.sum()),
        "segment_len_min": int(seg_lengths.min()) if len(seg_lengths) else 0,
        "segment_len_median": float(seg_lengths.median()) if len(seg_lengths) else 0.0,
        "segment_len_max": int(seg_lengths.max()) if len(seg_lengths) else 0,
    }


# ---------------------------------------------------------------- 리포트

def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


def flags(profile: pd.DataFrame) -> list[str]:
    out = []
    for _, r in profile.iterrows():
        if r["n_unique"] <= 1:
            out.append(f"`{r['column']}`: 값이 하나뿐(상수) → 모델 입력에서 뺄 후보")
            continue
        if r["null_rate"] > 0.05:
            out.append(f"`{r['column']}`: 결측 {r['null_rate']:.1%} → 처리 방식 결정 필요")
        if r["stuck_share"] > 0.10:
            out.append(f"`{r['column']}`: 고착 의심 구간 비율 {r['stuck_share']:.1%} (최장 {r['longest_run']:,}행)")
    return out


def render(cfg: dict, profile: pd.DataFrame, tprof: dict | None, lprof: dict | None, lot_lprof: dict | None = None) -> str:
    q = cfg["quality"]
    parts = [
        "# 데이터 품질 점검 리포트",
        "",
        f"> 생성 {datetime.now():%Y-%m-%d %H:%M} · `python -m kamp_ad.quality` · 고착 기준 {q['stuck_min_run']}행 · "
        f"시간 누락 기준 간격 중앙값의 {q['gap_factor']}배",
        "",
        "## 판단이 필요한 항목",
        "",
    ]
    items = flags(profile)
    if tprof and tprof.get("n_gaps"):
        items.append(f"시간 누락 {tprof['n_gaps']:,}곳 (최대 {tprof['max_gap']}) → 윈도가 누락을 넘지 않게 할지 결정")
    if tprof and tprof.get("n_duplicated"):
        items.append(f"같은 시점 중복 {tprof['n_duplicated']:,}행 → 설비가 섞였는지, 중복 적재인지 확인")
    if tprof and not tprof.get("is_sorted", True):
        items.append("원본 시간 순서가 뒤섞여 있음 (적재 시 정렬함)")
    parts += [f"- {i}" for i in items] or ["- 없음"]
    parts += ["", "## 시간", ""]
    if tprof:
        keys = ["n_rows", "n_unparsed", "start", "end", "is_sorted", "n_duplicated", "median_interval", "n_gaps", "max_gap"]
        parts.append(md_table(pd.DataFrame({"항목": keys, "값": [tprof.get(k) for k in keys]})))
        if tprof.get("gap_examples"):
            parts += ["", "큰 누락 예시 (앞 시점 → 다음 시점, 간격)", ""]
            parts += [f"- {a} → {b} ({d})" for a, b, d in tprof["gap_examples"]]
    else:
        parts.append("time_col이 설정되지 않음 (configs/dataset.yaml)")
    parts += ["", "## 라벨 (행 단위)", ""]
    if lprof:
        keys = ["anomaly_rows", "anomaly_share", "n_segments", "segment_len_min", "segment_len_median", "segment_len_max"]
        parts.append(md_table(pd.DataFrame({"항목": keys, "값": [lprof[k] for k in keys]})))
        parts += ["", f"값 분포: {lprof['value_counts']}"]
    else:
        parts.append("label_col이 설정되지 않음 (라벨이 없으면 docs/00_data_check.md의 결정 규칙 확인)")
    parts += ["", "## 라벨 (로트 단위 — 평가 단위와 일치, D-004)", ""]
    if lot_lprof:
        keys = ["n_lots", "n_anomaly_lots", "anomaly_lot_share"]
        parts.append(md_table(pd.DataFrame({"항목": keys, "값": [lot_lprof[k] for k in keys]})))
        parts.append("\n※ 위 '행 단위' 이상 구간 수는 인접한 이상 로트가 한 세그먼트로 합쳐질 수 있어 로트 개수와 다를 수 있다.")
    else:
        parts.append("group_cols이 설정되지 않음")
    parts += ["", "## 센서 컬럼", "", md_table(profile), ""]
    return "\n".join(parts)


def main() -> None:
    cfg = load_config()
    ds, q = cfg["dataset"], cfg["quality"]
    if not READINGS_PARQUET.exists():
        raise SystemExit("data/interim/readings.parquet이 없음. make load(또는 make load-nodb)를 먼저")
    df = pd.read_parquet(READINGS_PARQUET)
    cols = sensor_columns(df, cfg)
    profile = column_profile(df, cols, q["stuck_min_run"])
    tprof = time_profile(df, ds["time_col"], q["gap_factor"]) if ds.get("time_col") else None
    lprof = label_profile(df, ds["label_col"], ds.get("normal_label", 0)) if ds.get("label_col") else None
    lot_lprof = (
        lot_label_profile(df, ds["label_col"], ds["group_cols"], ds.get("normal_label", 0))
        if ds.get("label_col") and ds.get("group_cols")
        else None
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = REPORTS_DIR / "quality_report.md"
    report.write_text(render(cfg, profile, tprof, lprof, lot_lprof), encoding="utf-8")
    profile.to_csv(RESULTS_DIR / "quality_columns.csv", index=False, encoding="utf-8-sig")
    print(f"리포트: {report.relative_to(ROOT)} (센서 {len(cols)}개, {len(df):,}행)")


if __name__ == "__main__":
    main()
