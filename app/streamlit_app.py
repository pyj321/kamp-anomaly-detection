"""실험 결과 화면 (선택). 실행: make app  (= streamlit run app/streamlit_app.py)

results/run_*/의 시험 구간 이상 점수 추이, 임계값, 실제 이상, 지표를 보여 준다.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"

st.set_page_config(page_title="설비 센서 이상탐지", layout="wide")
st.title("설비 센서 이상탐지 — 실험 결과")

runs = sorted((p for p in RESULTS.glob("run_*") if (p / "scores_test.parquet").exists()), reverse=True)
if not runs:
    st.info("results/에 실험 결과가 없습니다. `make baseline` 또는 `make train`을 먼저 실행하세요.")
    st.stop()

run = st.sidebar.selectbox("실험", runs, format_func=lambda p: p.name.removeprefix("run_"))
scores = pd.read_parquet(run / "scores_test.parquet")
metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
test_m = metrics.get("test") or {}

cols = st.columns(4)
for col, key in zip(cols, ["pr_auc", "f1", "precision", "recall"]):
    value = test_m.get(key)
    col.metric(key.upper(), "-" if value is None else f"{value:.3f}")

threshold = float(scores["threshold"].iloc[0])
st.caption(f"시험 구간 · 윈도 {len(scores):,}개 · 임계값 {threshold:.4g} · 점수 ≥ 임계값이면 이상")

base = alt.Chart(scores).encode(x=alt.X("end_time:T", title="시간"))
line = base.mark_line(strokeWidth=1).encode(y=alt.Y("score:Q", title="이상 점수"))
rule = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(strokeDash=[4, 4], color="red").encode(
    y="threshold:Q"
)
layers = line + rule
if scores["label"].notna().any():
    actual = base.transform_filter(alt.datum.label == 1).mark_circle(size=25, color="orange").encode(y="score:Q")
    layers = layers + actual
    st.caption("주황 점: 실제 이상 윈도")
st.altair_chart(layers.interactive())

st.subheader("이상으로 판정한 윈도")
st.dataframe(scores[scores["pred"] == 1].sort_values("score", ascending=False).head(200))

runs_csv = RESULTS / "runs.csv"
if runs_csv.exists():
    st.subheader("실험 비교표 (results/runs.csv)")
    st.dataframe(pd.read_csv(runs_csv))
