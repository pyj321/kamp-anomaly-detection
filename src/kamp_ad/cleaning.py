"""품질 리포트를 보고 정한 처리 규칙을 적용한다.

reports/quality_report.md를 읽고 아래를 정한 뒤 구현한다. 정한 내용은 docs/decisions.md D-006에 적는다.

- 상수 컬럼(값이 하나뿐)은 뺄까?
- 고착 구간(같은 값이 오래 이어진 구간)은 결측으로 바꿀까, 그대로 둘까? 그 값이 정상 운전 상태일 수도 있다
- 결측은 앞 값으로 채울까(ffill), 보간할까, 그 구간을 학습에서 뺄까?
- 큰 시간 누락은 어떻게 할까? (예: 누락 지점마다 segment 번호를 붙여 두고, 윈도가 segment를 넘지 않게)
- 물리적으로 불가능한 값(범위 이탈)은 결측으로 바꿀까?

실험: `make train`(처리 전) vs `make compare-clean`(처리 후) → results/runs.csv로 비교
"""
from __future__ import annotations

import pandas as pd


def apply_cleaning(df: pd.DataFrame, cfg: dict, sensor_cols: list[str]) -> pd.DataFrame:
    """처리 규칙을 적용한 새 DataFrame을 돌려준다 (원본 df는 바꾸지 않는다).

    reports/quality_report.md(D-006) 결론: temp·current 둘 다 결측 0, 고착 구간 0
    (stuck_share=0), 상수 컬럼 없음, 분위수로 봐도 물리적으로 이상한 값(0 이하 등) 없음.
    → 뺄 컬럼도, 바꿀 값도 실제로 없다. 그래도 "모델은 결측을 못 받는다"는 보장을 위해
    결측 채우기만 안전장치로 둔다 — 단, 로트(group_cols) 경계를 넘어 다른 로트 값으로
    채우지 않도록 로트 안에서만 ffill/bfill한다 (prepare()의 기본 처리는 전체를 통째로
    ffill/bfill해서 로트 경계를 넘을 수 있다는 점과 다름).
    """
    cleaned = df.copy()
    group_cols = cfg["dataset"].get("group_cols")
    if group_cols:
        cleaned[sensor_cols] = cleaned.groupby(group_cols)[sensor_cols].transform(lambda s: s.ffill().bfill())
    else:
        cleaned[sensor_cols] = cleaned[sensor_cols].ffill().bfill()
    return cleaned
