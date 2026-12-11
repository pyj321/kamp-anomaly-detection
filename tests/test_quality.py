"""quality.py, load.py (준비된 코드) 동작 확인"""
import numpy as np
import pandas as pd
import pytest

from kamp_ad.load import normalize_columns
from kamp_ad.quality import constant_run_share, label_profile, longest_constant_run, time_profile


def test_normalize_columns_handles_korean_and_duplicates():
    cols, mapping = normalize_columns(["Temp (C)", "온도", "Temp (C)", "1st"])
    assert cols == ["temp_c", "col_02", "temp_c_2", "c_1st"]
    assert mapping["original"].tolist()[1] == "온도"


def test_longest_constant_run_counts_stuck_values():
    assert longest_constant_run(pd.Series([1, 2, 2, 2, 2, 3, np.nan, 3, 3])) == 4


def test_constant_run_share():
    s = pd.Series([1] * 6 + [2, 3, 4, 5])
    assert constant_run_share(s, min_run=5) == pytest.approx(0.6)


def test_time_profile_finds_gap():
    t = list(pd.date_range("2024-01-01", periods=10, freq="min")) + [pd.Timestamp("2024-01-01 00:19")]
    prof = time_profile(pd.DataFrame({"t": t}), "t", gap_factor=3)
    assert prof["n_gaps"] == 1
    assert prof["median_interval"] == pd.Timedelta(minutes=1)


def test_label_profile_counts_segments():
    prof = label_profile(pd.DataFrame({"y": [0, 1, 1, 0, 0, 1, 0]}), "y", normal_label=0)
    assert prof["n_segments"] == 2
    assert prof["anomaly_rows"] == 3
