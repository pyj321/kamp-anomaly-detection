"""load.py 준비 구역 — 오전/오후 시간 파싱, 라벨 붙이기 완료 기준"""
import pandas as pd

from kamp_ad.load import attach_labels, parse_ampm_datetime, read_error_lot_list


def test_parse_ampm_datetime_pm():
    out = parse_ampm_datetime(pd.Series(["2021-09-10"]), pd.Series(["오후 4:26:43.0"]))
    assert out.iloc[0] == pd.Timestamp("2021-09-10 16:26:43.0")


def test_parse_ampm_datetime_am():
    out = parse_ampm_datetime(pd.Series(["2021-09-10"]), pd.Series(["오전 8:05:01.5"]))
    assert out.iloc[0] == pd.Timestamp("2021-09-10 08:05:01.5")


def test_parse_ampm_datetime_bad_value_is_nat():
    out = parse_ampm_datetime(pd.Series(["2021-09-10"]), pd.Series(["모름"]))
    assert out.isna().all()


def test_read_error_lot_list_ignores_blanks(tmp_path):
    p = tmp_path / "error_lot_list.csv"
    p.write_text("0,1,2\n2021-09-06,32.0,33.0\n2021-09-07,,\n", encoding="utf-8-sig")
    assert read_error_lot_list(p) == {("2021-09-06", 32), ("2021-09-06", 33)}


def test_attach_labels_marks_only_listed_lots(tmp_path):
    p = tmp_path / "error_lot_list.csv"
    p.write_text("0,1\n2021-09-06,2\n", encoding="utf-8-sig")
    data = pd.DataFrame({"date": ["2021-09-06", "2021-09-06", "2021-09-07"], "process": [1, 2, 1]})
    cfg = {"dataset": {"labels": {"path": str(p), "date_col": "date", "lot_col": "process", "out_col": "label"}}}
    out = attach_labels(data, cfg)
    assert out["label"].tolist() == [0, 1, 0]


def test_attach_labels_without_config_is_noop():
    data = pd.DataFrame({"date": ["2021-09-06"], "process": [1]})
    assert attach_labels(data, {"dataset": {}}).equals(data)
