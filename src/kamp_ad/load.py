"""KAMP 원본 CSV → data/interim/readings.parquet (+ PostgreSQL raw 스키마).

    python -m kamp_ad.load inspect          원본 구조 훑어보기 (설정을 채우기 전)
    python -m kamp_ad.load run              parquet + PostgreSQL 적재
    python -m kamp_ad.load run --no-db      parquet만
"""
from __future__ import annotations

import argparse
import glob
import io
import re
import warnings
from pathlib import Path

import pandas as pd

from kamp_ad.config import COLUMN_MAP_CSV, READINGS_PARQUET, ROOT, database_url, load_config

ENCODINGS = ("utf-8-sig", "cp949", "euc-kr")
PG_TYPES = {"i": "BIGINT", "u": "BIGINT", "f": "DOUBLE PRECISION", "b": "BOOLEAN", "M": "TIMESTAMP"}


# ---------------------------------------------------------------- 읽기

def read_csv_auto(path: Path, encoding: str = "auto") -> tuple[pd.DataFrame, str]:
    """인코딩을 모르면 utf-8 → cp949 → euc-kr 순으로 시도한다 (국내 제조 데이터는 cp949가 흔하다)."""
    candidates = ENCODINGS if encoding == "auto" else (encoding,)
    last_error: Exception | None = None
    for enc in candidates:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False), enc
        except UnicodeDecodeError as e:
            last_error = e
    raise ValueError(f"{path.name}: 인코딩을 판별하지 못함 ({last_error})")


def raw_files(cfg: dict) -> list[Path]:
    pattern = cfg["dataset"]["raw_glob"]
    files = sorted(Path(p) for p in glob.glob(str(ROOT / pattern), recursive=True))
    if not files:
        raise FileNotFoundError(f"원본 파일이 없음: {pattern} (KAMP 파일을 data/raw/에 넣었는지 확인)")
    return files


# ---------------------------------------------------------------- 컬럼 이름

def to_snake(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()


def normalize_columns(columns) -> tuple[list[str], pd.DataFrame]:
    """컬럼 이름을 ASCII snake_case로 바꾼다.

    한글처럼 바꾸면 비는 이름은 col_01처럼 번호를 붙이고, 원래 이름은 매핑표로 남긴다.
    숫자로 시작하면 c_를 붙이고, 겹치면 _2, _3을 붙인다.
    """
    new: list[str] = []
    seen: dict[str, int] = {}
    for i, col in enumerate(columns, start=1):
        s = to_snake(col) or f"col_{i:02d}"
        if s[0].isdigit():
            s = f"c_{s}"
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
        else:
            seen[s] = 1
        new.append(s)
    mapping = pd.DataFrame({"original": [str(c) for c in columns], "normalized": new})
    return new, mapping


# ---------------------------------------------------------------- 시간·라벨

AMPM_MAP = {"오전": "AM", "오후": "PM"}


def parse_ampm_datetime(date: pd.Series, time: pd.Series) -> pd.Series:
    """'오후 4:26:43.0'(날짜 없음) + 날짜('2021-09-10') → datetime.

    형식이 고정돼 있어 추론하지 않는다: 오전/오후를 AM/PM으로 바꾼 뒤
    '%Y-%m-%d %p %I:%M:%S.%f'로 바로 파싱. 못 바꾸면 NaT.
    """
    t = time.astype(str)
    for ko, en in AMPM_MAP.items():
        t = t.str.replace(ko, en, regex=False)
    combined = date.astype(str).str.strip() + " " + t.str.strip()
    return pd.to_datetime(combined, format="%Y-%m-%d %p %I:%M:%S.%f", errors="coerce")


def read_error_lot_list(path: Path) -> set[tuple[str, int]]:
    """와이드 포맷 에러리스트(첫 컬럼=날짜, 나머지 컬럼=이상 로트 번호, 빈칸 많음) → {(날짜, 로트번호)}."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    date_col = raw.columns[0]
    pairs: set[tuple[str, int]] = set()
    for _, row in raw.iterrows():
        d = str(row[date_col]).strip()
        for c in raw.columns[1:]:
            v = row[c]
            if pd.notna(v):
                pairs.add((d, int(float(v))))
    return pairs


def attach_labels(data: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """configs/dataset.yaml의 labels 설정으로 (date, process) 라벨(0/1)을 붙인다. 설정이 없으면 그대로 반환."""
    lab_cfg = cfg["dataset"].get("labels")
    if not lab_cfg:
        return data
    path = Path(lab_cfg["path"])
    if not path.is_absolute():
        path = ROOT / path
    pairs = read_error_lot_list(path)
    date_col, lot_col, out_col = lab_cfg["date_col"], lab_cfg["lot_col"], lab_cfg["out_col"]
    keys = list(zip(data[date_col].astype(str), data[lot_col].astype(int)))
    data[out_col] = [1 if k in pairs else 0 for k in keys]
    missing = pairs - set(keys)
    if missing:
        print(f"[주의] 라벨에는 있지만 센서 데이터에 없는 (날짜,로트) {len(missing)}건: {sorted(missing)[:5]}")
    return data


# ---------------------------------------------------------------- 훑어보기

def guess_time_columns(df: pd.DataFrame) -> list[str]:
    found = []
    for col in df.columns:
        s = df[col].dropna()
        if s.empty or pd.api.types.is_numeric_dtype(s):
            continue
        sample = s.astype(str).head(200)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.9:
            found.append(col)
    return found


def guess_label_columns(df: pd.DataFrame, max_values: int = 5) -> list[str]:
    return [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= max_values]


def renamed_columns(columns, cfg: dict) -> list[str]:
    """configs/dataset.yaml의 rename(원래 이름 → 쓸 이름)을 먼저 적용한다. 한글 컬럼명을 읽기 좋게 바꿀 때."""
    rename = cfg["dataset"].get("rename") or {}
    return [rename.get(str(c), str(c)) for c in columns]


def inspect(cfg: dict) -> None:
    for path in raw_files(cfg):
        df, enc = read_csv_auto(path, cfg["dataset"].get("encoding", "auto"))
        normalized, _ = normalize_columns(renamed_columns(df.columns, cfg))
        print(f"\n=== {path.relative_to(ROOT)}  rows={len(df):,}  cols={df.shape[1]}  encoding={enc}")
        summary = pd.DataFrame(
            {
                "normalized": normalized,
                "dtype": df.dtypes.astype(str).to_numpy(),
                "null_%": (df.isna().mean() * 100).round(2).to_numpy(),
                "n_unique": df.nunique().to_numpy(),
                "example": df.iloc[0].astype(str).str.slice(0, 30).to_numpy() if len(df) else None,
            },
            index=[str(c) for c in df.columns],
        )
        print(summary.to_string())
        name_of = dict(zip(df.columns, normalized))
        times = [name_of[c] for c in guess_time_columns(df)]
        labels = [name_of[c] for c in guess_label_columns(df)]
        print("시간 컬럼 후보:", times or "없음")
        print("라벨 컬럼 후보 (값 종류 2~5개):", labels or "없음")


# ---------------------------------------------------------------- 적재

def build_frame(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = cfg["dataset"]
    frames, maps = [], []
    for path in raw_files(cfg):
        df, enc = read_csv_auto(path, ds.get("encoding", "auto"))
        original = [str(c) for c in df.columns]
        cols, mapping = normalize_columns(renamed_columns(original, cfg))
        mapping["original"] = original
        df.columns = cols
        df["source_file"] = path.name
        mapping["source_file"] = path.name
        mapping["encoding"] = enc
        frames.append(df)
        maps.append(mapping)
        print(f"읽음: {path.name} ({len(df):,}행, {enc})")
    data = pd.concat(frames, ignore_index=True)
    column_map = pd.concat(maps, ignore_index=True)

    dt_cfg = ds.get("datetime")
    if dt_cfg:
        out_col = dt_cfg["out_col"]
        data[out_col] = parse_ampm_datetime(data[dt_cfg["date_col"]], data[dt_cfg["ampm_time_col"]])
        bad = int(data[out_col].isna().sum())
        if bad:
            print(f"[주의] 날짜+시간 파싱 실패 {bad:,}행 (NaT로 둠)")

    time_col = ds.get("time_col")
    if time_col:
        if time_col not in data.columns:
            raise KeyError(f"time_col '{time_col}'이 없음. column_map.csv의 normalized 이름인지 확인")
        data[time_col] = pd.to_datetime(data[time_col], errors="coerce")
        bad = int(data[time_col].isna().sum())
        if bad:
            print(f"[주의] 시간으로 바꾸지 못한 값 {bad:,}행 (NaT로 둠)")
        data = data.sort_values(time_col, kind="stable").reset_index(drop=True)
    return data, column_map


def ddl_for(df: pd.DataFrame, qualified_table: str) -> str:
    cols = [f'    "{name}" {PG_TYPES.get(dtype.kind, "TEXT")}' for name, dtype in df.dtypes.items()]
    return f"CREATE TABLE {qualified_table} (\n" + ",\n".join(cols) + "\n)"


def write_postgres(df: pd.DataFrame, table: str, url: str, chunk_rows: int = 200_000) -> None:
    """테이블을 새로 만들고 COPY로 넣은 뒤, DB 행 수와 원본 행 수를 대조한다."""
    import psycopg

    schema, name = table.split(".", 1) if "." in table else ("public", table)
    qualified = f'"{schema}"."{name}"'
    columns = ", ".join(f'"{c}"' for c in df.columns)
    with psycopg.connect(url) as conn:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            cur.execute(f"DROP TABLE IF EXISTS {qualified}")
            cur.execute(ddl_for(df, qualified))
            for start in range(0, len(df), chunk_rows):
                buf = io.StringIO()
                df.iloc[start : start + chunk_rows].to_csv(buf, index=False, header=False)
                with cur.copy(f"COPY {qualified} ({columns}) FROM STDIN WITH (FORMAT csv)") as copy:
                    copy.write(buf.getvalue())
            cur.execute(f"SELECT count(*) FROM {qualified}")
            db_rows = cur.fetchone()[0]
        conn.commit()
    if db_rows != len(df):
        raise RuntimeError(f"행 수 불일치: DB {db_rows:,} / 원본 {len(df):,}")
    print(f"PostgreSQL {table}: {db_rows:,}행 적재 (원본과 일치)")


def run(cfg: dict, to_db: bool = True) -> pd.DataFrame:
    data, column_map = build_frame(cfg)
    data = attach_labels(data, cfg)
    READINGS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(READINGS_PARQUET, index=False)
    column_map.to_csv(COLUMN_MAP_CSV, index=False, encoding="utf-8-sig")
    print(f"parquet 저장: {READINGS_PARQUET.relative_to(ROOT)} ({len(data):,}행, {data.shape[1]}열)")
    print(f"컬럼 매핑표: {COLUMN_MAP_CSV.relative_to(ROOT)}")
    if not to_db:
        return data
    url = database_url()
    if not url:
        print("DATABASE_URL이 없어 DB 적재는 건너뜀 (.env 확인)")
        return data
    write_postgres(data, cfg["dataset"]["table"], url)
    return data


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect", help="원본 구조 훑어보기")
    run_p = sub.add_parser("run", help="parquet(+DB) 적재")
    run_p.add_argument("--no-db", action="store_true", help="PostgreSQL 적재를 건너뛴다")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.cmd == "inspect":
        inspect(cfg)
    else:
        run(cfg, to_db=not args.no_db)


if __name__ == "__main__":
    main()
