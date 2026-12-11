"""경로·설정·시드·디바이스. 프로젝트 전체가 경로를 여기서 가져간다."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
CONFIG_PATH = ROOT / "configs" / "dataset.yaml"
READINGS_PARQUET = DATA_INTERIM / "readings.parquet"
COLUMN_MAP_CSV = DATA_INTERIM / "column_map.csv"


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_env(path: Path | str = ROOT / ".env") -> None:
    """.env를 읽어 환경변수로 넣는다. 이미 있는 값은 덮지 않는다."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def database_url() -> str | None:
    load_env()
    return os.environ.get("DATABASE_URL")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def get_device(prefer: str = "auto") -> str:
    """'auto'면 mps(애플 실리콘) → cuda → cpu 순으로 고른다."""
    if prefer != "auto":
        return prefer
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sensor_columns(df, cfg: dict[str, Any]) -> list[str]:
    """설정의 sensor_cols가 비어 있으면 시간·라벨·source_file을 뺀 숫자형 컬럼 전부."""
    ds = cfg["dataset"]
    if ds.get("sensor_cols"):
        return [c for c in ds["sensor_cols"] if c in df.columns]
    exclude = {ds.get("time_col"), ds.get("label_col"), "source_file"}
    return [c for c in df.select_dtypes("number").columns if c not in exclude]
