-- 스키마 설계 (make schema로 적용)
--
-- raw  : 원본을 그대로 담는 층. load.py가 raw.sensor_readings를 만든다 (컬럼은 원본 그대로, snake_case).
-- mart : 분석용 표준 층. 데이터 확인 후 아래 예시를 실제 컬럼에 맞게 고쳐 쓴다.
--
-- 설계 메모
-- - 원본은 "넓은 형태"(시점 한 행에 센서가 열로)일 가능성이 크다. 모델 입력도 넓은 형태가 편하다.
-- - 센서 정보(이름·단위·유효 범위)는 따로 표로 두면 품질 점검(범위 이탈)과 보고서에 바로 쓴다.
-- - 키: 같은 시점·설비가 두 번 들어오지 않게 (설비, 시점)을 기본키로 둔다.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS mart;

-- 센서 메타: 가이드북의 변수 설명을 옮겨 적는다
CREATE TABLE IF NOT EXISTS mart.sensor_meta (
    sensor_code   TEXT PRIMARY KEY,          -- raw 테이블의 컬럼 이름 (normalized)
    sensor_name   TEXT,                      -- 원래 이름 (column_map.csv의 original)
    unit          TEXT,
    valid_min     DOUBLE PRECISION,          -- 물리적으로 가능한 범위 (가이드북·상식 기준)
    valid_max     DOUBLE PRECISION,
    description   TEXT
);

-- 표준 측정 테이블 예시 (센서 열은 실제 컬럼에 맞게 바꾼다)
-- CREATE TABLE IF NOT EXISTS mart.sensor_reading (
--     equipment_id  TEXT        NOT NULL DEFAULT 'eq01',   -- 설비가 하나면 상수
--     measured_at   TIMESTAMP   NOT NULL,
--     temperature   DOUBLE PRECISION,
--     ph            DOUBLE PRECISION,
--     voltage       DOUBLE PRECISION,
--     current       DOUBLE PRECISION,
--     label         SMALLINT,                               -- 0 정상, 1 이상
--     PRIMARY KEY (equipment_id, measured_at)
-- );

-- 이상 점수 결과 (실험 결과를 DB로 남기고 싶을 때)
CREATE TABLE IF NOT EXISTS mart.anomaly_score (
    run_tag       TEXT        NOT NULL,      -- results/run_<태그>
    window_end    TIMESTAMP   NOT NULL,      -- 윈도 마지막 시점
    score         DOUBLE PRECISION NOT NULL,
    threshold     DOUBLE PRECISION NOT NULL,
    pred          SMALLINT    NOT NULL,      -- score >= threshold
    label         SMALLINT,
    PRIMARY KEY (run_tag, window_end)
);
CREATE INDEX IF NOT EXISTS idx_anomaly_score_pred ON mart.anomaly_score (run_tag, pred);
