-- 품질 점검 쿼리 템플릿
-- 실제 컬럼 이름으로 바꿔서 쓴다: measured_at(시간), temperature(센서 예시), label(라벨)
-- Python 쪽 make quality와 같은 내용을 SQL로 확인하는 용도. 보고서에 "SQL로도 검증"을 넣을 수 있다.

-- 1) 행 수와 기간
SELECT count(*) AS n_rows, min(measured_at) AS start_at, max(measured_at) AS end_at
FROM raw.sensor_readings;

-- 2) 같은 시점 중복
SELECT measured_at, count(*) AS n
FROM raw.sensor_readings
GROUP BY measured_at
HAVING count(*) > 1
ORDER BY n DESC
LIMIT 20;

-- 3) 측정 간격 분포와 큰 누락 (간격 중앙값의 3배 초과)
WITH d AS (
    SELECT measured_at,
           measured_at - lag(measured_at) OVER (ORDER BY measured_at) AS gap
    FROM raw.sensor_readings
), med AS (
    SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM gap)) AS med_sec
    FROM d WHERE gap IS NOT NULL
)
SELECT d.measured_at, d.gap
FROM d, med
WHERE extract(epoch FROM d.gap) > 3 * med.med_sec
ORDER BY d.gap DESC
LIMIT 20;

-- 4) 컬럼별 결측률 (센서마다 한 줄씩 늘려 쓴다)
SELECT
    avg((temperature IS NULL)::int) AS temperature_null_rate
    -- , avg((ph IS NULL)::int) AS ph_null_rate
FROM raw.sensor_readings;

-- 5) 고착 구간: 같은 값이 연속으로 이어진 구간 (gaps-and-islands)
WITH s AS (
    SELECT measured_at, temperature,
           CASE WHEN temperature IS DISTINCT FROM lag(temperature) OVER (ORDER BY measured_at)
                THEN 1 ELSE 0 END AS is_change
    FROM raw.sensor_readings
), g AS (
    SELECT *, sum(is_change) OVER (ORDER BY measured_at) AS run_id
    FROM s
)
SELECT run_id, min(measured_at) AS run_start, max(measured_at) AS run_end,
       count(*) AS run_rows, max(temperature) AS value
FROM g
WHERE temperature IS NOT NULL
GROUP BY run_id
HAVING count(*) >= 30
ORDER BY run_rows DESC
LIMIT 20;

-- 6) 범위 이탈 (mart.sensor_meta에 유효 범위를 넣은 뒤)
SELECT count(*) AS n_out_of_range
FROM raw.sensor_readings r
JOIN mart.sensor_meta m ON m.sensor_code = 'temperature'
WHERE r.temperature < m.valid_min OR r.temperature > m.valid_max;

-- 7) 라벨 분포와 이상 구간 수
WITH l AS (
    SELECT measured_at, label,
           CASE WHEN label <> 0 AND coalesce(lag(label) OVER (ORDER BY measured_at), 0) = 0
                THEN 1 ELSE 0 END AS segment_start
    FROM raw.sensor_readings
)
SELECT count(*) FILTER (WHERE label <> 0) AS anomaly_rows,
       avg((label <> 0)::int)              AS anomaly_share,
       sum(segment_start)                  AS anomaly_segments
FROM l;
