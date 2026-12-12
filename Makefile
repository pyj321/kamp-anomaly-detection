PY ?= python

.PHONY: help setup db-up db-down schema inspect load load-nodb quality test rule-temp rule-current baseline train compare-clean stress variant-check score replay figures report-pdf robustness

help:
	@echo "setup         가상환경 + 패키지 설치"
	@echo "db-up/db-down PostgreSQL 켜기/끄기 (Docker)"
	@echo "schema        sql/01_schema.sql 적용"
	@echo "inspect       원본 구조 훑어보기"
	@echo "load          원본 → parquet + PostgreSQL   (load-nodb: parquet만)"
	@echo "quality       품질 점검 리포트"
	@echo "test          테스트 실행"
	@echo "rule-temp     규칙 기준선 (로트 평균 온도)"
	@echo "rule-current  규칙 기준선 (로트 평균 전류)"
	@echo "baseline      IsolationForest 실험"
	@echo "train         오토인코더 실험"
	@echo "compare-clean 품질 처리 규칙 적용 후 오토인코더 실험"
	@echo "stress        합성 이상 스트레스 테스트 (유형×크기×모델 탐지율)"
	@echo "variant-check 오토인코더 변형 실험 (정규화·점수 집계 방식 비교)"
	@echo "score         하루치 점수 매기기 (DAY=2021-10-27)"
	@echo "replay        라벨 없는 재생 모니터링 (날짜별 기준 점검 신호)"
	@echo "figures       보고서 그림 다시 그리기 (지금 기본값 기준)"
	@echo "report-pdf    reports/report.md를 reports/report.pdf로 변환"
	@echo "robustness    F1 1.0 점검 (겹침·신뢰구간·롤링·임계값·전조)"

setup:
	python3 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -e ".[dev]"

db-up:
	docker compose up -d

db-down:
	docker compose down

schema:
	docker compose exec -T db sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"' < sql/01_schema.sql

inspect:
	$(PY) -m kamp_ad.load inspect

load:
	$(PY) -m kamp_ad.load run

load-nodb:
	$(PY) -m kamp_ad.load run --no-db

quality:
	$(PY) -m kamp_ad.quality

test:
	$(PY) -m pytest -q

rule-temp:
	$(PY) scripts/run_experiment.py --model rule_temp

rule-current:
	$(PY) scripts/run_experiment.py --model rule_current

baseline:
	$(PY) scripts/run_experiment.py --model iforest

train:
	$(PY) scripts/run_experiment.py --model ae

compare-clean:
	$(PY) scripts/run_experiment.py --model ae --clean

stress:
	$(PY) scripts/stress_test.py

variant-check:
	$(PY) scripts/variant_check.py

score:
	$(PY) scripts/score_day.py --day $(DAY)

replay:
	$(PY) scripts/score_day.py --replay

figures:
	$(PY) scripts/make_figures.py

report-pdf:
	$(PY) scripts/make_report_pdf.py

robustness:
	$(PY) scripts/robustness_check.py
