# KAMP 제조 설비 센서 이상탐지

공장 설비 센서 시계열에서 이상 로트를 찾는 방법 네 가지(로트 요약 규칙 2개, IsolationForest, PyTorch 오토인코더)를 비교하고, 적재·품질 점검·스트레스 테스트·추론 경로까지 한 흐름으로 완성한 개인 학습 프로젝트입니다.

**새로 해 본 영역은 모델 학습과 평가입니다.** 적재·품질 점검은 익숙한 영역이라 빠르게 끝내고, 시간 대부분을 모델과 평가 설계에 썼습니다.

1. **네 방법을 같은 조건으로 비교** — 로트 요약 규칙 2개, IsolationForest, PyTorch 오토인코더를 같은 분할·같은 임계값 규칙으로 맞춰 세웠습니다.
2. **재현율 1.0이 나와 원인부터 확인** — 이상과 정상 로트가 약 43℃ 차이로 한 번도 겹치지 않고, 날짜를 다르게 나누면 오탐 순위가 바뀌며, 임계값을 정상과 이상의 중간에 두면 오탐이 0이 됩니다.
3. **합성 이상으로 다시 비교** — 아는 방향의 작은 변화는 규칙이, 반대 방향 변화는 모델만 잡았습니다.
4. **운영 4단계와 버그 차단** — 품질 게이트 → 규칙 → 모델 → 설명으로 판정하고, 결측 로트가 "정상"으로 조용히 통과하던 버그를 찾아 막았습니다.

- **결과 시각화 페이지**: https://pyj321.github.io/kamp-anomaly-detection/ · **결과 보고서**: [reports/report.md](reports/report.md)
- 데이터: KAMP 제조AI데이터셋 「장비이상 조기탐지 AI 데이터셋」 — 전기도금 베이킹 공정 열풍건조 설비, 온도·전류 센서
- 계획: [PLAN.md](PLAN.md) · 데이터 확인: [docs/00_data_check.md](docs/00_data_check.md) · 방법 원칙: [docs/02_method_notes.md](docs/02_method_notes.md)
- 기록: [docs/decisions.md](docs/decisions.md) (결정) · [docs/worklog.md](docs/worklog.md) (작업)

## 결과 요약

시험 구간(344로트, 이상 20개) 기준. 네 방법 다 재현율 1.0(놓친 이상 0건) — 차이는 오탐 수에서 난다. **이 표는 하나의 분할(기본 분할) 결과다** — 날짜 기준으로 분할을 바꾸면 순위가 뒤집힌다.

| 방법 | F1 | 정밀도 | 재현율 | 예측(TP+FP) |
|---|---|---|---|---|
| 규칙 — 로트 평균 온도 | 1.000 | 1.000 | 1.0 | 20(20+0) |
| 규칙 — 로트 평균 전류 | 0.976 | 0.952 | 1.0 | 21(20+1) |
| IsolationForest | 0.976 | 0.952 | 1.0 | 21(20+1) |
| 오토인코더 | 0.851 | 0.741 | 1.0 | 27(20+7) |

## 빠른 시작 (macOS)

```bash
# 1) 파이썬 환경
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"

# 2) 애플 실리콘 GPU(MPS) 확인 — True면 사용 가능
python -c "import torch; print(torch.backends.mps.is_available())"

# 3) 데이터: KAMP에서 받은 파일을 data/raw/에 넣고
make inspect        # 원본 구조 훑어보기

# 4) 적재 → 학습·비교 → 검증 → 보고서
make load-nodb       # 원본 → data/interim/readings.parquet
make train           # 오토인코더 (rule-temp, rule-current, baseline 도 같은 방식)
make stress          # 합성 이상 실험 (유형×크기×모델 탐지율)
make robustness      # 재현율 1.0 원인 확인 (겹침·분할·임계값)
make report-pdf      # 결과 보고서를 PDF로 변환

# 전체 명령은 make help 로 확인
```

PostgreSQL(Docker)은 **선택 사항입니다** — 이번 목표가 모델 쪽이라 적재는 parquet(`load-nodb`)으로만 돌렸고, 결과도 전부 그 경로로 재현합니다. 스키마와 적재 경로는 `sql/`·`make load`에 준비돼 있습니다(`cp .env.example .env` 후 `make db-up && make schema`).

## 폴더 구조

```
kamp/
├── PLAN.md                 프로젝트 계획서 (목표·범위·진행 항목)
├── configs/dataset.yaml    데이터·실험 설정
├── data/
│   ├── raw/                KAMP 원본 (git 제외)
│   ├── interim/            readings.parquet, column_map.csv (git 제외)
│   └── processed/          (git 제외)
├── docs/                   데이터 확인표, 방법 원칙, 결정·작업 기록, index.html(결과 페이지)
├── sql/                    스키마, 품질 점검 쿼리 (선택적 PostgreSQL 적재용, 미사용)
├── src/kamp_ad/
│   ├── config.py           경로·설정·시드·디바이스
│   ├── load.py             원본 CSV+라벨 → parquet(·PostgreSQL)
│   ├── quality.py          품질 점검 리포트
│   ├── cleaning.py         품질 처리 규칙
│   ├── split.py            날짜 단위 시간순 분할·정규화
│   ├── windows.py          로트 → 윈도 배열
│   ├── dataset.py          PyTorch Dataset
│   ├── baseline.py         IsolationForest, 규칙 기준선(rule_scores)
│   ├── model.py            오토인코더(Dense: 72→128→16→128→72)
│   ├── train.py            학습 루프(조기 종료)
│   ├── evaluate.py         복원오차·임계값·지표·결측 안전장치
│   └── stress.py           합성 이상 주입 함수 (순수 함수)
├── scripts/
│   ├── run_experiment.py   실험 한 번: 분할→윈도→모델→임계값→평가→저장, fit_models() 공용 학습
│   ├── stress_test.py      합성 이상 스트레스 테스트 (make stress)
│   ├── variant_check.py    오토인코더 변형 실험 (make variant-check)
│   ├── score_day.py        추론 경로 — 하루치 점수 매기기, 라벨 없는 재생 (make score, make replay)
│   ├── make_figures.py     보고서 그림 다시 그리기 (make figures)
│   ├── make_report_pdf.py  보고서 PDF 변환 (make report-pdf)
│   └── robustness_check.py 재현율 1.0 원인 확인 — 겹침·분할·임계값 (make robustness)
├── tests/                  완료 기준 — `make test`로 전부 통과 확인
├── models/ · results/      학습된 모델(git 제외) · 실험 결과표(runs.csv 등은 커밋)
└── reports/                품질 리포트, 결과 보고서(report.md), 그림
```

## 테스트

`make test`로 46개 테스트가 전부 통과하는 게 완료 기준입니다. 핵심 로직(분할·윈도·모델·학습·평가·합성 이상 주입)은 전부 테스트로 검증돼 있습니다.

## 개발 방식

- Claude Code를 개발 도구로 활용해 구현과 실험을 빠르게 반복했습니다.
- 문제 정의와 범위, 평가 기준, 결과 해석과 결론은 제가 정했습니다. 단계마다 결과를 확인하고 다음 방향을 결정했으며, 그 근거와 수정 과정은 `docs/decisions.md`에 남겼습니다.
- 첫 결과가 지나치게 좋게 나왔을 때 단순 규칙 기준선과 비교해 결론을 다시 세운 과정도 같은 문서에 기록돼 있습니다.

## 원칙

- 원본 데이터는 저장소에 올리지 않습니다(`.gitignore`로 보호). 이용 조건은 아래 "데이터 출처" 참고.
- 평가는 날짜 단위 시간순 분할, 정규화는 학습 구간 통계로만, 임계값은 검증 구간에서 정하고 시험 구간은 마지막에 한 번만 봅니다.
- 합성 이상은 시험 구간 평가에만 쓰고, 학습·임계값 결정에는 쓰지 않습니다. 실제 데이터 결과와 분리해서 보고합니다.

## 데이터 출처

> 중소벤처기업부, Korea AI Manufacturing Platform(KAMP), 장비이상 조기탐지 AI 데이터셋, KAIST(㈜에이비에이치, ㈜임픽스), 2021.12.27., www.kamp-ai.kr

> Ministry of SMEs and Startups., and KAIST (Korea Advanced Institute of Science and Technology). (2021, December 27). Early detection of equipment abnormalities AI dataset. Korea AI Manufacturing Platform(KAMP). https://www.kamp-ai.kr/

이용 조건: 콘텐츠 변경 허용(KAMP 가이드북 기준). 원본 데이터·소리(WAV) 파일은 이 저장소에 포함하지 않습니다.
