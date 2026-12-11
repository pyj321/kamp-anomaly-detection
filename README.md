# KAMP 제조 설비 센서 이상탐지

공장 설비 센서 시계열에서 이상 로트를 찾는 모델을 IsolationForest(기준)와 PyTorch 오토인코더로 만들고, 적재·품질 점검·평가·보고서까지 한 흐름으로 완성한 개인 학습 프로젝트입니다.

- 데이터: KAMP 제조AI데이터셋 「장비이상 조기탐지 AI 데이터셋」 — 전기도금 베이킹 공정 열풍건조 설비, 온도·전류 센서
- 계획: [PLAN.md](PLAN.md) · 데이터 확인: [docs/00_data_check.md](docs/00_data_check.md) · 방법 원칙: [docs/02_method_notes.md](docs/02_method_notes.md)
- 기록: [docs/decisions.md](docs/decisions.md) (결정, D-001~D-009) · [docs/worklog.md](docs/worklog.md) (작업)
- **결과 보고서**: [reports/report.md](reports/report.md) · **결과 시각화 페이지**: https://pyj321.github.io/kamp-anomaly-detection/

## 결과 요약

시험 구간(344로트, 이상 20개) 기준.

| 모델 | PR-AUC | F1 | 정밀도 | 재현율 |
|---|---|---|---|---|
| IsolationForest(기준) | 1.0 | 0.976 | 0.952 | 1.0 |
| 오토인코더 | 1.0 | 0.784 | 0.645 | 1.0 |

두 모델 다 놓친 이상은 0건이었다. 정상 로트의 복원오차(평균 0.02)와 실제 이상 로트(10.3~10.5)가 약 500배 차이로 분리돼 있어, 이상 신호 자체가 뚜렷한 데이터였다. 품질 처리 전/후 결과는 동일했다(원본 데이터에 결측·고착 같은 문제가 실제로 없었음). 자세한 내용과 오류 분석은 [reports/report.md](reports/report.md) 참고.

## 빠른 시작 (macOS)

```bash
# 1) 파이썬 환경
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev,app]"

# 2) 애플 실리콘 GPU(MPS) 확인 — True면 사용 가능
python -c "import torch; print(torch.backends.mps.is_available())"

# 3) 데이터: KAMP에서 받은 파일을 data/raw/에 넣고
make inspect        # 원본 구조 훑어보기

# 4) 적재 → 품질 점검 → 테스트 → 실험
make load-nodb       # 원본 → data/interim/readings.parquet (PostgreSQL 없이)
make quality         # reports/quality_report.md
make test            # 28/28 통과
make baseline        # IsolationForest 결과
make train           # 오토인코더 결과
make compare-clean   # 품질 처리 규칙 적용 후 비교 (이 데이터에선 결과 동일)
```

PostgreSQL(Docker)까지 쓰려면 `cp .env.example .env` 후 `make db-up && make schema`, 적재는 `make load`. 이 프로젝트의 결과는 전부 `load-nodb`(parquet만)로 재현했습니다 — DB는 선택 사항입니다.

## 폴더 구조

```
kamp/
├── PLAN.md                 프로젝트 계획서 (목표·범위·진행 항목)
├── configs/dataset.yaml    데이터·실험 설정
├── data/
│   ├── raw/                KAMP 원본 (git 제외)
│   ├── interim/            readings.parquet, column_map.csv (git 제외)
│   └── processed/          (git 제외)
├── docs/                   데이터 확인표, 방법 원칙, 결정·작업 기록
├── sql/                    스키마, 품질 점검 쿼리 (선택적 PostgreSQL 적재용)
├── src/kamp_ad/
│   ├── config.py           경로·설정·시드·디바이스
│   ├── load.py             원본 CSV+라벨 → parquet(·PostgreSQL)
│   ├── quality.py          품질 점검 리포트
│   ├── cleaning.py         품질 처리 규칙
│   ├── split.py            날짜 단위 시간순 분할·정규화
│   ├── windows.py          로트 → 윈도 배열
│   ├── dataset.py          PyTorch Dataset
│   ├── baseline.py         IsolationForest
│   ├── model.py            오토인코더(Dense: 72→128→16→128→72)
│   ├── train.py            학습 루프(조기 종료)
│   └── evaluate.py         복원오차·임계값·지표
├── scripts/run_experiment.py   실험 한 번: 분할→윈도→모델→임계값→평가→저장
├── app/streamlit_app.py    결과 화면 (골격만, 미사용)
├── tests/                  완료 기준 — `make test`로 전부 통과 확인
├── models/ · results/      학습된 모델, 실험 결과 (git 제외)
└── reports/                품질 리포트, 결과 보고서(report.md), 그림
```

## 테스트

`make test`로 28개 테스트가 전부 통과하는 게 완료 기준입니다. 핵심 로직(분할·윈도·모델·학습·평가)은 전부 테스트로 검증돼 있습니다.

## 원칙

- 원본 데이터는 저장소에 올리지 않습니다(`.gitignore`로 보호). 이용 조건은 아래 "데이터 출처" 참고.
- 평가는 날짜 단위 시간순 분할, 정규화는 학습 구간 통계로만, 임계값은 검증 구간에서 정하고 시험 구간은 마지막에 한 번만 봅니다.

## 데이터 출처

> 중소벤처기업부, Korea AI Manufacturing Platform(KAMP), 장비이상 조기탐지 AI 데이터셋, KAIST(㈜에이비에이치, ㈜임픽스), 2021.12.27., www.kamp-ai.kr

> Ministry of SMEs and Startups., and KAIST (Korea Advanced Institute of Science and Technology). (2021, December 27). Early detection of equipment abnormalities AI dataset. Korea AI Manufacturing Platform(KAMP). https://www.kamp-ai.kr/

이용 조건: 콘텐츠 변경 허용(KAMP 가이드북 기준). 원본 데이터·소리(WAV) 파일은 이 저장소에 포함하지 않습니다.
