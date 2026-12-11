# 작업 기록

한 일 / 막힌 것 / 다음 할 일. 날짜 대신 진행 단계 순으로 남긴다.

## 데이터 확인·적재 준비
- 한 일: 데이터 확인(로트 1,419개=43×33일, 36행/로트, 이상 111개=7.82%, 라벨↔센서 전수 대조 일치) → 1순위 진행 결정(D-004~D-006). `load.py`에 시간 파싱(`parse_ampm_datetime`)·라벨 붙이기(`read_error_lot_list`, `attach_labels`) 추가, `run_experiment.py`에 날짜 단위 분할(`split_by_date`)·로트별 윈도(`to_windows`)·로트 집계(`aggregate_to_lot`) 추가, `configs/dataset.yaml` 채움, `quality.py`에 로트 단위 라벨 요약 추가. `make load-nodb`·`make quality` 정상 실행, 준비 구역 테스트 전부 통과. 가이드북 요약 → `00_data_check.md`
- 막힌 것: 없음
- 다음: `split.py`·`windows.py`부터 핵심 구현

## 핵심 구현 (split·windows·baseline·model·train·evaluate·cleaning)
- 한 일: `split.py`·`windows.py`·`dataset.py`·`baseline.py`·`evaluate.py`·`model.py`(`DenseAutoencoder`)·`train.py`(`train_autoencoder`)·`cleaning.py` 전부 완성. **`tests/` 28개 전부 통과**. `make baseline`·`make train`·`make compare-clean` 첫 결과 — 시험 PR-AUC 둘 다 1.0(IsolationForest F1 0.976, 오토인코더 F1 0.784·오탐 더 많음). 품질 처리 전/후 결과 동일(실제 처리할 문제가 없었음). 두 모델이 독립적으로 같은 결론이라 D-007 가설(로트 단위 평가라 신호가 뚜렷) 뒷받침 → D-006·D-007·D-008에 기록
- 막힌 것: 없음
- 다음: 오류 분석으로 D-007 가설 검증

## 오류 분석
- 한 일: 시험 구간 FP/FN 전수 대조(FN 0건, 두 모델 다 재현율 1.0). 정상 점수(평균 0.02) vs 진짜 이상 점수(10 수준)가 약 500배 차이로 분리 확인 → D-007 가설 확정(D-009). 오탐 중 한 로트가 두 모델 공통으로 틀린 걸 발견, 온도 곡선 비교 그림 작성(`reports/figures/error_analysis_ae.png`)
- 막힌 것: 없음
- 다음: 보고서 초안

## 보고서 작성
- 한 일: `reports/report.md` 작성(10절, 그림 3개·표 3개). 학습 곡선·시험 구간 점수 추이 그림 추가. 완료 기준 "임계값·윈도 근거"·"보고서 작성" 체크
- 막힌 것: 없음
- 다음: README 정리

## README 정리
- 한 일: README.md 전면 재작성 — placeholder·"대체안" 등 작업 시작 전 골격 제거, 결과 요약 표·데이터 출처(KAMP 인용 양식)·재현 명령을 실제 완료 상태에 맞게 채움
- 막힌 것: 없음
- 다음: 저장소 공개
