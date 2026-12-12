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

## 1단계 진단 — 규칙 기준선 추가, 분리 지표 측정
- 한 일: `--model rule`(로트 평균 온도) 추가 → 시험 F1=1.0(오탐 0건). `evaluate.separation_ratio`(최근접 비율) 추가 → IsolationForest 1.52배(거의 붙어있음), AE 102배, rule은 점수가 음수를 가로질러 비율 자체가 무의미(-12.71, 추후 절대 차이로 재정의 필요). 로트 단위 temp·current 분포 확인 → 둘 다 정상·이상 구간이 전혀 안 겹침(temp는 이상이 높고, current는 이상이 낮음)
- 막힌 것: 없음
- 다음: 사용자 확인 후 2단계(스트레스 테스트, 추론 경로)

## 정정 — 분리 지표·규칙 기준선 보강
- 한 일: rule→rule_temp/rule_current로 분리(전류 규칙 추가, direction 지원). separation_margin(표준화 분리 여유) 추가, 기존 500배/비율 해석을 D-010~D-012로 정정·보완(가설 포함). fit_models()로 4개 모델 공용 학습 묶음 추가(스트레스 테스트·추론 경로가 재사용)
- 막힌 것: 없음
- 다음: 2단계 A(스트레스 테스트)·B(추론 경로)·C(경고 설명)

## 2단계 A — 합성 이상 스트레스 테스트
- 한 일: `kamp_ad/stress.py`(순수 주입 함수 7개, 테스트 포함) + `scripts/stress_test.py` 작성. 유형 ①~⑥ × 크기별로 rule_temp/rule_current/iforest/ae 탐지율 비교. 핵심 발견: ①온도 레벨 상승은 rule_temp가 가장 민감(+1℃에서 이미 50%+), ②순간 튐은 전부 극단값(4지점×10℃) 아니면 못 잡음, ④기울기만 바꾸면(평균 유지) 전부 못 잡음(완전 평탄화해도 iforest 32%·ae 19%뿐), ⑥실제 이상의 약한 버전은 세 모델(rule_temp/rule_current/iforest)이 α=0.05에서 이미 50% 돌파, ae만 α=0.1 필요. ⑤ quality.py는 결측(5%+)은 잡지만 고착(최대 12행)은 stuck_min_run=30 기준 때문에 못 잡음. cleaning은 결측만 고쳐주고(score 0→일부 탐지), 고착은 영향 없음(ffill/bfill 대상이 아님)
- 막힌 것: 없음
- 다음: 2단계 B(추론 경로)

## 2단계 B·C — 추론 경로, 경고 설명
- 한 일: `run_experiment.save_bundle`/`load_bundle`(모델·정규화 통계·임계값·설정을 models/prod/에 저장). `scripts/score_day.py`(make score DAY=.., make replay) — 하루치 원본 CSV에 점수 매겨 results/alerts_<날짜>.csv 저장, 오토인코더 경보는 "어느 센서 몇 초 지점"인지 설명 붙임(C). replay로 시험 구간 8일 재생 → ae 정상 점수 99백분위가 날짜마다 0.047~0.083으로 흔들림(설계 임계값 0.0567을 여러 날 넘김) — 시험 전체 오탐률(3.4%)이 설계값(1%)보다 높았던 이유가 특정 날짜(10/22, 10/25 등)의 드리프트임을 확인. iforest도 10/22에 99백분위가 임계값을 넘겨 같은 날 오탐과 일치
- 막힌 것: 없음
- 다음: 사용자 확인 후 3단계(문서·정리)

## 보강 — ⑥ α 재분할·로트 단위 고착 기준·결측 안전장치
- 한 일: ⑥ 약한 이상 α를 [0.005~0.1] 6단계로 재분할 → 방법 4개가 뚜렷하게 갈림(rule_temp/rule_current α=0.03, iforest α=0.05, ae α=0.1 — 이제 순서가 또렷이 보임). 학습 정상 로트의 실제 최장 연속 동일값(2행)으로 로트 단위 고착 기준을 3행으로 재설정(D-013) → ⑤a 전부 품질 게이트에서 걸리도록 보정. evaluate.is_judgable 추가해 결측이 조용히 "정상"으로 빠지던 문제 확인·차단
- 막힌 것: 없음
- 다음: AE 변형 실험, score_day 4층 구조·라벨 없는 재생

## 보강 — AE 변형 실험, score_day 4층 구조, 라벨 없는 재생
- 한 일: fit_models에 normal_only_scaler·ae_reduction 옵션 추가, scripts/variant_check.py로 세 가지(기본/정상만 정규화/최댓값 집계) 나란히 비교(D-014) — 정상만 정규화는 전부 개선, 최댓값 집계는 실제 데이터는 좋아지지만 합성 약한 이상엔 더 둔감해지는 트레이드오프 확인. score_day.py를 4층(quality_flag→rule_alert→model_alert→설명)으로 재구성, 결측·고착이면 모델에 안 넘기고 판정 보류(D-015). make replay를 라벨 없이(그날 전체 로트 점수 중앙값 vs 검증 구간 기준) 다시 설계 — 규칙·iforest는 몇몇 날 신호가 켜지지만 오토인코더는 한 번도 안 켜짐, 99백분위만큼 민감하진 않다는 한계 확인(D-016)
- 막힌 것: 없음
- 다음: 결과가 3단계 결론의 틀과 맞는지 확인 후 문서 정리

## 최종 리뷰 마무리 — AE 기본값 변경, 센서 분포·고착 오탐 검증, 문서 톤 정리
- 한 일: AE 변형(a) "정상 로트만 정규화"를 전체 기본값으로 채택(D-017) — `fit_models()` 기본값과 `run_experiment.py` 단일 모델 경로를 모두 바꾸고 전체 파이프라인(rule-temp/rule-current/baseline/train/compare-clean/stress/variant-check/score/replay) 재실행. rule_temp·rule_current·IsolationForest 수치는 완전히 그대로, 오토인코더만 시험 F1 0.784→0.851(오탐 11→7), 스트레스 ②순간튐 0.24→0.66, 재생 모니터링은 8일 중 0일→4일(10/19,22,25,26) 신호로 개선. 정상·이상 로트의 온도·전류 분포 표를 4절에 추가하고 D-012 가설을 연결, 로트 단위 고착 기준(3행)의 실제 오탐 수를 세어 확인(학습 0건/검증 0건/시험 1건, D-018). 문서 톤을 "규칙이 이겼다"류 승부 표현에서 담담한 사실 서술로 정리하고, 분리 절·모니터링 용어("재학습 신호"→"기준 점검 신호")도 정리
- 막힌 것: 없음
- 다음: README "개발 방식" 단락 사용자 확인 후 반영

## "F1 1.0이 너무 완벽하다" 점검
- 한 일: 전체 1,419로트 겹침 전수 확인(온도·전류 둘 다 0건, 온도 F1=1.0 임계값 폭 42.86℃), 재현율·정밀도 20/20의 95% Clopper–Pearson 신뢰구간([0.832, 1.0]) 계산, 날짜 기준 롤링 3폴드 평가(재현율은 전부 1.0이지만 F1·오탐은 분할마다 크게 흔들림 — 폴드3에서 rule_temp F1 0.600으로 최악, 오히려 오토인코더가 최선), 이상 블록 직전 1~3개 정상 로트의 전조 신호 확인(없음, z≈0). 추가로 임계값을 quantile(q=0.99) 대신 "정상-이상 중간점"으로 바꿔 기본분할+3폴드(16개 조합) 재평가 → 전부 F1 1.000·오탐 0 — 오탐 원인이 모델이 아니라 임계값 위치임을 확인(D-019~D-021)
- 한 일(문서): "실제 데이터에서는 규칙이 가장 정확했다" 결론을 폐기하고 보고서 1절·6절(6.3 오탐 분석, 6.4 분할·임계값, 6.5 F1 해석 신설)·README·페이지를 새 결론으로 재작성. 오토인코더 기본값 변경 후 갱신 안 된 수치(오류 분석 문장, 스트레스 ④ 최대값, 한계 문장) 정정, 스트레스 테스트용 그림 3장을 `scripts/make_figures.py`(신규, `make figures`)로 지금 기본값 기준 재생성. 코드에 남은 "판정 불가"를 "판정 보류"로 통일(score_day.py·evaluate.py·stress_test.py), pyflakes 경고 전부 정리(안 쓰는 torch/pandas import, exp 변수, f-string, Path import 누락)
- 막힌 것: 없음
- 다음: 없음(이번 리뷰 대응 마무리)
