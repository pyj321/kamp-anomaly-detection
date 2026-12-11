# notebooks

탐색 분석용. 확정된 로직은 `src/kamp_ad/`로 옮기고, 노트북은 "보고 판단한 기록"으로 남긴다.

- 이름: `01_eda.ipynb`, `02_quality_review.ipynb`, `03_error_analysis.ipynb`처럼 번호를 붙인다
- 첫 셀에서 `from kamp_ad.config import READINGS_PARQUET, load_config`로 경로·설정을 가져온다 (경로를 직접 쓰지 않는다)
- 원본 데이터 일부가 출력에 길게 남지 않게, 저장소에 올리기 전에 출력을 지운다
