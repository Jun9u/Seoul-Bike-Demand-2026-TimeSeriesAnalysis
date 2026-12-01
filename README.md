# 서울시 따릉이 대여소별 시계열 분석

2026학년도 2학기 시계열분석 팀 프로젝트. 대여소별 이용 패턴을 군집화하고 군집별 예측 모델 성능을 비교한다. 세부 연구 질문과 실험 조건은 팀 회의 후 확정한다.

## 데이터

- [서울시 공공자전거 따릉이 이용정보(시간대별)](https://data.seoul.go.kr/dataList/OA-15245/A/1/datasetView.do): 2023년 7월부터 2026년 6월까지 36개월 다운로드 권장.
- [서울시 공공자전거 따릉이 대여소 정보](https://data.seoul.go.kr/dataList/OA-13252/F/1/datasetView.do): 2023년 6월부터 2026년 6월까지 반기별 자료 권장.
- 원본 이용정보 CSV는 `data/raw/usage/`에, 대여소 정보는 `data/raw/stations/`에 저장한다. 파일명 끝의 YYYYMM 또는 YYMM을 유지한다.
- 원본과 대용량 전처리 자료는 GitHub에 올리지 않는다. 팀원 간 파일 공유는 별도 공유 폴더를 사용한다.
- 최초 1개월로 코드 검증 후 전 기간에 적용한다. 데이터의 실제 날짜 범위, 누락, 스키마 및 대여소 운영 이력은 검토가 필요하다.

## 실행 환경

Python 3.11 또는 3.12 권장. 저장소 최상위 폴더에서 실행한다.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/preprocess.py --start 202606 --end 202606
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/preprocess.py --start 202606 --end 202606
```

VS Code에서 Python 인터프리터 및 Jupyter 커널을 동일한 `.venv`로 선택한다.
전체 자료 다운로드 후 위 명령의 기간을 `--start 202307 --end 202606`으로 변경한다.
전처리 결과는 `data/processed/hourly/YYYYMM.parquet`와 월별 검사 결과 CSV로 생성된다.

## 분석 순서

1. 원본 확인 및 대여소별 시간당 이용건수 집계.
2. 날짜·시간·대여소별 관측 누락, 운영 기간, 이상치 점검 및 시계열 구성.
3. 탐색적 데이터 분석: 추세, 시간대 및 평일·주말 패턴.
4. 학습 기간 데이터만 사용하여 대여소별 패턴 군집화 및 해석.
5. 동일한 시간순 분할과 예측 조건에서 기준 모델, ARIMA, 후속 모델 비교.
6. 군집별 성능 비교 및 결과 해석.

잠정 분할안: 학습 2023.07–2024.12, 검증 2025.01–2025.06, 테스트 2025.07–2026.06. 모델 및 군집 설정 확정 후 학습·검증 기간으로 재학습한다. 최종 기간과 예측 시점은 회의 후 확정한다.

## 폴더 구조

- `data/raw/`: 원본 데이터 (Git 제외)
- `data/processed/`: 가공 데이터 (Git 제외)
- `scripts/`: 공통 데이터 처리 코드
- `notebooks/`: 탐색, 군집화, 예측 실험
- `results/`: 공유할 그래프 및 소규모 성능 지표

관측 행이 없는 대여소·시간을 자동으로 0으로 채우지 않는다. 미운영, 데이터 누락, 실제 대여 0건을 구분할 수 있는 기준을 마련한 후 시계열을 구성한다.
