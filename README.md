# 서울시 따릉이 대여소별 시계열 분석

2026학년도 2학기 시계열분석 팀 프로젝트

대여소마다 다른 시간적 이용 구조를 분석하고, 유사한 시계열 특성을 가진 대여소를 군집화하여 예측 모델의 상대적 성능이 군집에 따라 달라지는지 확인한다. 관측된 대여건수를 예측 대상으로 삼으며 실제 잠재 수요나 재배치의 효과를 직접 추정하지 않는다.

## 분석 범위

| 항목 | 잠정 설정 |
| --- | --- |
| 분석 단위 | 대여소별 시간당 대여건수 |
| 확보 기간 | 2023.07–2026.06 (36개월) |
| 분석 대상 | 운영 이력과 관측 품질을 확인한 대여소 |
| 시계열 분석 | 추세, 일간·주간·연간 패턴, 자기상관, 정상성 |
| 군집화 | 학습 기간의 시계열 특성 기반 군집화 |
| 예측 | 계절 나이브 기준선, ARIMA, 필요에 따라 SARIMA·LightGBM |
| 검증 | 시간순 분할 및 동일한 예측 시점·평가 대상 |
 
세부 분석 대상, 예측 기간, 군집 특성 및 모델 구성은 데이터 검토와 팀 회의를 거쳐 확정한다.

[연구 및 분석 계획](docs/research_plan.md) · [자료 선정과 검증](docs/data_selection.md)

## 진행 상황

- [x] 저장소 구조 및 Python 의존성 목록 작성
- [x] 연구 질문 및 실험 설계 초안 작성
- [x] 공식 파일 목록 확인 및 수집 대상 설정
- [x] 원자료 49개 확보·파일별 품질 검증, 이상 월 일별 대조 자료 2개 추가 확인
- [x] 36개월 시간별 Parquet 생성 및 원본과 대여소별 월합계 독립 검산
- [x] 학습 기간 대여소 선정·결측 기준 비교, 서울 및 대표 대여소 기초 시계열 분석
- [ ] 대여소 군집화 및 해석
- [ ] 예측 조건 확정 및 기준 모델 실행
- [ ] 군집별 예측 성능 분석 및 검산
- [ ] 최종 발표 자료 작성

2023.07–2026.06의 관측 대여건수는 121,613,389건. 2025년 2월은 1–16일만 관측되어 17–28일의 시간별 이용량은 미상. 2024년 1월은 월별 대조 자료의 집계 기간 차이 징후가 있음. 상세 수치와 이용 제한은 [검증 결과](data/metadata/README.md) 참조.

학습 기간(2023.07–2024.12)에는 2,845곳에서 67,093,770건이 관측됨. 지속 등재·매월 관측·관측일 90% 기준을 적용한 2,511곳이 대여의 94.83%를 차지함. 시간 기록률은 이 표본에서도 56.32%로, 운영 정황에 따른 0건 가정의 영향을 별도 비교함. [선정 기준·핵심 그림·군집화 제안·분석 재현 명령](docs/exploratory_analysis.md)

## 데이터 및 재현 방법

저장소에 **서울특별시 공공데이터**를 가공한 월별 시간 집계 36개(65,035,255바이트)와 대여소 통합 명부(347,163바이트)가 포함됨. `git clone`으로 두 입력을 함께 받을 수 있음. 월별 크기·SHA-256, 공식 출처 및 이용 조건은 [배포 파일 목록](data/metadata/packaged_files.csv)과 [데이터 설명](data/metadata/README.md#배포-데이터와-이용-조건) 참조.

### 저장소 데이터에서 시작

Python 3.11 또는 3.12 권장. 저장소 루트에서 가상환경을 활성화한 뒤 의존성 설치.

| 환경 | 가상환경 생성 | 활성화 |
| --- | --- | --- |
| Windows PowerShell | `python -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| macOS / Linux | `python3 -m venv .venv` | `source .venv/bin/activate` |

```sh
python -m pip install -r requirements.txt
python scripts/packaged_data.py
python scripts/explore.py
python scripts/check_eda.py
```

첫 검산 명령은 배포본의 해시·키·기간·합계를 확인함. 월별 파일 한 개는 `pandas.read_parquet("data/processed/hourly/202307.parquet")`으로 읽을 수 있음. 열은 문자열 `station_id`, 한국 현지 시각 `timestamp`(시간대 표식 없음), 정수 `rentals`. 각 행은 실제 기록된 대여소·시간의 대여건수이며, 2025년 2월 17–28일은 서울 전체 미관측. 마지막 두 명령은 저장소의 반기별 명부 및 검증 메타데이터를 사용해 EDA와 분석용 패널을 재현·검산함. [분석 결과와 산출물](docs/exploratory_analysis.md)

새 체크아웃과 독립 Python 3.12 환경에서 원본 없이 EDA 집계표 13개와 분석용 패널 36개월을 검산함. 저장된 PNG 3개와 바이트 단위로 비교하려면 분석 전에 `python -m pip install matplotlib==3.10.8` 실행. 같은 Linux 환경에서 3.11.2는 수치표가 같고 PNG 바이트가 달랐으며, 3.10.8에서는 그림 파일까지 일치함.

### 서울시 원자료에서 재현

같은 환경에서 아래 명령을 사용함. 공식 파일 51개(11.59 GB)와 처리 공간이 필요함. 전처리 명령이 같은 경로의 월별 파일을 다시 작성하므로, 배포본과 비교할 때는 별도 체크아웃에서 실행하는 편이 편리함.

```sh
python scripts/download.py
python scripts/download.py --check-only
python -m unittest discover -s tests
python scripts/preprocess.py --start 202307 --end 202606
python scripts/validate.py
python scripts/packaged_data.py --rebuild-stations
```

다운로드 명령은 기존 파일의 크기와 SHA-256이 일치하면 재사용함. 수동 확보 시 [원자료 출처 목록](data/metadata/sources.csv)의 파일을 `relative_path`에 저장함. `validate.py`는 원자료와 재생성한 월별 Parquet을 대조하며, `--rebuild-stations`는 원본 XLSX 7개에서 통합 명부를 생성하고 표의 값이 일치하는지 확인함. 전처리·검증에 같은 기간(예: `--start 202502 --end 202502`)을 지정하면 시범 월을 검증할 수 있음. 부분 검증표는 `data/processed/validation/`에 저장됨.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| `docs/` | 연구·실험 설계, 자료 선정 및 검증 기준 |
| `data/raw/` | 원자료 (Git 제외) |
| `data/metadata/` | 원자료·배포 파일 목록, 통합 명부, 검산·자료 품질 기록 |
| `data/processed/hourly/` | 2023.07–2026.06 월별 기초 집계 Parquet 36개 (Git 포함) |
| `data/processed/eda/`, `data/processed/validation/` | 재실행으로 생성하는 분석용 패널·중간 산출물 (Git 제외) |
| `scripts/` | 재현에 필요한 공통 코드 |
| `notebooks/` | 탐색적 분석·군집화·모델 실험 |
| `results/` | 확정된 분석 결과·그림·소규모 지표 |
 
작업 단위별로 PR을 작성하고, 변경 범위·검증 결과·남은 문제를 기록한다. 세부 협업 지침은 [AGENTS.md](AGENTS.md) 참조.
