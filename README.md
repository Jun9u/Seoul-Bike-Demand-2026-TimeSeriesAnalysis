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
- [x] 대여소 군집화 및 결측 정책·기간·대상 확대에 따른 안정성 검증
- [ ] 예측 조건 확정 및 기준 모델 실행
- [ ] 군집별 예측 성능 분석 및 검산
- [ ] 최종 발표 자료 작성

**후속 예측 실험의 군집 기준.** 관측 전용의 기존 통합 2군집을 결과 비교에 사용하고 고립 1시간 0 처리를 보조 분석으로 둠. 2025년 상반기 1,141곳에서 전체 평균 대비 프로필 오차는 기존 2군집이 17.24%, 공휴일을 주말에 묶은 새 2군집이 17.15%, 대여소 자체 이력이 72.33% 낮았음. [채택 판단과 한계](docs/cluster_adoption.md) · [대여소별 배정표](results/metrics/cluster_adoption/assignments.csv)

2023.07–2026.06의 관측 대여건수는 121,613,389건. 2025년 2월은 1–16일만 관측되어 17–28일의 시간별 이용량은 미상. 2024년 1월은 월별 대조 자료의 집계 기간 차이 징후가 있음. 상세 수치와 이용 제한은 [검증 결과](data/metadata/README.md) 참조.

학습 기간(2023.07–2024.12)에는 2,845곳에서 67,093,770건이 관측됨. 지속 등재·매월 관측·관측일 90% 기준을 적용한 2,511곳이 대여의 94.83%를 차지함. 시간 기록률은 이 표본에서도 56.32%로, 운영 정황에 따른 0건 가정의 영향을 별도 비교함. [선정 기준·핵심 그림·군집화 제안·분석 재현 명령](docs/exploratory_analysis.md)

학습 기간 공통 대여소 1,975곳에서 평일 08시 첨두 835곳과 18시 첨두 1,140곳이 관측됨. PR #4에서 제안한 k-means 2개 배정을 확장 실험의 기준선으로 보존함. 전·후반 독립 적합 ARI는 0.733, 결측 정책별 독립 적합 ARI는 0.286으로 정책 선택의 영향을 받음. [군집화 결과·검증·재현 명령](docs/clustering.md) · [대여소별 배정표](results/metrics/clustering/assignments.csv)

확장 실험은 동일 대여소 1,951곳에서 특성 10종·군집화 설정 390개를 비교하고 k=3–10의 안정성을 추가 검증함. 세부 패턴 기술과 후속 예측 비교에는 아침 집중 강도, 첨두 폭, 주말 이용 차이를 담는 **6개 집단**을 제안함. 3개 집단은 요약·민감도 비교에 사용하며, 8개로 나누면 앞·뒤 9개월 모두 주말 이용이 많은 대여소 38곳도 관찰됨. [확장 실험·안정성·특이 사례](docs/extended_clustering.md) · [대여소별 세부 배정표](results/metrics/extended_clustering/resolution_assignments.csv)

일반 평일·주말을 분리한 1,938곳의 24시간 프로필은 각각 2개 군집에서 가장 높은 분리도를 보였고, 3개 교차 배정도 보존함. 공휴일의 이용 모양은 조건부 0 정책에서 대부분 주말에 가까웠으나 관측 지원 및 결측 민감도가 남음. [날짜 유형별 보완 분석](docs/daytype_clustering.md)

## 데이터 및 재현 방법

Python 3.11 또는 3.12 권장. 저장소 루트에서 실행. 원본 약 11.59 GB, 월별 Parquet 약 65 MB와 설치·임시 공간 필요. 수집 명령은 [출처 목록](data/metadata/sources.csv)의 공식 파일을 내려받으며, 기존 파일은 크기와 SHA-256이 일치하면 재사용함. 수동 수집은 같은 목록의 `download_url`에서 받아 `relative_path`에 원래 이름으로 저장한 뒤 `scripts/download.py --check-only` 실행.

Windows PowerShell

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py scripts/download.py
& $py -m unittest discover -s tests
& $py scripts/preprocess.py --start 202307 --end 202606
& $py scripts/validate.py
```

macOS / Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/preprocess.py --start 202307 --end 202606
.venv/bin/python scripts/validate.py
```

시범 월만 재검증하려면 전체 원본을 확보한 뒤 전처리와 검증 두 명령에 같은 기간 지정. 예를 들어 `--start 202606 --end 202606`, 과거 스키마는 `--start 202502 --end 202502`, 구분자 손상 파일은 `--start 202312 --end 202312` 사용. 부분 검증표는 `data/processed/validation/`에 저장됨.

출력 `data/processed/hourly/YYYYMM.parquet`의 열은 문자열 `station_id`, 한국 표준시의 현지 시각 `timestamp`(시간대 표식 없음), 정수 `rentals`. 원자료에서 관측한 대여소·시간 조합만 포함. 연구 범위와 자료 선정 근거는 [자료 선정과 검증](docs/data_selection.md) 참조.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| `docs/` | 연구·실험 설계, 자료 선정 및 검증 기준 |
| `data/raw/` | 원자료 (Git 제외) |
| `data/metadata/` | 수집 목록·해시·검산 및 자료 품질 기록 |
| `data/processed/` | 전처리 데이터 (Git 제외) |
| `scripts/` | 재현에 필요한 공통 코드 |
| `notebooks/` | 탐색적 분석·군집화·모델 실험 |
| `results/` | 확정된 분석 결과·그림·소규모 지표 |
 
작업 단위별로 PR을 작성하고, 변경 범위·검증 결과·남은 문제를 기록한다. 세부 협업 지침은 [AGENTS.md](AGENTS.md) 참조.
