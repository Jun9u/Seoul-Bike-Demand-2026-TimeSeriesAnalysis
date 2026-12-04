# 서울시 따릉이 대여소별 시계열 분석

2026학년도 2학기 시계열분석 팀 프로젝트

대여소별 시계열 특성을 분석하고 고전적 시계열 예측 모델의 성능을 비교한다. 추가 실험에서는 아침 집중형·저녁 집중형의 2군집 정보를 활용할 때 동일한 종류의 모델의 예측 성능이 달라지는지 확인한다. 관측된 대여건수를 예측 대상으로 삼으며 실제 잠재 수요나 재배치의 효과를 직접 추정하지 않는다.

## 분석 범위

| 항목 | 잠정 설정 |
| --- | --- |
| 분석 단위 | 대여소별 시간당 대여건수 |
| 확보 기간 | 2023.07–2026.06 (36개월) |
| 분석 대상 | 운영 이력과 관측 품질을 확인한 대여소 |
| 시계열 분석 | 추세, 일간·주간·연간 패턴, 자기상관, 정상성 |
| 군집화 | 평일·주말 통합 2군집(아침형·저녁형), 결측 정책은 미확정 |
| 예측 | Naive·Seasonal Naive, ARIMA, SARIMA 등 고전적 모델 우선 |
| 검증 | 시간순 분할 및 동일한 예측 시점·평가 대상 |
 
2026-12-04 팀 방향: **모델별 성능 비교를 중심으로 진행하고, 동일한 종류의 모델을 사용한 2군집 활용 전후 비교를 추가한다.** 최종 결측 처리 방식, 예측 기간, 세부 모델 설정은 미확정이다. [팀원 인수인계](docs/modeling_handoff.md)를 먼저 참조한다.

[연구 및 분석 계획](docs/research_plan.md) · [자료 선정과 검증](docs/data_selection.md)

## 진행 상황

- [x] 저장소 구조 및 Python 의존성 목록 작성
- [x] 연구 질문 및 실험 설계 초안 작성
- [x] 공식 파일 목록 확인 및 수집 대상 설정
- [x] 원자료 49개 확보·파일별 품질 검증, 이상 월 일별 대조 자료 2개 추가 확인
- [x] 36개월 시간별 Parquet 생성 및 원본과 대여소별 월합계 독립 검산
- [x] 학습 기간 대여소 선정·결측 기준 비교, 서울 및 대표 대여소 기초 시계열 분석
- [x] 대여소 군집화 및 결측·기간 민감도 탐색 (분리도 낮음, 2군집 비교 기준 채택)
- [ ] 최종 결측 처리 정책 및 예측 조건 확정
- [ ] 기준 모델 및 고전적 모델 실행
- [ ] 모델별 성능 및 군집 활용 전후 비교
- [ ] 최종 제출물 작성

2023.07–2026.06의 관측 대여건수는 121,613,389건. 2025년 2월은 1–16일만 관측되어 17–28일의 시간별 이용량은 미상. 2024년 1월은 월별 대조 자료의 집계 기간 차이 징후가 있음. 상세 수치와 이용 제한은 [검증 결과](data/metadata/README.md) 참조.

학습 기간(2023.07–2024.12)에는 2,845곳에서 67,093,770건이 관측됨. 지속 등재·매월 관측·관측일 90% 기준을 적용한 2,511곳이 대여의 94.83%를 차지함. 시간 기록률은 이 표본에서도 56.32%로, 운영 정황에 따른 0건 가정의 영향을 별도 비교함. [선정 기준·핵심 그림·군집화 제안·분석 재현 명령](docs/exploratory_analysis.md)

## 팀원 인수인계

- **데이터:** `data/processed/hourly/YYYYMM.parquet` 36개월과 `data/metadata/station_snapshots.parquet`. 원자료 재다운로드 불필요.
- **군집:** 공통 1,938곳의 통합 2군집 [배정표](results/metrics/cluster_adoption/assignments.csv) 및 [정책별 전체 배정](results/metrics/missing_sensitivity/labels.csv.gz). 군집 1은 평일 08시 첨두, 군집 2는 18시 첨두. 결측 정책 확정 후 해당 배정 열을 선택한다.
- **실험:** 학습 2023.07–2024.12, 검증 2025.01–06, 테스트 2025.07–2026.06을 잠정 유지한다. 실제 대여건수 예측 결과는 아직 없다.

[팀원 인수인계 및 실험 설계](docs/modeling_handoff.md)

## 군집화 탐색 결과

| PR | 검토 내용 | 핵심 결과 |
| --- | --- | --- |
| [#4](https://github.com/Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis/pull/4) | [기본 군집화](docs/clustering.md) | 아침·저녁 첨두 2군집, 분리도 낮음 |
| [#6](https://github.com/Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis/pull/6) | [특성 및 군집 수 확장](docs/extended_clustering.md) | 3·6개 세부 유형, 안정성 한계 |
| [#7](https://github.com/Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis/pull/7) | [평일·주말 독립 군집화](docs/daytype_clustering.md) | 공휴일은 주말에 가까움, 주말 배정은 결측 정책에 민감 |
| [#8](https://github.com/Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis/pull/8) | [결측 정책 10가지 비교](docs/missing_sensitivity.md) | 관측 전용 대비 고립 1시간 공백 0 처리에서 29곳, 운영 정황일 0 처리에서 463곳 이동(1,938곳) |
| [#9](https://github.com/Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis/pull/9) | [2025년 상반기 프로필 검증](docs/cluster_adoption.md) | 전체 평균 대비 2군집 오차 17.24% 감소, 자체 이력 72.33% 감소 |
| [#10](https://github.com/Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis/pull/10) | [표현·거리·알고리즘 개선](docs/cluster_validity.md) | 원래 시간대 기준 분리도 개선 제한, 퍼지화는 일부 경계 대여소에 유용 |

기존 보고서와 결과표는 각 실험 당시의 설정과 판단을 보존한 기록이다. 3·6군집과 퍼지 군집 등은 탐색 결과로 보존한다. 2군집은 후속 실험의 비교 기준이며 안정적인 자연 군집의 발견이나 실제 대여건수 예측 성능 개선을 의미하지 않는다. **기존 보고서의 관측 전용·조건부 0 등의 권장안은 최종 결측 정책으로 확정하지 않는다.** 최신 방향은 인수인계 문서와 연구 계획을 따른다.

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

기존 군집화 결과와 배정표가 포함되어 있으므로 예측팀이 전체 군집 탐색을 다시 실행할 필요는 없다. 개별 분석의 재현 명령은 각 보고서 및 [인수인계](docs/modeling_handoff.md)에 있다.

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
