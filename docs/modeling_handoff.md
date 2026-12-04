# 팀원 인수인계 — 예측 모델 비교

2026-12-04. 기존 군집화 탐색을 마치고 고전적 시계열 예측 모델별 성능 비교를 중심으로 진행한다. 추가 실험은 동일 모델 종류에 통합 2군집 정보를 활용한 경우와 활용하지 않은 경우의 성능 비교다. 최종 결측 정책은 보류한다.

## 1. 데이터부터 시작

저장소 루트의 Python 3.11 또는 3.12 가상환경에서 실행한다.

```sh
python -m pip install -r requirements.txt
python scripts/packaged_data.py
```

| 파일 | 내용 |
| --- | --- |
| `data/processed/hourly/YYYYMM.parquet` | 2023.07–2026.06 시간별 관측 대여건수 36개 |
| `data/metadata/station_snapshots.parquet` | 7개 반기 대여소 명부 |
| `results/metrics/cluster_adoption/assignments.csv` | 공통 1,938곳의 통합 2군집 배정 |
| `results/metrics/missing_sensitivity/labels.csv.gz` | 10개 결측 정책 및 군집 설정별 배정 |
| `results/metrics/extended_clustering/station_features.csv.gz` | 확장 실험의 학습 기간 대여소별 특성 |

원자료 11.59GB를 내려받을 필요 없다. 월별 파일의 열은 문자열 `station_id`, 한국 현지 시각 `timestamp`, 정수 `rentals`이다. 원래 기록이 있는 키만 포함되며 빈 시간은 기초 집계에서 0으로 바꾸지 않았다.

## 2. 군집 정보 연결

군집 1은 평일 오전 8시 집중형, 군집 2는 오후 6시 집중형이다. 공통 1,938곳에서도 결측 정책별 배정이 달라진다.

| 결측 정책(미확정) | 배정 열 | 아침형 / 저녁형 |
| --- | --- | ---: |
| 관측 전용 | `assignments.csv: observed_weekday_weekend` | 1,143 / 795 |
| 고립 1시간 공백 0 | `assignments.csv: isolated_zero_weekday_weekend` | 1,124 / 814 |
| 운영 정황일 공백 0 | `labels.csv.gz: active_zero` (window=full, space=A48, k=2) | 804 / 1,134 |

기존 배정표와 관측 데이터를 연결하는 예시다. 최종 결측 정책 채택이나 새 대체값 생성을 의미하지 않는다.

```python
import pandas as pd

base = pd.read_parquet("data/processed/hourly/202307.parquet")
labels = pd.read_csv(
    "results/metrics/missing_sensitivity/labels.csv.gz",
    dtype={"station_id": str},
)
labels = labels.loc[
    labels["window"].eq("full") & labels["space"].eq("A48") & labels["k"].eq(2),
    ["station_id", "observed", "isolated_zero", "active_zero"],
]
assert len(labels) == 1938 and labels["station_id"].is_unique
joined = base.merge(labels, on="station_id", how="inner", validate="many_to_one")
```

예시의 내부 결합은 공통 군집 적격 대여소만 남긴다. 군집 활용 전후 비교에는 같은 대여소를 사용한다. 전체 대여소를 별도로 분석할 때는 군집 미배정 대여소 수와 제외 이유를 보고한다. 배정표의 `eligible_2025*` 열은 미래 프로필 검증의 적격 여부이며 예측 입력이나 학습 시점의 대여소 선정 기준으로 사용하지 않는다.

## 3. 예측 실험

| 구분 | 방법 |
| --- | --- |
| 주 실험 | 동일 대상·시점에서 Naive, Seasonal Naive(24·168시간), ARIMA, SARIMA 등 고전적 모델 성능 비교 |
| 추가 실험 | 같은 모델 종류에서 군집 미사용과 2군집 활용 조건 비교 |
| 기간(잠정) | 학습 2023.07–2024.12, 검증 2025.01–06, 테스트 2025.07–2026.06 |
| 평가 | 동일 예측 시점 및 정답, MAE·RMSE·계절 나이브 대비 개선율 |
| 미확정 | 최종 결측 정책, 예측 기간, 모델 설정, 군집 활용의 구체적 구현 |

ARIMA·SARIMA를 대여소마다 똑같이 학습하고 결과만 군집별로 나누면 예측값은 변하지 않는다. 추가 실험 구현 후보는 **전체 공통 차수·설정 선택 vs 군집별 공통 차수·설정 선택**이다. 동일한 후보 설정을 검증 기간에 평가한 뒤 대여소 자체 이력으로 적합하며 테스트에서 설정을 고정한다. 이는 팀에서 결정할 구현 제안이다. 계산 비용이 크면 학습 자료 기준으로 대표 표본을 선정해 모든 조건에 동일하게 적용한다.

## 4. 결측 처리 보류

PR #8은 10가지 정책을 비교했고 당시 관측 전용과 고립 1시간 공백 0 처리를 권장했다. 이후 2024년 1월·2025년 2월을 제외한 34개월의 공식 시간별·월별 대여 합계 차이가 약 0.0047%(5,611건)에 불과함을 재검토했다. 미기록 시간 중 실제 대여 0건이 상당 부분 포함됐을 가능성이 있다. 월별 합계 일치만으로 개별 시간의 0건 여부를 증명할 수 없으므로 최종 정책은 보류한다.

- 원관측, 가정한 0, 미상 시간의 구분을 보존한다.
- 2025년 2월 17–28일(288시간) 서울 전체 누락은 결측 유지. 정답으로 사용하지 않는다.
- 평일·주말·공휴일은 날짜 특성으로 구분하되 시간축을 인위적으로 이어 붙이지 않는다.
- 미래 기록을 참조하는 양방향 보간 및 운영 정황 판정은 예측 시점의 입력으로 사용하지 않는다.
- 실제 양수 기록과 조건부 0을 구별하며, 평가 타깃·유효 시간·실패율을 공통 기준으로 기록한다.

## 5. 기존 분석 재현

기존 보고서·그림·배정표가 포함되어 있으므로 예측팀이 전부 재실행할 필요는 없다. 재현이 필요할 때만 각 보고서의 명령을 따른다. 통합 배포본을 활용하는 실행 순서는 아래와 같다.

```sh
python scripts/explore.py
python scripts/check_eda.py
python scripts/cluster_stations.py
python scripts/check_clusters.py
python scripts/extended_features.py
python scripts/extended_grid.py
python scripts/extended_validation.py
python scripts/extended_cases.py
python scripts/extended_figures.py
python scripts/extended_resolution.py
python scripts/check_extended.py
python scripts/daytype_clustering.py
python scripts/missing_sensitivity.py --data-root .
python scripts/cluster_adoption.py --data-root .
python scripts/check_adoption.py --data-root .
```

PR #10의 기법 비교는 [상세 보고서](cluster_validity.md)의 명령을 참조한다. 마지막에 `python -m unittest discover -s tests`로 회귀 테스트를 수행한다. 일부 분석은 결과표와 그림을 다시 작성하므로 필요 시 별도 작업 브랜치에서 실행한다. 기존 PR별 실행·검산 결과와 이번 통합본의 실행 여부는 구분한다.

## 6. 결론

- 군집화 분리도는 낮지만 아침·저녁 등의 대표 이용 패턴과 세부 차이는 존재한다.
- 여러 기법으로도 원래 시간대 기준 분리도 개선이 미미했다. 추가 군집화 탐색은 중단한다.
- 미래 이용 패턴은 전체 평균보다 군집 평균이, 군집 평균보다 대여소 자체 과거 이력이 잘 설명했다. 실제 대여건수 예측 성능은 아직 미검증이다.
- [연구 계획](research_plan.md), [기본 군집](clustering.md), [확장 군집](extended_clustering.md), [날짜 유형](daytype_clustering.md), [결측 비교](missing_sensitivity.md), [미래 프로필 검증](cluster_adoption.md), [기법 비교](cluster_validity.md). 기존 보고서의 권장안은 각 실험 당시의 판단이며 최신 팀 결정과 구분한다.
