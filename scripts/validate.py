"""Inspect the official files and independently reconcile observed rentals with Parquet."""
import argparse
import csv
import json
from collections import Counter

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv

from download import ROOT, SOURCES, verify
from preprocess import csv_encoding, inspect_header
from usage_input import usage_input

META = ROOT / "data/metadata"
DETAIL = ROOT / "data/processed/validation"


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def missing_counts(frame):
    return packed({key: int(n) for key, n in frame.isna().sum().items() if n})


def catalog():
    with SOURCES.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["path"] = ROOT / row["relative_path"]
    return rows


def station_snapshot(row):
    path = row["path"]
    raw = pd.read_excel(path, sheet_name="대여소현황", header=None, dtype=str)
    header = raw.iloc[:5].fillna("").map(lambda s: s.replace("\n", "").strip())
    columns = ["대여소번호", "보관소(대여소)명", "자치구", "상세주소", "위도", "경도",
               "설치시기", "LCD거치대수", "QR거치대수", "운영방식"]
    labels = [header.iat[0, 0], header.iat[0, 1], *header.iloc[2, 2:6], header.iat[0, 6],
              header.iat[1, 7] + header.iat[3, 7], header.iat[1, 8] + header.iat[3, 8],
              header.iat[0, 9]]
    if labels != columns or raw.shape[1] != len(columns):
        raise ValueError(f"{path.name}: 스냅샷 헤더 확인 필요")
    d = raw.iloc[5:].copy()
    d.columns = columns
    ids = d["대여소번호"]
    if not ids.str.fullmatch(r"[0-9]+", na=False).all() or ids.duplicated().any():
        raise ValueError(f"{path.name}: 대여소번호 결측·중복·형식 확인 필요")
    lat, lon = (pd.to_numeric(d[c], errors="coerce") for c in ("위도", "경도"))
    installed = pd.to_datetime(d["설치시기"], format="mixed", errors="coerce")
    racks = d[columns[7:9]].apply(pd.to_numeric, errors="coerce")
    bad_capacity = (d[columns[7:9]].notna() & (racks.isna() | racks.lt(0) | racks.mod(1).ne(0)))
    report = dict(period=row["period"], file=path.name, encoding="XLSX/OOXML",
                  sheet="대여소현황", columns=packed(labels), rows=len(d), stations=ids.nunique(),
                  missing=missing_counts(d), duplicate_ids=int(ids.duplicated().sum()),
                  invalid_coordinates=int((~lat.between(-90, 90) | ~lon.between(-180, 180)).sum()),
                  invalid_racks=int(bad_capacity.sum().sum()), invalid_install_date=int(installed.isna().sum()),
                  install_date_min=installed.min(), install_date_max=installed.max(),
                  installed_after_snapshot=int((installed > pd.Period(row["period"], freq="M").end_time).sum()))
    return report, d.set_index("대여소번호")


def monthly_file(row):
    path = row["path"]
    encoding = csv_encoding(path)
    d = pd.read_csv(path, encoding=encoding, dtype=str)
    columns = list(d)
    nulls = missing_counts(d)
    for c in ["대여건수", "반납건수"]:
        if not d[c].str.fullmatch(r"[0-9]+", na=False).all():
            raise ValueError(f"{path.name}: {c} 형식 확인 필요")
        d[c] = d[c].astype("int64")
    d["id"] = d["대여소명"].str.extract(r"^\s*(\d+)\s*\.", expand=False).str.lstrip("0")
    start, end = row["period"].split("-")
    expected = {p.strftime("%Y%m") for p in pd.period_range(start, end, freq="M")}
    months = sorted(d["기준년월"].unique())
    if set(months) - expected:
        raise ValueError(f"{path.name}: 대상 외 월")
    identified = d.dropna(subset=["id"])
    duplicates = identified.duplicated(["기준년월", "id"], keep=False)
    if duplicates.any():
        raise ValueError(f"{path.name}: 대여소·월 키 중복 {duplicates.sum()}")
    unknown = d[d.id.isna()]
    report = dict(period=row["period"], file=path.name, encoding=encoding, columns=packed(columns),
                  first_month=min(months), last_month=max(months), missing_months=packed(sorted(expected-set(months))),
                  rows=len(d), stations=identified.id.nunique(), missing=nulls, invalid_counts=0,
                  duplicate_station_months=0, missing_id_rows=len(unknown), missing_id_names=packed(sorted(unknown.대여소명.unique())),
                  missing_id_rentals=int(unknown.대여건수.sum()), rentals=int(d.대여건수.sum()), returns=int(d.반납건수.sum()))
    return report, d


def true_count(mask):
    return pc.sum(mask).as_py() or 0


def usage_file(row, path):
    """Read original bytes with the Arrow CSV parser, independently of pandas aggregation."""
    encoding, mapping = inspect_header(path)
    with path.open(encoding=encoding, errors="backslashreplace", newline="") as f:
        cols = next(csv.reader(f))
    core = {target: source for source, target in mapping.items()}
    numeric = [c for c in cols if c.startswith(("운동량", "탄소량", "이동거리", "이용시간"))]
    # Korean labels are decoded only when needed. Keeping binary columns preserves raw ID spelling.
    types = {c: pa.binary() for c in cols}
    types.update({core["hour"]: pa.int64(), core["rentals"]: pa.int64()})
    reader = arrow_csv.open_csv(path,
        read_options=arrow_csv.ReadOptions(skip_rows=1, column_names=cols, block_size=8 << 20),
        convert_options=arrow_csv.ConvertOptions(column_types=types, strings_can_be_null=True,
            null_values=["", "NULL", "null", "NaN", "nan", "\\N"]))
    raw_stations, nulls, invalid_aux, negative_aux = Counter(), Counter(), Counter(), Counter()
    text_columns = [c for c in cols if c not in numeric and c not in core.values()]
    decodable, decode_errors = {}, Counter()
    time_keys = set()
    raw_total = rows = zero = total_labels = 0
    labels = {s.encode(encoding) for s in ("합계", "소계", "총계", "전체")}
    for batch in reader:
        table = pa.Table.from_batches([batch])
        rows += len(batch)
        for col in cols:
            nulls[col] += table[col].null_count
        for col in numeric:
            values = table[col]
            valid = pc.match_substring_regex(values, rb"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
            invalid_aux[col] += true_count(pc.invert(valid))
            # A leading minus with a nonzero digit in the mantissa denotes a negative amount.
            negative_aux[col] += true_count(pc.and_(valid, pc.match_substring_regex(values, rb"^-[0-9.]*[1-9]")))
        for col in text_columns:
            frequencies = pc.value_counts(table[col])
            for value, count in zip(frequencies.field("values").to_pylist(), frequencies.field("counts").to_pylist()):
                if value is None:
                    continue
                if value not in decodable:
                    try:
                        value.decode(encoding)
                        decodable[value] = True
                    except UnicodeDecodeError:
                        decodable[value] = False
                if not decodable[value]:
                    decode_errors[col] += count
                if value in labels:
                    total_labels += count
        counts = table[core["rentals"]]
        if true_count(pc.less(counts, 0)):
            raise ValueError(f"{path.name}: 음수 이용건수")
        raw_total += pc.sum(counts).as_py()
        zero += true_count(pc.equal(counts, 0))
        by_id = table.group_by(core["station_id"]).aggregate([(core["rentals"], "sum")])
        raw_stations.update(dict(zip(by_id.column(0).to_pylist(), by_id.column(1).to_pylist())))
        times = table.group_by([core["date"], core["hour"]]).aggregate([])
        time_keys.update(zip(times.column(0).to_pylist(), times.column(1).to_pylist()))
    if not rows or any(nulls[c] for c in core.values()):
        raise ValueError(f"{path.name}: 필수 열 결측 또는 빈 파일")
    stations = {str(int(k)): n for k, n in raw_stations.items()}
    if len(stations) != len(raw_stations):
        raise ValueError(f"{path.name}: 대여소번호 정규화 충돌")
    timestamps = pd.DatetimeIndex([pd.Timestamp(d.decode(encoding)) + pd.Timedelta(hours=h)
                                   for d, h in time_keys])
    month = pd.Period(row["period"], freq="M")
    calendar = pd.date_range(month.start_time, month.end_time.floor("D"), freq="D")
    observed = timestamps.normalize().unique()
    if any(not 0 <= h < 24 for _, h in time_keys) or not (timestamps.to_period("M") == month).all():
        raise ValueError(f"{path.name}: 일시 범위 오류")
    report = dict(period=row["period"], file=path.name, encoding=encoding, columns=packed(cols), rows=rows,
                  stations=len(stations), first_timestamp=timestamps.min(), last_timestamp=timestamps.max(),
                  observed_days=len(observed), missing_dates=packed(calendar.difference(observed).strftime("%Y-%m-%d").tolist()),
                  missing_city_hours=24*len(calendar)-len(timestamps), missing=packed(+nulls), decode_error_cells=packed(+decode_errors),
                  invalid_auxiliary=packed(+invalid_aux), negative_auxiliary=packed(+negative_aux),
                  invalid_core_rows=0, id_collisions=0, exact_subtotal_label_cells=total_labels,
                  explicit_zero_rows=zero, raw_rentals=raw_total)
    return report, pd.Series(stations, dtype="int64"), timestamps


def check_parquet(row, raw, timestamps):
    output = ROOT / f"data/processed/hourly/{row['period']}.parquet"
    d = pd.read_parquet(output)
    keys = ["station_id", "timestamp"]
    if (list(d) != [*keys, "rentals"] or d.isna().any().any() or d.duplicated(keys).any()
            or not pd.api.types.is_integer_dtype(d.rentals) or (d.rentals < 0).any()
            or not pd.DatetimeIndex(d.timestamp.unique()).sort_values().equals(timestamps.sort_values())):
        raise ValueError(f"{output.name}: Parquet 키·시각·건수 검증 실패")
    totals = d.groupby("station_id").rentals.sum()
    totals.index = totals.index.astype(object)
    pd.testing.assert_series_equal(raw.sort_index(), totals.sort_index(), check_names=False)
    return dict(parquet_rows=len(d), parquet_rentals=int(d.rentals.sum()), raw_parquet_station_totals="match")


def reconcile(period, raw, control, snapshots):
    selected = control[control.기준년월 == period]
    if selected.empty:
        raise ValueError(f"{period}: 대조 월이 없습니다.")
    monthly = selected.dropna(subset=["id"]).set_index("id").대여건수
    delta = pd.concat([raw.rename("hourly"), monthly.rename("monthly")], axis=1).astype("Int64")
    delta.index.name = "station_id"
    delta["period"] = period
    both = delta.hourly.notna() & delta.monthly.notna()
    delta["difference"] = delta.hourly - delta.monthly
    raw_only = delta.monthly.isna()
    monthly_only = delta.hourly.isna()
    unequal = both & delta.difference.ne(0).fillna(False)
    previous = max(s for s in snapshots if s < period)
    closing = min(s for s in snapshots if s >= period)
    report = dict(period=period, hourly_rentals=int(raw.sum()), monthly_rentals=int(selected.대여건수.sum()),
                  hourly_minus_monthly=int(raw.sum()-selected.대여건수.sum()),
                  common_stations=int(both.sum()), unequal_common=int(unequal.sum()),
                  matched_difference=int(delta.difference.sum()), matched_abs_difference=int(delta.difference.abs().sum()),
                  max_abs_station_difference=int(delta.difference.abs().max()) if both.any() else None,
                  hourly_only_ids=int(raw_only.sum()), hourly_only_rentals=int(delta.hourly[raw_only].sum()),
                  monthly_only_ids=int(monthly_only.sum()), monthly_only_rentals=int(delta.monthly[monthly_only].sum()),
                  monthly_no_id_rows=int(selected.id.isna().sum()),
                  monthly_no_id_rentals=int(selected.loc[selected.id.isna(), "대여건수"].sum()),
                  prior_snapshot=previous, closing_snapshot=closing)
    ids = set(raw.index)
    for name, reference in [("prior", snapshots[previous]), ("closing", snapshots[closing]),
                            ("either", snapshots[previous] | snapshots[closing]), ("any", set.union(*snapshots.values()))]:
        missing = ids - reference
        report[f"{name}_unlinked_ids"] = packed(sorted(missing))
        report[f"{name}_linked_stations"] = len(ids)-len(missing)
        report[f"{name}_unlinked_rentals"] = int(raw.reindex(sorted(missing)).sum())
    return report, delta[~both | unequal].reset_index()



def daily_check(row, target, control):
    """Diagnose the two large discrepancies using the city's published daily counts."""
    path = row["path"]
    verify(path, row)
    encoding = csv_encoding(path)
    daily = pd.read_csv(path, encoding=encoding)
    date = pd.to_datetime(daily["대여일자"], format="%Y-%m-%d", errors="raise")
    counts = pd.to_numeric(daily["대여건수"], errors="raise")
    start, end = (pd.Period(m, freq="M") for m in row["period"].split("-"))
    calendar = pd.date_range(start.start_time, end.end_time.floor("D"))
    if (date.duplicated().any() or not date.isin(calendar).all() or counts.isna().any()
            or counts.lt(0).any() or counts.mod(1).ne(0).any()):
        raise ValueError(f"{path.name}: 일별 대조 자료 확인 필요")
    focus = date.dt.strftime("%Y%m").eq(target)
    # Compare Jan 3–31 against the station-month export, Feb 1–16 against observed hours.
    first_day, last_day = (3, 31) if target == "202401" else (1, 16)
    window = date.dt.day.between(first_day, last_day)
    hourly = pd.read_parquet(ROOT / f"data/processed/hourly/{target}.parquet")
    hourly_window = hourly[hourly.timestamp.dt.day.between(first_day, last_day)]
    monthly = control[control.기준년월.eq(target)]
    result = dict(period=row["period"], file=path.name, encoding=encoding, columns=packed(list(daily)),
                  rows=len(daily), first_date=date.min().date(), last_date=date.max().date(),
                  missing_dates=packed(calendar.difference(date).strftime("%Y-%m-%d").tolist()),
                  missing=missing_counts(daily), invalid_counts=0, file_rentals=int(counts.sum()),
                  target_month=target, interval_first_day=first_day, interval_last_day=last_day,
                  city_daily_full=int(counts[focus].sum()), city_daily_interval=int(counts[focus & window].sum()),
                  city_daily_outside=int(counts[focus & ~window].sum()), hourly_full=int(hourly.rentals.sum()),
                  hourly_interval=int(hourly_window.rentals.sum()), station_monthly_full=int(monthly.대여건수.sum()))
    if target == "202401":
        pair = pd.concat([hourly_window.groupby("station_id").rentals.sum(),
                          monthly.dropna(subset=["id"]).set_index("id").대여건수], axis=1, join="inner")
        result.update(interval_common=len(pair), interval_equal=int(pair.rentals.eq(pair.대여건수).sum()),
                      interval_abs_difference=int((pair.rentals - pair.대여건수).abs().sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="202307")
    parser.add_argument("--end", default="202606")
    args = parser.parse_args()
    sources = catalog()
    expected = [p.strftime("%Y%m") for p in pd.period_range(args.start, args.end, freq="M")]
    usage = sorted((r for r in sources if r["dataset_id"] == "OA-15245" and r["period"] in expected),
                   key=lambda r: r["period"])
    if not expected or [r["period"] for r in usage] != expected:
        parser.error("대상 월 누락, 중복 또는 잘못된 기간")
    snapshots, station_reports, monthly_reports, controls = {}, [], [], []
    last = None
    for r in sorted(sources, key=lambda r: r["period"]):
        if r["dataset_id"] == "OA-13252":
            verify(r["path"], r)
            report, d = station_snapshot(r)
            if last is not None:
                common = d.index.intersection(last.index)
                current, before = d.loc[common], last.loc[common]
                report["renamed_since_prior"] = int(current.iloc[:, 0].str.strip().ne(before.iloc[:, 0].str.strip()).sum())
                coords = ["위도", "경도"]
                report["coordinates_changed_since_prior"] = int((current[coords].astype(float) != before[coords].astype(float)).any(axis=1).sum())
            snapshots[r["period"]] = set(d.index)
            last = d
            station_reports.append(report)
        elif r["dataset_id"] == "OA-15249":
            verify(r["path"], r)
            report, d = monthly_file(r)
            monthly_reports.append(report)
            controls.append(d)
    control = pd.concat(controls, ignore_index=True)
    reports, comparisons, differences = [], [], []
    for row in usage:
        verify(row["path"], row)
        with usage_input(row["path"]) as readable:
            report, raw, hours = usage_file(row, readable)
            if readable != row["path"]:
                # This export quotes each value. Independently extract station from the
                # first three fields and rentals from the five numeric fields at the end.
                original_totals = Counter()
                with row["path"].open("rb") as stream:
                    next(stream)
                    for line in stream:
                        station = int(line.split(b'","', 3)[2])
                        rentals = int(line.rsplit(b',"', 5)[1].removesuffix(b'"'))
                        original_totals[str(station)] += rentals
                pd.testing.assert_series_equal(pd.Series(original_totals).sort_index(), raw.sort_index())

        report.update(check_parquet(row, raw, hours))
        comparison, detail = reconcile(row["period"], raw, control, snapshots)
        reports.append(report)
        comparisons.append(comparison)
        differences.append(detail)
        print(row["period"], report["raw_rentals"], comparison["hourly_minus_monthly"], flush=True)
    # Keep partial checks outside the versioned complete-period reports.
    all_months = sorted(r["period"] for r in sources if r["dataset_id"] == "OA-15245")
    dest = META if expected == all_months else DETAIL / f"{expected[0]}_{expected[-1]}"
    daily_reports = []
    for row in sources:
        if row["dataset_id"] == "OA-14994":
            target = {"202401-202406": "202401", "202501-202506": "202502"}[row["period"]]
            if target in expected:
                daily_reports.append(daily_check(row, target, control))
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in [("coverage", reports), ("reconciliation", comparisons), ("monthly", monthly_reports),
                       ("stations", station_reports)]:
        pd.DataFrame(rows).sort_values("period").to_csv(dest / f"{name}.csv", index=False, encoding="utf-8-sig")
    if daily_reports:
        pd.DataFrame(daily_reports).to_csv(dest / "daily_checks.csv", index=False, encoding="utf-8-sig")
    DETAIL.mkdir(parents=True, exist_ok=True)
    pd.concat(differences, ignore_index=True).to_csv(DETAIL / f"station_differences_{expected[0]}_{expected[-1]}.csv", index=False)


if __name__ == "__main__":
    main()
