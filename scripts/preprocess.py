"""Aggregate monthly Seoul bike usage CSVs by station and hour.

Run from the repository root. Missing station-hours are NOT filled with zero.
"""
import argparse
import csv
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from usage_input import usage_input

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "usage"
OUT = ROOT / "data" / "processed"

ALIASES = {
    "date": ("대여일자", "대여일시"),
    "hour": ("대여시간", "대여시간대"),
    "station_id": ("대여소번호",),
    "rentals": ("이용건수",),
}


def month_from_name(path):
    match = re.search(r"(?<!\d)(20\d{4}|\d{4})$", path.stem)
    if not match:
        raise ValueError(f"월을 확인할 수 없는 파일명: {path.name}")
    value = match.group(1)
    value = "20" + value if len(value) == 4 else value
    return pd.Period(pd.to_datetime(value, format="%Y%m"), freq="M")


def csv_encoding(path):
    with path.open("rb") as stream:
        header = stream.readline()
    if header.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    try:
        header.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        header.decode("cp949")
        return "cp949"


def inspect_header(path):
    encoding = csv_encoding(path)
    with path.open(encoding=encoding, errors="backslashreplace", newline="") as stream:
        columns = next(csv.reader(stream))
    mapping = {}
    for target, aliases in ALIASES.items():
        matched = [c for c in columns if c.strip() in aliases]
        if len(matched) != 1:
            raise ValueError(f"{path.name}: {target} 열 확인 필요. 실제 열: {list(columns)}")
        mapping[matched[0]] = target
    return encoding, mapping


def normalize_id(value):
    value = re.sub(r"^([0-9]+)\.0+$", r"\1", value.strip())
    return re.sub(r"^0+(?=[0-9]+$)", "", value)


def aggregate(path, month, chunksize):
    with usage_input(path) as readable:
        return aggregate_csv(readable, month, chunksize)


def aggregate_csv(path, month, chunksize):
    encoding, mapping = inspect_header(path)
    parts = []
    raw_rows = 0
    raw_ids = {}
    with pd.read_csv(
        path, encoding=encoding, encoding_errors="backslashreplace",
        usecols=list(mapping), dtype="category",
        chunksize=chunksize,
    ) as reader:
        for chunk in reader:
            chunk = chunk.rename(columns=mapping)
            dates = chunk["date"].map(
                lambda v: pd.to_datetime(v.strip(), format="mixed", errors="coerce"), na_action="ignore"
            ).astype("datetime64[ns]")
            hours = pd.to_numeric(chunk["hour"], errors="coerce")
            counts = pd.to_numeric(chunk["rentals"], errors="coerce")
            for original in chunk["station_id"].cat.categories:
                if re.search(r"\\x[0-9a-fA-F]{2}", original):
                    raise ValueError(f"{path.name}: 대여소번호 인코딩 오류")
                station = normalize_id(original)
                if raw_ids.setdefault(station, original) != original:
                    raise ValueError(f"{path.name}: 대여소번호 정규화 충돌 ({station})")
            stations = chunk["station_id"].map(normalize_id, na_action="ignore")
            valid = (
                dates.notna()
                & (dates.dt.to_period("M") == month)
                & hours.between(0, 23)
                & (hours % 1 == 0)
                & counts.notna()
                & counts.ge(0)
                & (counts % 1 == 0)
                & stations.notna()
                & stations.ne("")
            ).fillna(False)
            if not valid.all():
                raise ValueError(
                    f"{path.name}: 유효하지 않은 행 {int((~valid).sum())}개. "
                    f"날짜, 시간, 대여소번호, 이용건수 및 파일 월을 확인하세요. "
                    f"예시: {chunk.loc[~valid].head(3).to_dict('records')}"
                )
            tidy = pd.DataFrame({
                "station_id": stations,
                "timestamp": dates.dt.normalize() + pd.to_timedelta(hours.astype("int64"), unit="h"),
                "rentals": counts.astype("int64"),
            })
            raw_rows += len(tidy)
            parts.append(tidy.groupby(["station_id", "timestamp"], as_index=False, observed=True)["rentals"].sum())

    if not parts:
        raise ValueError(f"빈 파일: {path.name}")
    result = (
        pd.concat(parts, ignore_index=True)
        .groupby(["station_id", "timestamp"], as_index=False, observed=True)["rentals"].sum()
    )
    if result.empty:
        raise ValueError(f"관측 행이 없는 파일: {path.name}")
    month_str = month.strftime("%Y%m")
    target = OUT / "hourly" / f"{month_str}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    result["station_id"] = result["station_id"].astype("string")
    result.sort_values(["station_id", "timestamp"], inplace=True, ignore_index=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        result.to_parquet(temporary, index=False)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    report = {
        "month": month_str,
        "file": path.name,
        "raw_rows": raw_rows,
        "observed_station_hours": len(result),
        "stations": result["station_id"].nunique(),
        "observed_dates": result["timestamp"].dt.normalize().nunique(),
        "calendar_days": month.days_in_month,
        "first_timestamp": result["timestamp"].min(),
        "last_timestamp": result["timestamp"].max(),
        "total_rentals": int(result["rentals"].sum()),
    }
    print(report, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", help="YYYYMM, inclusive")
    parser.add_argument("--end", help="YYYYMM, inclusive")
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()
    if args.chunksize < 1:
        parser.error("--chunksize must be positive")

    paths = sorted(RAW.glob("*.csv"))
    if not paths:
        parser.error(f"No CSV files in {RAW}")
    files = {}
    for path in paths:
        month = month_from_name(path)
        if month in files:
            raise ValueError(f"중복 월 파일: {files[month].name}, {path.name}")
        files[month] = path
    start = pd.Period(pd.to_datetime(args.start, format="%Y%m"), freq="M") if args.start else min(files)
    end = pd.Period(pd.to_datetime(args.end, format="%Y%m"), freq="M") if args.end else max(files)
    if start > end:
        parser.error("--start must be <= --end")
    expected = pd.period_range(start, end, freq="M")
    missing = [str(m) for m in expected if m not in files]
    if missing:
        raise ValueError(f"누락된 월별 파일: {', '.join(missing)}")

    reports = [aggregate(files[m], m, args.chunksize) for m in expected]
    report_path = OUT / f"coverage_{start.strftime('%Y%m')}_{end.strftime('%Y%m')}.csv"
    pd.DataFrame(reports).to_csv(report_path, index=False, encoding="utf-8-sig")
    print(f"검사 결과: {report_path}")


if __name__ == "__main__":
    main()
