"""Verify the published analysis inputs or rebuild the station table from the pinned originals."""
import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from download import ROOT, verify
from validate import catalog, station_snapshot

STATION_FILE = Path("data/metadata/station_snapshots.parquet")
HOURLY = Path("data/processed/hourly")
MONTHS = pd.period_range("2023-07", "2026-06", freq="M")


def original_snapshots():
    result = {}
    for row in catalog():
        if row["dataset_id"] == "OA-13252":
            verify(row["path"], row)
            _, frame = station_snapshot(row)
            result[pd.Period(row["period"], freq="M")] = frame
    return result


def read_station_table(path):
    d = pd.read_parquet(path).set_index(["period", "대여소번호"], verify_integrity=True)
    return d.where(d.notna(), float("nan"))  # Match missing cells from the XLSX reader.


def snapshots():
    path = ROOT / STATION_FILE
    if not path.exists():
        return original_snapshots()
    data = read_station_table(path)
    return {pd.Period(period, freq="M"): data.xs(period) for period in data.index.unique("period")}


def rebuild_stations():
    originals = original_snapshots()
    data = pd.concat({m.strftime("%Y%m"): f for m, f in originals.items()}, names=["period", "대여소번호"])
    path = ROOT / STATION_FILE
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        data.reset_index().to_parquet(tmp, index=False)
        check = read_station_table(tmp)
        pd.testing.assert_frame_equal(data, check)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{path.name}: {len(originals)} snapshots, {len(data):,} records, {path.stat().st_size:,} bytes")


def check_release():
    paths = {HOURLY / f"{m.strftime('%Y%m')}.parquet" for m in MONTHS}
    if {p.relative_to(ROOT) for p in (ROOT / HOURLY).glob("*.parquet")} != paths:
        raise ValueError("Expected exactly 36 monthly Parquet files")
    with (ROOT / "data/metadata/packaged_files.csv").open(encoding="utf-8", newline="") as stream:
        files = list(csv.DictReader(stream))
    expected = paths | {STATION_FILE}
    if len(files) != len(expected) or {Path(r["path"]) for r in files} != expected:
        raise ValueError("Published manifest does not match the expected paths")
    for row in files:
        verify(ROOT / row["path"], row)

    station_counts = pd.read_csv(ROOT / "data/metadata/stations.csv", dtype={"period": str})
    counts = {m.strftime("%Y%m"): len(d) for m, d in snapshots().items()}
    if counts != station_counts.set_index("period").rows.to_dict():
        raise ValueError("Station snapshot counts differ from original verification")

    reference = pd.read_csv(ROOT / "data/metadata/coverage.csv", dtype={"period": str}).set_index("period")
    ids, total_rows, total_rentals = set(), 0, 0
    for m in MONTHS:
        key = m.strftime("%Y%m")
        d = pd.read_parquet(ROOT / HOURLY / f"{key}.parquet")
        if (list(d) != ["station_id", "timestamp", "rentals"] or d.isna().any().any()
                or not pd.api.types.is_integer_dtype(d.rentals) or d.rentals.le(0).any()
                or d.duplicated(["station_id", "timestamp"]).any()):
            raise ValueError(f"{key}: invalid schema, counts or duplicate station-hour")
        sites = pd.Index(d.station_id.unique())
        if not sites.str.fullmatch(r"[0-9]+").all():
            raise ValueError(f"{key}: invalid station ID")
        times = pd.DatetimeIndex(d.timestamp.unique()).sort_values()
        calendar = pd.date_range(m.start_time, m.end_time.floor("h"), freq="h")
        expected_times = calendar[calendar.day <= 16] if key == "202502" else calendar
        if not times.equals(expected_times):
            raise ValueError(f"{key}: hourly observation calendar changed")
        row = reference.loc[key]
        n = int(d.rentals.sum())
        if (len(d) != row.parquet_rows or len(sites) != row.stations or n != row.raw_rentals
                or n != row.parquet_rentals or row.raw_parquet_station_totals != "match"):
            raise ValueError(f"{key}: differs from original verification")
        ids.update(sites)
        total_rows += len(d)
        total_rentals += n
    if (total_rows, total_rentals, len(ids)) != (37_752_086, 121_613_389, 2_936):
        raise ValueError("Full-period totals differ from original verification")
    print(f"{len(paths)} months, {sum((ROOT / p).stat().st_size for p in paths):,} bytes, "
          f"{total_rows:,} unique station-hours, {total_rentals:,} rentals, {len(ids):,} stations. "
          f"{len(files)} SHA-256 digests verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-stations", action="store_true", help="검증된 원본 XLSX에서 통합 명부 재작성")
    if parser.parse_args().rebuild_stations:
        rebuild_stations()
    else:
        check_release()
