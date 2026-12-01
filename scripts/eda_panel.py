"""Read validated monthly Parquet. All grids use hourly Korea local time."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from validate import ROOT, catalog, station_snapshot
from download import verify

TRAIN = pd.period_range("2023-07", "2024-12", freq="M")
FOLLOWUP = pd.period_range("2025-01", "2026-06", freq="M")
LOCAL = ROOT / "data/processed/eda"
METRICS = ROOT / "results/metrics/eda"
FIGURES = ROOT / "results/figures"
SPECIAL = {"9979", "9980"}  # Test station and AS centre, both observed during training.
STATES = ["unknown", "observed", "isolated_gap", "active_day_gap", "city_gap"]


def snapshots():
    result = {}
    for row in catalog():
        if row["dataset_id"] == "OA-13252":
            verify(row["path"], row)
            _, d = station_snapshot(row)
            result[pd.Period(row["period"], freq="M")] = d
    return result


def month_grid(month, reference):
    key = month.strftime("%Y%m")
    d = pd.read_parquet(ROOT / f"data/processed/hourly/{key}.parquet")
    times = pd.date_range(month.start_time, periods=month.days_in_month * 24, freq="h")
    hours = times.get_indexer(d.timestamp)
    sites, ids = pd.factorize(d.station_id, sort=True)
    n = d.rentals.to_numpy()
    if (sites.min() < 0 or hours.min() < 0 or not pd.api.types.is_integer_dtype(n)
            or n.min() < 0 or n.max() >= 2**24):
        raise ValueError(f"{month}: invalid key or count")
    values = np.full((len(ids), len(times)), np.nan, dtype=np.float32)
    values[sites, hours] = n
    observed = np.isfinite(values)
    city_observed = observed.any(axis=0)
    if (observed.sum() != len(d) or len(d) != reference.parquet_rows
            or n.sum() != reference.raw_rentals or (~city_observed).sum() != reference.missing_city_hours):
        raise ValueError(f"{month}: duplicate key or reference mismatch")
    if month == pd.Period("2025-02", freq="M") and not np.array_equal(city_observed, times.day <= 16):
        raise ValueError("Unexpected February 2025 coverage")
    return pd.DataFrame(values, index=ids, columns=times)


def bracket(month, history):
    left = max(s for s in history if s < month)
    right = min(s for s in history if s >= month)
    return history[left].index.intersection(history[right].index)


def confidence_states(values, linked, city_observed):
    """Disjoint labels. Bound single-hour gaps within a local calendar day."""
    if values.shape[1] % 24:
        raise ValueError("Expected whole calendar days")
    obs = np.isfinite(values).reshape(len(values), -1, 24)
    city = np.asarray(city_observed).reshape(1, -1, 24)
    eligible = np.asarray(linked)[:, None, None] & obs.any(axis=2, keepdims=True) & city & ~obs
    state = np.zeros(obs.shape, dtype=np.uint8)
    state[eligible] = 3
    inside = eligible[:, :, 1:-1] & obs[:, :, :-2] & obs[:, :, 2:]
    state[:, :, 1:-1][inside] = 2
    state[obs] = 1
    return np.where(city, state, np.uint8(4)).reshape(values.shape)


def series_values(values, state, policy):
    """Return recorded counts and apply only the chosen zero scenario."""
    if policy == "observed":
        return values
    if policy not in ("isolated", "active_day"):
        raise ValueError(policy)
    fill = state == 2 if policy == "isolated" else (state == 2) | (state == 3)
    return np.where(fill, 0, values)


@dataclass
class MonthQuality:
    month: pd.Period
    ids: pd.Index
    packed: np.ndarray
    totals: np.ndarray
    city_observed: np.ndarray


def quality_record(month, grid):
    v = grid.to_numpy()
    obs = np.isfinite(v)
    return MonthQuality(month, grid.index, np.packbits(obs, axis=1),
                        np.nansum(v, axis=1, dtype=np.float64).astype("int64"), obs.any(axis=0))


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges[::2], edges[1::2]


def station_quality(records, history):
    """Unpack observation flags, never the 36-month matrix of rental counts."""
    ids = sorted(set().union(*(r.ids for r in records), *(h.index for h in history.values())))
    ids = pd.Index(ids, name="station_id")
    hours = np.concatenate([r.city_observed for r in records])
    calendar = pd.date_range(records[0].month.start_time, periods=len(hours), freq="h")
    bits, monthly_totals = [], []
    for r in records:
        pos = ids.get_indexer(r.ids)
        block = np.zeros((len(ids), r.packed.shape[1]), dtype=np.uint8)
        block[pos] = r.packed
        bits.append(block)
        total = np.zeros(len(ids), dtype="int64")
        total[pos] = r.totals
        monthly_totals.append(total)
    packed = np.concatenate(bits, axis=1)  # each full day is exactly three bytes
    totals = np.stack(monthly_totals, axis=1)
    keys = sorted(history)
    result = []
    for i, sid in enumerate(ids):
        obs = np.unpackbits(packed[i]).astype(bool)
        at = np.flatnonzero(obs)
        months = sum(bool(b[i].any()) for b in bits)
        flags = [sid in history[k].index for k in keys]
        pattern = "".join("1" if b else "0" for b in flags)
        if sid in SPECIAL:
            label = "special"
        elif all(flags):
            label = "all_snapshots"
        elif not any(flags):
            label = "unlisted"
        elif flags == sorted(flags):
            label = "entry_candidate"
        elif flags == sorted(flags, reverse=True):
            label = "exit_candidate"
        else:
            label = "intermittent"
        first, last = (at[0], at[-1]) if at.size else (0, -1)
        internal = hours[first:last+1] & ~obs[first:last+1]
        a, b = runs(internal)
        lengths = b-a
        result.append((sid, label, pattern, calendar[first] if at.size else pd.NaT,
                       calendar[last] if at.size else pd.NaT, months, obs.reshape(-1, 24).any(axis=1).sum(),
                       at.size, int(totals[i].sum()), internal.sum(), lengths.max(initial=0),
                       (lengths == 1).sum(), ((lengths >= 2) & (lengths < 6)).sum(),
                       ((lengths >= 6) & (lengths < 24)).sum(), (lengths >= 24).sum()))
    cols = ["station_id", "history", "snapshot_flags", "first", "last", "months", "days",
            "hours", "rentals", "internal_missing", "longest_gap", "runs_1h", "runs_2_5h",
            "runs_6_23h", "runs_24h_plus"]
    frame = pd.DataFrame(result, columns=cols).set_index("station_id")
    frame["day_coverage"] = frame.days / (len(hours) // 24)
    frame["hour_coverage"] = frame.hours / len(hours)
    frame["rentals_per_calendar_day"] = frame.rentals / (len(hours) // 24)
    return frame


def location_changes(history):
    """Largest distance between consecutive available coordinates under the same ID."""
    fixes = []
    for month in sorted(history):
        d = history[month][["위도", "경도"]].apply(pd.to_numeric, errors="coerce")
        fixes.append(d[d["위도"].between(37, 38) & d["경도"].between(126, 128)])
    points = pd.concat(fixes)
    prev = points.groupby(level=0).shift()
    lat, lon = np.radians(points.to_numpy()).T
    old_lat, old_lon = np.radians(prev.to_numpy()).T
    a = np.sin((lat-old_lat)/2)**2 + np.cos(lat)*np.cos(old_lat)*np.sin((lon-old_lon)/2)**2
    dist = 2*6371000*np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return pd.Series(dist, index=points.index).groupby(level=0).max().rename("max_coordinate_shift_m")


def export_month(month, grid, ids, history):
    """Long panel for a fixed training cohort. Nullable original + disjoint evidence state."""
    values = grid.reindex(ids).to_numpy()
    city = grid.notna().any(axis=0).to_numpy()
    state = confidence_states(values, ids.isin(bracket(month, history)), city)
    n = len(grid.columns)
    table = pd.DataFrame({
        "station_id": pd.Categorical.from_codes(np.repeat(np.arange(len(ids)), n), ids),
        "timestamp": np.tile(grid.columns.to_numpy(), len(ids)),
        "observed_rentals": pd.array(values.ravel(), dtype="Int32"),
        "status": pd.Categorical.from_codes(state.ravel(), STATES),
    })
    dest = LOCAL / "panel"
    dest.mkdir(parents=True, exist_ok=True)
    table.to_parquet(dest / f"{month.strftime('%Y%m')}.parquet", index=False)
