"""Retrospective policies on intact station-day-hour arrays. Never use imputed donors."""

import hashlib

import numpy as np
import pandas as pd

from daytype_clustering import calendar
from eda_panel import ROOT, TRAIN, confidence_states
from extended_features import SEASONS

OUT = ROOT / "results/metrics/missing_sensitivity"
POLICIES = (
    "observed",
    "all_zero",
    "isolated_zero",
    "active_zero",
    "linear",
    "dow_mean",
    "lag24",
    "lag168",
    "moving_mean",
    "hybrid",
)
STATES = ("unknown", "observed", "isolated_gap", "active_day_gap", "city_gap")
MANIFEST = "528ce53dfb2b9cee5159eac5d0430531ceeddf43dbd7a2856ce4c45993d60a03"


def checked_inputs(root):
    path = root / "data/metadata/packaged_files.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("Expected PR #5 packaged_files.csv")
    files = pd.read_csv(path).set_index("path")

    def read(name):
        src = root / name
        with src.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != files.at[name, "sha256"]:
            raise ValueError(f"Input mismatch: {name}")
        return pd.read_parquet(src)

    prior = pd.read_csv(
        ROOT / "results/metrics/daytype_clustering/assignments.csv", dtype={"station_id": str}
    )
    ids = pd.Index(prior.station_id, name="station_id")
    if len(ids) != 1938 or not ids.is_unique:
        raise ValueError("Unexpected PR #7 common cohort")
    stations = read("data/metadata/station_snapshots.parquet")
    for period in ("202306", "202312", "202406", "202412"):
        known = stations.loc[stations.period.eq(period), "대여소번호"]
        if not ids.isin(known).all():
            raise ValueError("Missing training semester evidence")
    parts = []
    for m in TRAIN:
        d = read(f"data/processed/hourly/{m.strftime('%Y%m')}.parquet")
        hours = pd.date_range(m.start_time, periods=m.days_in_month * 24, freq="h")
        if d.timestamp.nunique() != len(hours):
            raise ValueError("Unexpected city gap in training")
        sub = d[d.station_id.isin(ids)]
        g = sub.pivot(index="station_id", columns="timestamp", values="rentals").reindex(
            index=ids, columns=hours
        )
        parts.append(g.to_numpy(dtype="float32").reshape(len(ids), -1, 24))
    feb = read("data/processed/hourly/202502.parquet")
    feb_hours = pd.date_range("2025-02-01", periods=28 * 24, freq="h")
    available = feb_hours.isin(feb.timestamp.unique())
    if not np.array_equal(available, feb_hours.day <= 16):
        raise ValueError("February 2025 city gap changed")
    # Use the actual outage mask and a station's actual February observations to audit every policy.
    sample = feb[feb.station_id.eq(ids[0])].set_index("timestamp").rentals.reindex(feb_hours)
    raw = sample.to_numpy(dtype="float32").reshape(1, 28, 24)
    flags = classify(raw, available)
    for policy in POLICIES:
        v = fill(raw, flags, feb_hours[::24], policy)
        if np.isfinite(v[:, 16:]).any() or not (flags[:, 16:] == 4).all():
            raise ValueError(f"{policy} restored a city outage")
    dates = pd.date_range(TRAIN[0].start_time, TRAIN[-1].end_time.normalize(), freq="D")
    return ids, dates, np.concatenate(parts, axis=1)


def classify(raw, city=None):
    n, days, hours = raw.shape
    if city is None:
        city = np.ones(days * hours, dtype=bool)
    return confidence_states(raw.reshape(n, -1), np.ones(n, dtype=bool), city).reshape(raw.shape)


def linear_values(raw, limit):
    """Interpolate only bounded runs no longer than limit in the same local day."""
    h = np.arange(24, dtype=np.int8)
    ok = np.isfinite(raw)
    left = np.maximum.accumulate(np.where(ok, h, -24), axis=2)
    right = np.minimum.accumulate(np.where(ok, h, 48)[:, :, ::-1], axis=2)[:, :, ::-1]
    width = right - left
    valid = (~ok) & (left >= 0) & (right < 24) & (width - 1 <= limit)
    a = np.take_along_axis(raw, left.clip(0, 23), axis=2)
    b = np.take_along_axis(raw, right.clip(0, 23), axis=2)
    return np.where(valid, a + (b - a) * (h - left) / np.maximum(width, 1), np.nan), width - 1


def fill(raw, flags, dates, policy):
    if policy == "observed":
        return raw
    eligible = (flags == 2) | (flags == 3)
    out = raw.copy()
    if policy in ("isolated_zero", "active_zero", "all_zero"):
        mask = {
            "isolated_zero": flags == 2,
            "active_zero": eligible,
            "all_zero": (flags != 1) & (flags != 4),
        }[policy]
        out[mask] = 0
        return out
    donor = np.full_like(raw, np.nan)
    if policy == "linear":
        donor, _ = linear_values(raw, 6)
    elif policy == "dow_mean":
        for wd in range(7):
            group = dates.dayofweek == wd
            block = raw[:, group]
            counts = np.isfinite(block).sum(axis=1)
            mean = np.nansum(block, axis=1, dtype=float) / np.maximum(counts, 1)
            donor[:, group] = np.where(counts >= 4, mean, np.nan)[:, None, :]
    elif policy in ("lag24", "lag168"):
        step = 1 if policy == "lag24" else 7
        donor[:, step:] = raw[:, :-step]
    elif policy == "moving_mean":
        count = np.zeros(raw.shape, dtype=np.int8)
        total = np.zeros_like(raw)
        for shift in (1, 2, 3):
            previous = raw[:, :, :-shift]
            count[:, :, shift:] += np.isfinite(previous)
            total[:, :, shift:] += np.nan_to_num(previous)
        donor = np.where(count >= 2, total / np.maximum(count, 1), np.nan)
    elif policy == "hybrid":
        donor, width = linear_values(raw, 3)
        previous = np.full_like(raw, np.nan)
        previous[:, 7:] = raw[:, :-7]
        donor = np.where((width >= 4) & (width <= 6), previous, donor)
        donor[flags == 2] = 0
    else:
        raise ValueError(policy)
    out[eligible] = donor[eligible]
    return out


def masks_for_test(raw, kind, seed):
    rng = np.random.default_rng(seed)
    observed = np.isfinite(raw)
    if kind == "random":
        mask = rng.random(raw.shape) < 0.08
    elif kind == "block":
        # With probability .32 per day, conceal one entire six-hour calendar interval.
        start = rng.integers(0, 19, raw.shape[:2])[:, :, None]
        mask = (
            (rng.random(raw.shape[:2])[:, :, None] < 0.32)
            & (np.arange(24) >= start)
            & (np.arange(24) < start + 6)
        )
    elif kind == "hour_pattern":
        gap = 1 - observed.mean(axis=1, keepdims=True)
        norm = (gap * observed).sum(axis=(1, 2)) / np.maximum(observed.sum(axis=(1, 2)), 1)
        mask = rng.random(raw.shape) < np.minimum(
            0.65, 0.08 * gap / np.maximum(norm[:, None, None], 0.001)
        )
    else:
        raise ValueError(kind)
    return mask & observed


def write(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def missing_structure(ids, dates, raw, flags):
    from eda_panel import runs

    h = np.arange(24)
    masks = calendar(dates)
    day_type = np.select([masks["holiday"], masks["weekend"]], ["holiday", "weekend"], default="weekday")
    write(
        "calendar",
        pd.DataFrame(
            {
                "date": dates,
                "day_type": day_type,
                "is_holiday": masks["holiday"],
                "axis_A": np.where(masks["holiday"], "excluded", day_type),
                "axis_B": np.where(masks["weekday"], "weekday", "rest"),
            }
        ),
    )
    volumes = np.nansum(raw, axis=(1, 2), dtype=float)
    quartile = np.asarray(pd.qcut(volumes, 4, labels=False)) + 1
    per_station, run_rows, groups = [], [], []
    for i, sid in enumerate(ids):
        counts = np.bincount(flags[i].ravel(), minlength=5)
        starts, stops = runs(~np.isfinite(raw[i].ravel()))
        lengths = stops - starts
        per_station.append(
            dict(
                station_id=sid,
                quartile=quartile[i],
                rentals=int(volumes[i]),
                missing_rate=1 - counts[1] / counts.sum(),
                runs=len(lengths),
                longest=lengths.max(initial=0),
                **dict(zip(STATES, counts)),
            )
        )
        for lo, hi in [(1, 1), (2, 5), (6, 23), (24, 167), (168, 10**9)]:
            part = lengths[(lengths >= lo) & (lengths <= hi)]
            run_rows.append((quartile[i], lo, hi, len(part), part.sum()))
    station = pd.DataFrame(per_station)
    write("station_missing", station)
    run = pd.DataFrame(run_rows, columns=["quartile", "min_hours", "max_hours", "runs", "hours"])
    write("gap_lengths", run.groupby(["quartile", "min_hours", "max_hours"], as_index=False).sum())

    def count(dim, key, v):
        freq = np.bincount(v.ravel(), minlength=5)
        groups.append(
            dict(
                dimension=dim,
                group=key,
                calendar_hours=int(freq.sum()),
                missing_rate=1 - freq[1] / freq.sum(),
                **dict(zip(STATES, freq)),
            )
        )

    for i in h:
        count("hour", i, flags[:, :, i])
    for i in range(7):
        count("weekday", i, flags[:, dates.dayofweek == i])
    for m in TRAIN:
        count("month", str(m), flags[:, dates.to_period("M") == m])
    for s, months in SEASONS.items():
        count("season", s, flags[:, dates.month.isin(months)])
    for s in ("weekday", "weekend", "holiday"):
        count("daytype", s, flags[:, masks[s]])
    for q in range(1, 5):
        count("volume_quartile", q, flags[quartile == q])
    write("missing_structure", groups)
    return station
