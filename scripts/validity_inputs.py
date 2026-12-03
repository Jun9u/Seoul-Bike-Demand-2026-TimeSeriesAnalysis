"""Read training panels only. A policy supplies station × calendar day × 24 with NaN for unknown."""
import argparse
from functools import lru_cache, partial
import re

import numpy as np
import pandas as pd

from daytype_clustering import calendar, profile
from extended_features import ROOT, features, panel

OUT = ROOT / "results/metrics/cluster_validity"
CACHE = ROOT / "data/processed/cluster_validity"
DAY_TYPES = ("weekday_original", "weekend_original", "weekday", "weekend", "holiday", "off")
VIEWS = {"joint": DAY_TYPES[:2], "weekday": ("weekday",), "weekend": ("weekend",), "off": ("off",)}


def save(name, frame, directory=OUT):
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / name, index=False, float_format="%.11g",
                 compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)


def policy_name(value):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise ValueError("Use a lowercase policy name")
    return value


def result_writer(alternative):
    directory = OUT if alternative == "observed" else OUT / "alternatives" / policy_name(alternative)
    return partial(save, directory=directory)


def collect(dates, values, ids, policy):
    """New policies can use the same function without changing date classification or fitting."""
    if values.shape != (len(ids), len(dates), 24):
        raise ValueError("Policy panel dimensions do not match the calendar")
    masks = calendar(dates)
    masks["off"] = masks["weekend"] | masks["holiday"]
    for phase in ("full", "early", "late"):
        within = np.ones(len(dates), bool)
        if phase != "full":
            within = (dates < "2024-04-01") if phase == "early" else (dates >= "2024-04-01")
        rows = {}
        for day in DAY_TYPES:
            _, means, support, _ = profile(values, within & masks[day])
            rows["n_"+day] = support
            rows.update({f"{day}_{h:02d}": means[:, h] for h in range(24)})
        frame = pd.DataFrame(rows, index=ids)
        # Reuse exactly the C features used for the 3- and 6-cluster baselines.
        c = features(values, dates, ids, phase)
        frame.join(c.filter(regex="^C_|^q_min168$")).to_parquet(CACHE / f"{policy}_{phase}.parquet")


@lru_cache(maxsize=12)
def frame(policy, phase):
    return pd.read_parquet(CACHE / f"{policy}_{phase}.parquet")


def raw(frame, view):
    days = VIEWS.get(view, (view,))
    values = frame[[f"{day}_{h:02d}" for day in days for h in range(24)]].to_numpy()
    total = values.sum(axis=1, keepdims=True)
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def eligible(f, view, minimum):
    days = VIEWS.get(view, (view,))
    valid = f[["n_"+d for d in days]].min(axis=1).ge(minimum)
    return valid & (raw(f, view).sum(axis=1) > 0)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(ROOT / "results/metrics/daytype_clustering/support.csv",
                           dtype={"station_id": str}).set_index("station_id", verify_integrity=True)
    dates, panels, _ = panel(original.index)
    flags = calendar(dates)
    save("calendar.csv", pd.DataFrame(dict(date=dates, weekend=dates.dayofweek >= 5,
        holiday=flags["holiday"], regular_weekday=flags["weekday"], regular_weekend=flags["weekend"],
        phase=np.where(dates < "2024-04-01", "early", "late"))))
    computed = pd.Series(True, index=original.index)
    for name, values in panels.items():
        for d in ("weekday", "weekend"):
            computed &= profile(values, flags[d])[3]
    np.testing.assert_array_equal(computed, original.common.eq(1))
    ids = original.index[computed]
    assert len(ids) == 1938
    reasons = original.copy()
    reasons["reason"] = np.where(computed, "eligible", "fewer_than_8_days_in_regular_hour_bin")
    save("cohort.csv", reasons.reset_index())
    for policy, values in panels.items():
        collect(dates, values[computed.to_numpy()], ids, policy)
        print(policy, len(ids), flush=True)


def import_policy(path, name):
    name = policy_name(name)
    if name in ("observed", "active_day"):
        raise ValueError("Use a new policy name to preserve the original panels")
    ids = frame("active_day","full").index
    dates = pd.date_range("2023-07-01","2024-12-31")
    with np.load(path, allow_pickle=False) as file:
        incoming = pd.Index(file["station_id"].astype(str))
        idx = incoming.get_indexer(ids)
        if (idx < 0).any() or not pd.DatetimeIndex(file["dates"]).equals(dates):
            raise ValueError("Input must cover the original cohort and exact 550-day training calendar")
        values = file["values"]
        if values.shape != (len(incoming),len(dates),24):
            raise ValueError("Invalid station, date or hour dimension")
        values = values[idx]
        if np.isinf(values).any() or (values < 0).any():
            raise ValueError("Expected nonnegative counts and NaN for unknown hours")
    collect(dates, values, ids, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-policy", nargs=2, metavar=("NAME","NPZ"))
    args = parser.parse_args()
    if args.import_policy:
        name, path = args.import_policy
        import_policy(path,name)
    else:
        prepare()
