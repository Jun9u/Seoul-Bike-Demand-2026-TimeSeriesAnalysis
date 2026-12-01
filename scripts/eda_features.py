"""Training-only cohorts, behavioural profiles and descriptive aggregates."""
import numpy as np
import pandas as pd

from eda_panel import SPECIAL, TRAIN, bracket, confidence_states, series_values

POLICIES = ("observed", "isolated", "active_day")
BINS = [f"{kind}_{h:02d}" for kind in ("weekday", "weekend") for h in range(24)]


def cohorts(q):
    seen = q.hours.gt(0)
    ordinary = seen & ~q.index.isin(SPECIAL)
    persistent = ordinary & q.history.eq("all_snapshots") & q.months.eq(len(TRAIN))
    main = persistent & q.day_coverage.ge(.90)
    return {"observed_all": seen, "except_special": ordinary, "persistent": persistent,
            "days80": persistent & q.day_coverage.ge(.80), "days90_main": main,
            "days98": persistent & q.day_coverage.ge(.98),
            "main_hours50": main & q.hour_coverage.ge(.50),
            "main_shift_under_200m": main & q.max_coordinate_shift_m.lt(200),
            "main_at_least_5_per_day": main & q.rentals_per_calendar_day.ge(5)}


def training_arrays(grids, history):
    panel = pd.concat(grids, axis=1).sort_index()
    state = np.empty(panel.shape, dtype=np.uint8)
    offset = 0
    for m, g in zip(TRAIN, grids, strict=True):
        right = offset + len(g.columns)
        state[:, offset:right] = confidence_states(panel.iloc[:, offset:right].to_numpy(),
            panel.index.isin(bracket(m, history)), g.notna().any(axis=0).to_numpy())
        offset = right
    return panel, state


def means48(days, weekend, use):
    means, counts = [], []
    for group in (~weekend, weekend):
        a = days[:, group & use, :]
        n = np.isfinite(a).sum(axis=1)
        s = np.nansum(a, axis=1, dtype="float64")
        means.append(np.divide(s, n, out=np.full_like(s, np.nan), where=n > 0))
        counts.append(n)
    return np.hstack(means), np.hstack(counts)


def normalize(rows):
    return rows / rows.sum(axis=1, keepdims=True)


def features(panel, state):
    dates = panel.columns[::24]
    weekend = dates.dayofweek >= 5
    even_week = ((dates - pd.Timestamp("2023-06-26")).days // 7) % 2 == 0
    all_days = np.ones(len(dates), dtype=bool)
    summaries, profiles = [], {}
    for policy in POLICIES:
        pieces = []
        for i in range(0, len(panel), 64):
            sub = panel.iloc[i:i+64]
            v = series_values(sub.to_numpy(), state[i:i+64], policy)
            days = v.reshape(len(sub), -1, 24)
            mu, support = means48(days, weekend, all_days)
            even, n_even = means48(days, weekend, even_week)
            odd, n_odd = means48(days, weekend, ~even_week)
            tv = .5 * np.abs(normalize(even) - normalize(odd)).sum(axis=1)
            tv[np.minimum(n_even.min(axis=1), n_odd.min(axis=1)) < 4] = np.nan
            mean = np.nanmean(v, axis=1, dtype="float64")
            sd = np.nanstd(v, axis=1, dtype="float64")
            ratio = mu[:, 24:].mean(axis=1) / mu[:, :24].mean(axis=1)
            summaries.append(pd.DataFrame({"policy": policy, "usable_hours": np.isfinite(v).sum(axis=1),
                "mean": mean, "sd": sd, "cv": sd / mean, "min_bin_days": support.min(axis=1),
                "weekend_weekday_ratio": ratio, "split_week_tv": tv}, index=sub.index))
            pieces.append(pd.DataFrame(mu, index=sub.index, columns=BINS))
        profiles[policy] = pd.concat(pieces)
    return pd.concat(summaries).rename_axis("station_id"), profiles


def compare(q, masks, summaries, hours):
    result = []
    for label, mask in masks.items():
        s = q[mask]
        for policy in POLICIES:
            v = summaries[summaries.policy.eq(policy)].loc[s.index]
            result.append(dict(cohort=label, policy=policy, stations=len(s), rentals=int(s.rentals.sum()),
                rental_share=s.rentals.sum()/q.rentals.sum(), day_coverage=s.day_coverage.mean(),
                observed_coverage=s.hour_coverage.mean(), usable_coverage=v.usable_hours.sum()/(len(s)*hours),
                assumed_zero_hours=int(v.usable_hours.sum()-s.hours.sum()),
                mean_per_usable_hour=s.rentals.sum()/v.usable_hours.sum(),
                supported_48=int(v.min_bin_days.ge(8).sum())))
    return pd.DataFrame(result)


def shape_checks(profiles, summaries, ids):
    """Total variation distance (0–1) for unit-sum 48-bin profiles."""
    rng = np.random.default_rng(2026)
    pairs = rng.integers(len(ids), size=(20000, 2))
    left, right = pairs[pairs[:, 0] != pairs[:, 1]].T
    baseline = normalize(profiles["observed"].loc[ids].to_numpy())
    rows = []
    for policy in POLICIES:
        s = summaries[summaries.policy.eq(policy)].loc[ids]
        p = normalize(profiles[policy].loc[ids].to_numpy())
        valid = s.min_bin_days.ge(8).to_numpy()
        both = valid[left] & valid[right]
        between = .5*np.abs(p[left[both]]-p[right[both]]).sum(axis=1)
        switch = .5*np.abs(p-baseline).sum(axis=1)
        base_supported = summaries[summaries.policy.eq("observed")].loc[ids].min_bin_days.ge(8)
        split = s.loc[valid, "split_week_tv"].dropna()
        rows.append(dict(policy=policy, supported=int(valid.sum()), split_stations=len(split),
            split_week_tv_median=split.median(), split_week_tv_p90=split.quantile(.90),
            sampled_pairs=int(both.sum()), between_tv_median=np.median(between),
            vs_observed_tv_median=np.nanmedian(switch[valid & base_supported]),
            weekend_ratio_p10=s.loc[valid,"weekend_weekday_ratio"].quantile(.1),
            weekend_ratio_p90=s.loc[valid,"weekend_weekday_ratio"].quantile(.9)))
    return pd.DataFrame(rows)


def representatives(q, summaries, main):
    s = summaries[summaries.policy.eq("active_day") & summaries.min_bin_days.ge(8)]
    s = s.loc[s.index.intersection(q.index[main])].copy()
    s["volume_rank"] = q.loc[s.index, "rentals"].rank(pct=True)
    s["ratio_rank"] = s.weekend_weekday_ratio.rank(pct=True)
    rows = []
    for volume in (.25, .75):
        for ratio in (.25, .75):
            remaining = s.drop(index=[r["station_id"] for r in rows])
            distance = (remaining.volume_rank-volume)**2 + (remaining.ratio_rank-ratio)**2
            sid = distance.sort_index().idxmin()
            rows.append(dict(station_id=sid, target_volume_rank=volume, target_ratio_rank=ratio,
                volume_rank=s.at[sid,"volume_rank"], ratio_rank=s.at[sid,"ratio_rank"],
                weekend_weekday_ratio=s.at[sid,"weekend_weekday_ratio"], rentals=q.at[sid,"rentals"]))
    return pd.DataFrame(rows).set_index("station_id")


def calendar_tables(city, obs, active):
    monthly, hourly, weekdays = [], [], []
    for name in ["city", *obs.columns]:
        original = city if name == "city" else obs[name]
        broad = city if name == "city" else active[name]
        for period, group in original.groupby(original.index.to_period("M")):
            monthly.append(dict(series=name, month=str(period), rentals=int(group.sum()),
                calendar_days=period.days_in_month, observed_hours=group.count(),
                observed_days=group.resample("D").sum(min_count=1).count(),
                recorded_per_calendar_day=group.sum()/period.days_in_month))
        cases = {"recorded": original} if name == "city" else {"observed": original, "active_day": broad}
        for policy, series in cases.items():
            for (wk, hr), g in series.groupby([series.index.dayofweek >= 5, series.index.hour]):
                hourly.append(dict(series=name, policy=policy, daytype="weekend" if wk else "weekday",
                                   hour=hr, usable_hours=g.count(), mean=g.mean()))
        daily = original.resample("D").sum(min_count=1)
        for wd, g in daily.groupby(daily.index.dayofweek):
            weekdays.append(dict(series=name, weekday=wd, observed_days=g.count(),
                                 calendar_days=len(g), mean_recorded_daily=g.mean()))
    return pd.DataFrame(monthly), pd.DataFrame(hourly), pd.DataFrame(weekdays)
