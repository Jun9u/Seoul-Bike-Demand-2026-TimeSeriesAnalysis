"""Training-only features. All lags and missing-data masks use the original hourly calendar."""
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from cluster_inputs import BLOCKS, OUT as BASE
from eda_features import BINS, means48, normalize
from eda_panel import ROOT, TRAIN, bracket, confidence_states, month_grid, series_values
from validate import catalog, station_snapshot

OUT = ROOT / "results/metrics/extended_clustering"
CACHE = ROOT / "data/processed/extended_clustering"
FIG = ROOT / "results/figures"
# Korean public holidays including substitutes, election and temporary holidays.
HOLIDAYS = pd.to_datetime("""
2023-08-15 2023-09-28 2023-09-29 2023-09-30 2023-10-02 2023-10-03 2023-10-09 2023-12-25
2024-01-01 2024-02-09 2024-02-10 2024-02-11 2024-02-12 2024-03-01 2024-04-10
2024-05-05 2024-05-06 2024-05-15 2024-06-06 2024-08-15 2024-09-16 2024-09-17
2024-09-18 2024-10-01 2024-10-03 2024-10-09 2024-12-25""".split())
SEASONS = {"winter": (12, 1, 2), "spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11)}


def baseline():
    return pd.read_csv(BASE / "assignments.csv", dtype={"station_id": str}).set_index(
        "station_id", verify_integrity=True)


def panel(ids):
    source = ROOT / "data/metadata/station_snapshots.parquet"
    if source.exists():
        snaps = pd.read_parquet(source, filters=[("period", "<=", "202412")])
        history = {pd.Period(k, "M"): g.set_index("대여소번호", verify_integrity=True)
                   for k, g in snaps.groupby("period")}
    else:
        history = {pd.Period(r["period"], "M"): station_snapshot(r)[1] for r in catalog()
                   if r["dataset_id"] == "OA-13252" and r["period"] <= "202412"}
    reference = pd.read_csv(ROOT / "data/metadata/coverage.csv", dtype={"period": str}).set_index("period")
    raw, active = [], []
    for month in TRAIN:
        grid = month_grid(month, reference.loc[month.strftime("%Y%m")])
        values = grid.reindex(ids).to_numpy()
        linked = ids.isin(bracket(month, history))
        if not linked.all():
            raise ValueError(f"PR #4 cohort and roster disagree in {month}")
        flags = confidence_states(values, linked, grid.notna().any(axis=0).to_numpy())
        raw.append(values)
        active.append(series_values(values, flags, "active_day"))
    dates = pd.date_range(TRAIN[0].start_time, TRAIN[-1].end_time.normalize(), freq="D")
    locations = history[TRAIN[-1]].loc[ids, ["보관소(대여소)명", "자치구", "상세주소", "위도", "경도"]]
    locations.columns = ["name", "district", "address", "lat", "lon"]
    return dates, {k: np.concatenate(v, axis=1).reshape(len(ids), len(dates), 24)
                   for k, v in (("observed", raw), ("active_day", active))}, locations


def lag_correlation(x, lag):
    a, b = x[:, :-lag], x[:, lag:]
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(valid, a, np.nan), np.where(valid, b, np.nan)
    count = valid.sum(axis=1)
    a -= (np.nansum(a, axis=1)/np.maximum(count, 1))[:, None]
    b -= (np.nansum(b, axis=1)/np.maximum(count, 1))[:, None]
    denom = np.sqrt(np.nansum(a*a, axis=1)*np.nansum(b*b, axis=1))
    return np.divide(np.nansum(a*b, axis=1), denom, out=np.full(len(x), np.nan),
                     where=(count >= 48) & (denom > 0))


def summary(days, dates, use, annual):
    # Masking interior dates preserves exact lags for the interleaved-week experiment.
    v = np.where(use[None, :, None], days, np.nan).astype(float)
    hourly = v.reshape(len(v), -1)
    valid = np.isfinite(v)
    valid_day = valid.any(axis=2)
    daily = np.where(valid_day, np.nansum(v, axis=2), np.nan)
    dow = dates.dayofweek.to_numpy()
    a, support = means48(v, dow >= 5, use)
    p = normalize(a)
    by_day = np.stack([np.nanmean(v[:, dow == j], axis=1) for j in range(7)], axis=1)
    counts = np.stack([valid[:, dow == j].sum(axis=1) for j in range(7)], axis=1)
    b = normalize(by_day.reshape(len(v), 168)).reshape(-1, 7, 24)
    f = {f"A_{key}": p[:, i] for i, key in enumerate(BINS)}
    for j in range(7):
        for h in range(24):
            f[f"B_{j}_{h:02}"] = b[:, j, h]
    # Weekday contrasts left after removing the two broad day-type means.
    for j, group in enumerate((slice(0, 4), slice(4, 5), slice(5, 6), slice(6, 7))):
        reference = slice(0, 5) if j < 2 else slice(5, 7)
        delta = np.sqrt(b[:, group].mean(axis=1)) - np.sqrt(b[:, reference].mean(axis=1))
        for h in range(24):
            f[f"W_{j}_{h:02}"] = delta[:, h]
    weekday = normalize(a[:, :24])
    mean_hour = np.nanmean(v, axis=1)
    profile = normalize(mean_hour)
    for name, hours in {"morning": slice(7, 10), "midday": slice(11, 15),
                        "evening": slice(17, 20), "night": slice(0, 6)}.items():
        f["C_" + name] = profile[:, hours].sum(axis=1)
    am, pm = weekday[:, 7:10].sum(axis=1), weekday[:, 17:20].sum(axis=1)
    f.update(C_am_pm=am / pm, C_weekend=a[:, 24:].sum(axis=1)/a[:, :24].sum(axis=1),
             C_peak=weekday.max(axis=1), C_width=(weekday >= .5*weekday.max(axis=1)[:, None]).sum(axis=1),
             C_concentration=(profile**2).sum(axis=1), C_dow_cv=b.sum(axis=2).std(axis=1)*7)
    for j in range(7):
        f[f"q_day_share_{j}"] = b[:, j].sum(axis=1)
    mean = np.nanmean(hourly, axis=1)
    sd = np.nanstd(hourly, axis=1)
    for lag in (1, 24, 168):
        f[f"E_lag{lag}"] = lag_correlation(hourly, lag)
    ss = np.nansum((v - mean[:, None, None])**2, axis=(1, 2))
    f["E_hour_r2"] = 1 - np.nansum((v-mean_hour[:, None])**2, axis=(1, 2))/ss
    week_r2 = 1 - np.nansum((v-by_day[:, dow])**2, axis=(1, 2))/ss
    f["E_week_gain"] = week_r2 - f["E_hour_r2"]
    burst = hourly > (mean + 3*sd)[:, None]
    q25, q75 = np.nanpercentile(hourly, (25, 75), axis=1)
    dmed = np.nanmedian(daily, axis=1)
    f.update(E_cv=sd/mean, E_iqr=(q75-q25)/mean,
             E_burst_rate=burst.sum(axis=1)/valid.sum(axis=(1, 2)),
             E_burst_size=np.nanmean(np.where(burst, hourly, np.nan), axis=1)/mean,
             E_daily_mad=np.nanmedian(np.abs(daily-dmed[:, None]), axis=1)/dmed,
             E_zero=(v == 0).sum(axis=(1, 2))/valid.sum(axis=(1, 2)),
             L_log_daily=np.log1p(np.nansum(daily, axis=1)/use.sum()),
             q_days=valid_day.sum(axis=1), q_min48=support.min(axis=1),
             q_min168=counts.min(axis=(1, 2)))
    if annual:
        # The calendar denominator includes unrecorded days. Keep coverage alongside it.
        y = dates.year == 2024
        rates, coverage = [], []
        for m in range(1, 13):
            take = use & y & (dates.month == m)
            rates.append(np.nansum(daily[:, take], axis=1)/take.sum())
            coverage.append(valid_day[:, take].mean(axis=1))
        rates = np.stack(rates, axis=1)
        for m in range(12):
            f[f"M_month{m+1:02}"] = rates[:, m]/rates.mean(axis=1)
        f["q_month_coverage"] = np.min(coverage, axis=0)
        seasonal, min_hour = [], []
        for name, months in SEASONS.items():
            take = use & y & dates.month.isin(months)
            hours = v[:, take]
            seasonal.append(normalize(np.nanmean(hours, axis=1)))
            min_hour.append(np.isfinite(hours).sum(axis=1).min(axis=1))
        shapes = np.stack(seasonal, axis=1)
        centered = np.sqrt(shapes) - np.sqrt(shapes).mean(axis=1, keepdims=True)
        for j, name in enumerate(SEASONS):
            for h in range(24):
                f[f"S_{name}_{h:02}"] = centered[:, j, h]
        f["q_season_min"] = np.min(min_hour, axis=0)
        f["q_summer_winter_tv"] = .5*np.abs(shapes[:, 2]-shapes[:, 0]).sum(axis=1)
        f["q_summer_winter_ratio"] = rates[:, 5:8].mean(axis=1)/rates[:, [11, 0, 1]].mean(axis=1)
        second_halves = [use & (dates.year == year) & (dates.month >= 7) for year in (2023, 2024)]
        r23, r24 = [np.nansum(daily[:, t], axis=1)/t.sum() for t in second_halves]
        f["M_h2_change"] = np.log(r24/r23)
        # Matched ordinary weekdays within the same year and month for each weekday holiday.
        hol = dates.isin(HOLIDAYS) & (dow < 5) & use
        holiday, matched = [], []
        for day in dates[hol]:
            ref = use & ~dates.isin(HOLIDAYS) & (dates.year == day.year) & (dates.month == day.month) & (dow == day.dayofweek)
            real = daily[:, dates.get_loc(day)]
            other = np.nanmean(daily[:, ref], axis=1)
            pair = np.isfinite(real) & np.isfinite(other)
            holiday.append(np.where(pair, real, np.nan))
            matched.append(np.where(pair, other, np.nan))
        f["q_holiday_pairs"] = np.isfinite(holiday).sum(axis=0)
        f["q_holiday_ratio"] = np.nanmean(holiday, axis=0)/np.nanmean(matched, axis=0)
    return pd.DataFrame(f)


def features(values, dates, ids, window):
    use = np.ones(len(dates), dtype=bool)
    annual = window in ("full", "odd", "even", "odd14", "even14")
    if window in BLOCKS:
        start, end = BLOCKS[window]
        use = (dates >= pd.Period(start, "M").start_time) & (dates <= pd.Period(end, "M").end_time)
        dates, values = dates[use], values[:, use]
        use = np.ones(len(dates), dtype=bool)
    elif window in ("odd", "even", "odd14", "even14"):
        block_days = 14 if window.endswith("14") else 7
        use = (((dates-pd.Timestamp("2023-06-26")).days//block_days) % 2 == int(window.startswith("odd")))
    elif window != "full":
        raise ValueError(window)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
        parts = [summary(values[i:i+32], dates, use, annual) for i in range(0, len(ids), 32)]
    frame = pd.concat(parts, ignore_index=True).set_axis(ids)
    return frame.replace([np.inf, -np.inf], np.nan)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    base = baseline()
    dates, panels, loc = panel(base.index)
    loc.to_parquet(CACHE / "locations.parquet")
    for policy, values in panels.items():
        windows = ("full", *BLOCKS, "odd", "even", "odd14", "even14") if policy == "active_day" else ("full",)
        for window in windows:
            frame = features(values, dates, base.index, window)
            if window == "full":
                frame["q_recorded"] = np.isfinite(panels["observed"]).mean(axis=(1, 2))
                if policy == "active_day":
                    centers = pd.read_csv(BASE / "centers.csv").set_index("cluster")
                    d = cdist(np.sqrt(frame.filter(regex="^A_")), centers[BINS])
                    np.testing.assert_array_equal(d.argmin(axis=1)+1, base.cluster)
                    np.testing.assert_allclose(d.min(axis=1), base.center_distance, atol=1e-9)
                else:
                    np.testing.assert_array_equal(frame.q_min48 >= 8, base.role == "fit_common")
            frame.to_parquet(CACHE / f"{policy}_{window}.parquet")
            print(policy, window, len(frame), flush=True)


if __name__ == "__main__":
    prepare()
