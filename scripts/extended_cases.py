"""Inspect extreme stations and nearest representatives against the official roster and time series."""
import numpy as np
import pandas as pd

from eda_panel import runs
from extended_features import OUT, SEASONS, baseline, panel
from extended_grid import eligible, read, save

KEY = "C_use-kmeans-3"


def diagnostics(f):
    return pd.DataFrame({
        "friday_vs_mon_thu": f.q_day_share_4/f.filter(regex=r"^q_day_share_[0-3]$").mean(axis=1),
        "weekend_ratio": f.C_weekend, "midday_share": f.C_midday, "night_share": f.C_night,
        "season_shape_tv": f.q_summer_winter_tv, "summer_winter_daily": f.q_summer_winter_ratio,
        "weekly_r": f.E_lag168, "min_month_coverage": f.q_month_coverage}, index=f.index)


def run():
    base = baseline()
    ids = base.index[base.role == "fit_common"]
    features = read().loc[ids]
    f = diagnostics(features)
    cases = [
        ("friday_excess", "friday_vs_mon_thu", f.friday_vs_mon_thu.idxmax()),
        ("weekend_high", "weekend_ratio", f.weekend_ratio.idxmax()),
        ("weekend_low", "weekend_ratio", f.weekend_ratio.idxmin()),
        ("midday_high", "midday_share", f.midday_share.idxmax()),
        ("night_high", "night_share", f.night_share.idxmax()),
        ("season_shift", "season_shape_tv", f.season_shape_tv.idxmax()),
        ("season_volume", "summer_winter_daily", f.summer_winter_daily.idxmax()),
        ("repeat_high", "weekly_r", f.weekly_r.idxmax()),
        ("repeat_low", "weekly_r", f.weekly_r.idxmin()),
        ("pr4_boundary", "relative_margin", base.loc[ids].relative_margin.idxmin()),
        ("coverage_gap", "min_month_coverage", f.min_month_coverage.idxmin()),
    ]
    a = pd.read_csv(OUT / "assignments.csv", dtype={"station_id": str}).set_index("station_id")
    groups = pd.read_csv(OUT / "groups.csv", dtype={"nearest_mean_id": str})
    cases.extend((f"C3_center_{r.cluster}", "nearest_mean", r.nearest_mean_id)
                 for r in groups[groups.setting == KEY].itertuples())
    selected = pd.Index(dict.fromkeys(sid for _, _, sid in cases), name="station_id")
    dates, panels, loc = panel(selected)
    # Re-read the keyed hourly series for each selected ID, retaining real gaps and assumed zeros.
    raw, active = panels["observed"], panels["active_day"]
    obs_hours = np.isfinite(raw).sum(axis=2)
    totals = np.where(obs_hours > 0, np.nansum(raw, axis=2), np.nan)
    daily, weeks, longest = [], [], {}
    sample_week = (dates >= "2024-05-20") & (dates < "2024-05-27")
    for i, sid in enumerate(selected):
        start, stop = runs(obs_hours[i] == 0)
        longest[sid] = int(np.max(stop-start, initial=0))
        daily.append(pd.DataFrame(dict(station_id=sid, date=dates, recorded_sum=totals[i],
                                       recorded_hours=obs_hours[i])))
        weeks.append(pd.DataFrame(dict(station_id=sid,
            timestamp=pd.date_range(dates[sample_week][0], periods=168, freq="h"),
            observed=raw[i, sample_week].ravel(), active_day=active[i, sample_week].ravel())))
    season_profiles = []
    for name, months in SEASONS.items():
        take = (dates.year == 2024) & dates.month.isin(months)
        for i, sid in enumerate(selected):
            hours = np.nanmean(active[i, take], axis=0, dtype=float)
            season_profiles.append(pd.DataFrame(dict(station_id=sid, season=name, hour=np.arange(24),
                mean_rentals=hours, share=hours/hours.sum(), valid_days=np.isfinite(active[i, take]).sum(axis=0))))
    save("case_seasons.csv", pd.concat(season_profiles))
    save("case_days.csv.gz", pd.concat(daily))
    save("case_week.csv.gz", pd.concat(weeks))
    other = diagnostics(read(policy="observed").loc[ids])
    rows = []
    for label, metric, sid in cases:
        rec = features.loc[sid]
        common = dict(case=label, station_id=sid, metric=metric, **loc.loc[sid].to_dict(),
                      pr4=base.loc[sid, "cluster"], C3=a.loc[sid, "C3_fixed"],
                      C3_role=a.loc[sid, "C3_role"], days=int(rec.q_days), longest_empty_days=longest[sid],
                      daily_recorded=np.expm1(rec.L_log_daily), recorded_fraction=rec.q_recorded,
                      min_month_coverage=rec.q_month_coverage, baseline_margin=base.loc[sid, "relative_margin"])
        if metric in f:
            common.update(active_value=f.loc[sid, metric], observed_value=other.loc[sid, metric])
        elif metric == "relative_margin":
            common["active_value"] = base.loc[sid, "relative_margin"]
        rows.append(common)
    save("cases.csv", pd.DataFrame(rows))
    # Per-station continuous measures for Q3 auditing, even where an annual cluster is unsupported.
    full = read()
    out = full.filter(regex="^(C_|E_|M_|q_|L_)").assign(annual_supported=eligible(full, "D_season"))
    save("station_features.csv.gz", out.reset_index())


if __name__ == "__main__":
    run()
