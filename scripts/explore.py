"""Train-only exploratory analysis and a fixed-cohort, evidence-labelled calendar."""
import numpy as np
import pandas as pd

from eda_diagnostics import diagnose
from eda_features import (POLICIES, calendar_tables, cohorts, compare, features, representatives,
                          shape_checks, training_arrays)
from eda_panel import (FOLLOWUP, LOCAL, METRICS, ROOT, TRAIN, export_month, location_changes, month_grid,
                       quality_record, series_values, snapshots, station_quality)


def save(name, frame):
    frame.to_csv(METRICS / f"{name}.csv", index=False, float_format="%.10g")


def gap_hours(panel, state, ids):
    sub = state[panel.index.isin(ids)].reshape(len(ids), -1, 24)
    counts = np.stack([(sub == k).sum(axis=(0, 1)) for k in range(5)], axis=1)
    return pd.DataFrame(counts, columns=["unknown", "observed", "isolated_gap", "active_day_gap", "city_gap"]
                        ).rename_axis("hour").reset_index()


def distributions(q, ids, summaries):
    rows = []
    for cohort, sites in (("all_observed", q.index[q.hours.gt(0)]), ("days90_main", ids)):
        for policy in POLICIES:
            s = summaries[summaries.policy.eq(policy)].loc[sites, ["mean", "sd", "cv"]]
            variables = q.loc[sites, ["rentals", "days", "hour_coverage", "longest_gap"]].join(s)
            for col, data in variables.items():
                rows.append(dict(cohort=cohort, policy=policy, metric=col, count=data.count(),
                                 p10=data.quantile(.1), median=data.median(), p90=data.quantile(.9)))
    return pd.DataFrame(rows)


def history_table(q, scope):
    return q.assign(seen=q.hours.gt(0), low=q.hours.gt(0) & q.rentals_per_calendar_day.lt(5)).groupby(
        "history", as_index=False).agg(ids=("hours", "size"), observed=("seen", "sum"), low=("low", "sum"),
        rentals=("rentals", "sum"), internal_missing=("internal_missing", "sum"),
        runs_1h=("runs_1h", "sum"), runs_2_5h=("runs_2_5h", "sum"), runs_6_23h=("runs_6_23h", "sum"),
        runs_24h_plus=("runs_24h_plus", "sum")).assign(scope=scope)


def run():
    LOCAL.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(ROOT / "data/metadata/coverage.csv", dtype={"period": str}).set_index("period")
    history = snapshots()
    train_history = {m: history[m] for m in sorted(history) if m <= TRAIN[-1]}
    grids = [month_grid(m, ref.loc[m.strftime("%Y%m")]) for m in TRAIN]
    records = [quality_record(m, g) for m, g in zip(TRAIN, grids, strict=True)]
    q = station_quality(records, train_history)
    names = pd.concat(train_history.values())[["보관소(대여소)명", "자치구"]]
    q = q.join(names[~names.index.duplicated(keep="last")].set_axis(["name", "district"], axis=1))
    q = q.join(location_changes(train_history))
    masks = cohorts(q)
    q["selected"] = masks["days90_main"]
    ids = q.index[q.selected]
    panel, state = training_arrays(grids, train_history)
    summaries, profiles = features(panel, state)
    q.to_parquet(LOCAL / "train_stations.parquet")
    summaries.to_parquet(LOCAL / "train_policy_stats.parquet")
    pd.concat(profiles, names=["policy", "station_id"]).to_parquet(LOCAL / "train_profiles.parquet")
    save("selection", compare(q, masks, summaries, panel.shape[1]))
    save("shape_checks", shape_checks(profiles, summaries, ids))
    save("distribution", distributions(q, ids, summaries))
    save("missing_by_hour", gap_hours(panel, state, ids))
    district = q[q.hours.gt(0)].assign(district=lambda d: d.district.fillna("미등재"),
                                        selected_rentals=lambda d: d.rentals.where(d.selected, 0))
    save("district", district.groupby("district", as_index=False).agg(
        stations=("selected", "size"), selected=("selected", "sum"), rentals=("rentals", "sum"),
        selected_rentals=("selected_rentals", "sum")))
    reps = representatives(q, summaries, q.selected).join(q[["name", "district"]])
    save("representatives", reps.reset_index())
    city = pd.concat([g.astype("float64").sum(axis=0, min_count=1) for g in grids]).rename("city")
    if city.sum() != q.rentals.sum():
        raise ValueError("Training city and station totals differ")
    obs = panel.loc[reps.index].T
    broad = pd.DataFrame(series_values(obs.T.to_numpy(), state[panel.index.get_indexer(reps.index)],
                                       "active_day").T, index=obs.index, columns=obs.columns)
    monthly, hourly, weekdays = calendar_tables(city, obs, broad)
    save("monthly", monthly)
    save("hourly", hourly)
    save("weekday", weekdays)
    print(f"Training: {len(ids)} selected stations, {int(city.sum())} city rentals, representatives {list(reps.index)}", flush=True)
    diagnostics, tests, pairs, curves, components = diagnose(pd.concat([city, obs], axis=1), pd.concat([city, broad], axis=1))
    components.to_parquet(LOCAL / "train_mstl.parquet", index=False)
    save("seasonality", diagnostics)
    save("stationarity", tests)
    save("lag_pairs", pairs)
    from eda_figures import render
    render(monthly, hourly, weekdays, q, diagnostics, curves, components)
    for m, g in zip(TRAIN, grids, strict=True):
        export_month(m, g, ids, train_history)
    del panel, state, grids
    for m in FOLLOWUP:
        g = month_grid(m, ref.loc[m.strftime("%Y%m")])
        records.append(quality_record(m, g))
        export_month(m, g, ids, history)
    full = station_quality(records, history)
    full.to_parquet(LOCAL / "quality_36m.parquet")
    save("operating_history", pd.concat([history_table(q, "train"), history_table(full, "full_quality")]))
    print(f"Full quality: {full.hours.sum()} keys, {full.rentals.sum()} rentals, "
          f"{sum((~r.city_observed).sum() for r in records)} city-missing hours", flush=True)


if __name__ == "__main__":
    run()
