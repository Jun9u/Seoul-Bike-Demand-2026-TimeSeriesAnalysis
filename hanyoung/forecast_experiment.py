"""Common data, rolling evaluation, and plots for the eight notebooks."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
import numpy as np
import pandas as pd
from IPython.display import Image, display


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURE = HERE / "figure"
START = pd.Timestamp("2023-07-01")
TEST_START = pd.Timestamp("2026-06-01")
TEST_END = pd.Timestamp("2026-07-01")
GAP_START = pd.Timestamp("2025-02-17")
GAP_END = pd.Timestamp("2025-03-01")
CONDITIONS = ("No clustering", "Two clusters")
METRICS = ("MAE", "RMSE", "MAPE", "sMAPE")
COLORS = ("#176B87", "#B45309")


def hour_of_week(index):
    return np.asarray(index.dayofweek * 24 + index.hour)


@dataclass
class Panel:
    slots: pd.Index
    labels: np.ndarray
    train_counts: pd.DataFrame
    shares: np.ndarray
    last_observation: np.ndarray
    test: pd.DataFrame


def read_month(month, stations):
    path = ROOT / "data/processed/hourly" / (month.strftime("%Y%m") + ".parquet")
    rows = pd.read_parquet(path, columns=["timestamp", "station_id", "rentals"])
    rows["station"] = stations.get_indexer(rows.station_id)
    return rows.loc[rows.station.ge(0), ["timestamp", "station", "rentals"]]


def load_panel():
    assignment = pd.read_csv(ROOT / "results/metrics/cluster_adoption/assignments.csv",
                             dtype={"station_id": str})
    slots = pd.Index(assignment.station_id)
    labels = assignment.observed_weekday_weekend.to_numpy(dtype=int)
    if not slots.is_unique or len(slots) != 1938 or set(labels) != {1, 2}:
        raise ValueError("Expected the fixed 1,938-station training assignment.")

    shares = np.zeros((168, len(slots)), dtype=np.float64)
    last = np.full(len(slots), np.nan)
    monthly_totals = []
    for month in pd.period_range(START, TEST_START - pd.Timedelta(days=1), freq="M"):
        rows = read_month(month, slots)
        station = rows.station.to_numpy()
        keys = hour_of_week(pd.DatetimeIndex(rows.timestamp)) * len(slots) + station
        shares += np.bincount(keys, weights=rows.rentals, minlength=shares.size).reshape(shares.shape)
        latest = rows.loc[rows.groupby("station").timestamp.idxmax()]
        last[latest.station.to_numpy()] = latest.rentals.to_numpy()
        rows["group"] = labels[station]
        monthly_totals.append(rows.groupby(["timestamp", "group"]).rentals.sum().unstack())

    train_index = pd.date_range(START, TEST_START, freq="h", inclusive="left")
    train_counts = pd.concat(monthly_totals).reindex(train_index)
    city_gap = (train_index >= GAP_START) & (train_index < GAP_END)
    if not (train_counts.isna().all(axis=1).to_numpy() == city_gap).all() or city_gap.sum() != 288:
        raise ValueError("Whole-city missing hours have changed.")
    # If one cluster had no rows when the city reported readings, its recorded sum is zero.
    train_counts.loc[~city_gap] = train_counts.loc[~city_gap].fillna(0)
    train_counts["all"] = train_counts[[1, 2]].sum(axis=1, min_count=2)
    if not np.isfinite(last).all() or not (shares.sum(axis=0) > 0).all():
        raise ValueError("Every station must have a pre-test observation.")

    test_rows = read_month(TEST_START, slots)
    test_index = pd.date_range(TEST_START, TEST_END, freq="h", inclusive="left")
    test = test_rows.pivot(index="timestamp", columns="station", values="rentals")
    test = test.reindex(index=test_index, columns=np.arange(len(slots)))
    if test.isna().all(axis=1).any():
        raise ValueError("An entire June hour is missing for the common cohort.")
    return Panel(slots, labels, train_counts, shares, last, test)


def causal_week_fill(counts):
    """Fill missing model inputs with the value available 168 hours earlier."""
    filled = counts.copy()
    for i in np.flatnonzero(filled.isna().any(axis=1).to_numpy()):
        missing = filled.iloc[i].isna().to_numpy()
        if i < 168:
            raise ValueError("Cannot fill missing inputs from an earlier week.")
        filled.iloc[i, missing] = filled.iloc[i - 168, missing].to_numpy()
    return filled


def station_weights(shares, hours, mask):
    by_slot = shares[hours][:, mask]
    by_slot_total = by_slot.sum(axis=1, keepdims=True)
    overall = shares[:, mask].sum(axis=0)
    weights = np.broadcast_to(overall / overall.sum(), by_slot.shape).copy()
    np.divide(by_slot, by_slot_total, out=weights, where=by_slot_total > 0)
    return weights


def check_forecast(model, series, future):
    if series.index[0] != START or series.index[-1] + pd.Timedelta(hours=1) != future[0]:
        raise ValueError("Training must start at the fixed date and end just before the target day.")
    result = np.asarray(model(series, future), dtype=float)
    if result.shape != (24,) or not np.isfinite(result).all():
        raise ValueError(f"{series.name}, {future[0]:%Y-%m-%d}: expected 24 finite predictions.")
    return np.maximum(result, 0)


def expanding_forecasts(panel, model):
    """Predict all 24 hours before appending any observation from the target day."""
    history = causal_week_fill(panel.train_counts)
    shares = panel.shares.copy()
    last = panel.last_observation.copy()
    truth = panel.test.to_numpy()
    output = {name: np.empty(truth.shape) for name in CONDITIONS}
    all_stations = np.ones(len(panel.slots), dtype=bool)
    for start in range(0, len(panel.test), 24):
        end = start + 24
        future = panel.test.index[start:end]
        hours = hour_of_week(future)
        if model is None:
            # The strict last-value baseline has no parameters or cross-station inputs.
            for prediction in output.values():
                prediction[start:end] = last
        else:
            total = check_forecast(model, history["all"], future)
            output[CONDITIONS[0]][start:end] = total[:, None] * station_weights(shares, hours, all_stations)
            for group in (1, 2):
                mask = panel.labels == group
                total = check_forecast(model, history[group], future)
                output[CONDITIONS[1]][start:end, mask] = total[:, None] * station_weights(shares, hours, mask)

        today = truth[start:end]
        for hour, actual in zip(hours, today):
            observed = np.isfinite(actual)
            shares[hour, observed] += actual[observed]
            last[observed] = actual[observed]
        daily = pd.DataFrame({g: np.nansum(today[:, panel.labels == g], axis=1) for g in (1, 2)},
                             index=future)
        daily["all"] = daily[1] + daily[2]
        history = pd.concat([history, daily]).asfreq("h")

    return output


def score(actual, forecast):
    observed = np.isfinite(actual)
    a, p = actual[observed], forecast[observed]
    error = np.abs(a - p)
    positive = a != 0
    denominator = np.abs(a) + np.abs(p)
    symmetric = np.divide(200 * error, denominator, out=np.zeros_like(error), where=denominator > 0)
    return {"MAE": error.mean(), "RMSE": np.sqrt(np.mean(error**2)),
            "MAPE": 100 * np.mean(error[positive] / np.abs(a[positive])) if positive.any() else np.nan,
            "sMAPE": symmetric.mean(), "Scored station-hours": a.size, "MAPE station-hours": positive.sum()}


def evaluate(panel, predictions):
    truth = panel.test.to_numpy()
    monthly = pd.DataFrame({name: score(truth, forecast) for name, forecast in predictions.items()}).T
    daily = pd.DataFrame([
        {"date": panel.test.index[start], "condition": name,
         **score(truth[start:start + 24], prediction[start:start + 24])}
        for start in range(0, len(truth), 24) for name, prediction in predictions.items()
    ])
    return monthly, daily


def show_hourly_profile(name, slug, panel, predictions):
    """Plot a typical day, weighting each June date equally at each hour."""
    actual = panel.test.to_numpy()
    observed = np.isfinite(actual)
    counts = observed.sum(axis=1)
    hours = panel.test.index.hour

    fig, ax = plt.subplots(figsize=(11.5, 5), layout="constrained")
    series = {"Observed": actual, **predictions}
    styles = (("#434B53", ":", None), (COLORS[0], "-", None), (COLORS[1], "--", "o"))
    for (label, values), (color, linestyle, marker) in zip(series.items(), styles):
        # Compare on the same recorded station-hours, then average dates within each clock hour.
        totals = np.where(observed, values, 0).sum(axis=1)
        mean_by_date_hour = np.divide(totals, counts, out=np.full(len(counts), np.nan), where=counts > 0)
        profile = pd.Series(mean_by_date_hour).groupby(hours).mean().reindex(range(24))
        ax.plot(profile.index, profile, label=label, color=color, linestyle=linestyle,
                linewidth=2.2, marker=marker, markersize=4, markerfacecolor="white", markevery=3)

    ax.set_xticks(range(24), [f"{hour:02d}" for hour in range(24)])
    ax.set(xlabel="Forecast hour (KST)", ylabel="Mean rentals per observed station-hour", xlim=(-0.35, 23.35))
    ax.set_ylim(bottom=0)
    ax.set_title("June 1–30, 2026 | Each date weighted equally", loc="left", fontsize=10, color="#434B53")
    fig.suptitle(f"{name} | Mean next-day forecast by hour", fontsize=15)
    ax.grid(axis="y", alpha=0.23)
    ax.legend(frameon=False)
    FIGURE.mkdir(exist_ok=True)
    image_path = FIGURE / f"{slug}_hourly_mean.png"
    fig.savefig(image_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(image_path)))


def show_comparison(name, slug, panel, predictions, monthly, daily):
    table = monthly.loc[list(CONDITIONS), list(METRICS)].T
    table["Winner"] = ["Tie" if np.isclose(a, b, rtol=0, atol=1e-10) else CONDITIONS[int(b < a)]
                       for a, b in table.to_numpy()]
    table.index = ["MAE (rentals)", "RMSE (rentals)", "MAPE (%)", "sMAPE (%)"]
    display(table.round(4))
    count = int(monthly.iloc[0]["Scored station-hours"])
    mape_count = int(monthly.iloc[0]["MAPE station-hours"])
    print(f"30 expanding folds, {count:,} of {panel.test.size:,} station-hours scored "
          f"({mape_count:,} valid for MAPE).")
    votes = table.Winner.value_counts()
    first, second = (votes.get(condition, 0) for condition in CONDITIONS)
    if first == second:
        print(f"종합 판정은 무승부입니다. 지표별 승수는 군집 미사용 {first}, 2군집 {second}입니다.")
    else:
        winner = "군집 미사용" if first > second else "2군집"
        print(f"4개 지표 중 {max(first, second)}개에서 {winner} 조건의 오차가 더 작았습니다.")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    for axis, metric in zip(axes.flat, METRICS):
        for condition, color in zip(CONDITIONS, COLORS):
            subset = daily.loc[daily.condition.eq(condition)]
            axis.plot(subset.date, subset[metric], label=condition, color=color,
                      linestyle="-" if condition == CONDITIONS[0] else "--", linewidth=1.7)
        a, b = monthly.loc[list(CONDITIONS), metric]
        axis.set_title(f"{metric} | Month: {a:.2f} vs {b:.2f}")
        axis.set_ylabel("%" if metric in ("MAPE", "sMAPE") else "Rentals")
        axis.grid(alpha=0.24)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"{name} | Next-day forecast errors, June 2026", fontsize=15)
    locator = AutoDateLocator(minticks=4, maxticks=7)
    axes[-1, -1].xaxis.set_major_locator(locator)
    axes[-1, -1].xaxis.set_major_formatter(ConciseDateFormatter(locator))
    FIGURE.mkdir(exist_ok=True)
    image_path = FIGURE / f"{slug}.png"
    fig.savefig(image_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(image_path)))


def show_mstl(panel):
    from statsmodels.tsa.seasonal import MSTL

    data = panel.train_counts.loc[GAP_END:].asfreq("h")
    if data.isna().any().any() or not np.allclose(data["all"], data[1] + data[2]):
        raise ValueError("MSTL needs contiguous, aligned observed aggregate series.")
    labels = {"all": "No clustering", 1: "Cluster 1 | Morning peak", 2: "Cluster 2 | Evening peak"}
    summaries = []
    for group, label in labels.items():
        result = MSTL(data[group], periods=(24, 168), stl_kwargs={"robust": True}).fit()
        components = pd.concat([result.trend.rename("Trend"), result.seasonal, result.resid.rename("Residual")], axis=1)
        np.testing.assert_allclose(components.sum(axis=1), data[group], atol=1e-9)
        summaries.append({"Series": label, "Hours": len(data), "Mean recorded rentals": data[group].mean(),
                          "Daily seasonal SD": result.seasonal["seasonal_24"].std(),
                          "Weekly seasonal SD": result.seasonal["seasonal_168"].std(),
                          "Residual SD": result.resid.std()})
        fig, axes = plt.subplots(5, 1, figsize=(11, 10), layout="constrained")
        week = data.index >= (TEST_START - pd.Timedelta(days=14))
        for axis, (column, values) in zip(axes, [("Observed", data[group]), *components.items()]):
            view = values.loc[week] if column.startswith("seasonal_") else values
            axis.plot(view.index, view, linewidth=0.9, color=COLORS[0] if group == "all" else COLORS[1])
            axis.set_xlim(view.index[0], view.index[-1])
            locator = AutoDateLocator(minticks=4, maxticks=7)
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
            axis.set_ylabel("Rentals")
            axis.set_title({"seasonal_24": "Daily seasonality | Last 14 days",
                            "seasonal_168": "Weekly seasonality | Last 14 days"}.get(column, column), loc="left")
            axis.grid(alpha=0.2)
        fig.suptitle(f"MSTL | {label}", fontsize=15)
        FIGURE.mkdir(exist_ok=True)
        image_path = FIGURE / f"08_mstl_{group}.png"
        fig.savefig(image_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        display(Image(filename=str(image_path)))
    display(pd.DataFrame(summaries).set_index("Series").round(2))
