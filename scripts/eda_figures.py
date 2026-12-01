"""Publication-size figures for the training period."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_panel import FIGURES

BLUE, TEAL, ORANGE = "#275798", "#008575", "#ba5a1a"


def finish(fig, name):
    fig.savefig(FIGURES / f"eda_{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render(monthly, hourly, weekdays, quality, diagnostics, curves, components):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .17, "axes.axisbelow": True})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    m = monthly[monthly.series.eq("city")]
    axes[0].plot(pd.to_datetime(m.month), m.rentals / 1e6, color=BLUE, marker="o", ms=3)
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set(title="Monthly rentals", ylabel="Million recorded rentals")
    h = hourly[hourly.series.eq("city")]
    for label, group in h.groupby("daytype"):
        axes[1].plot(group.hour, group["mean"], label=label, color=BLUE if label == "weekday" else TEAL)
    axes[1].legend(frameon=False)
    axes[1].set(title="Hourly cycle", xlabel="Hour (KST)", ylabel="Mean recorded rentals", xticks=[0, 6, 12, 18, 23])
    daily = weekdays[weekdays.series.eq("city")]
    axes[2].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], daily.mean_recorded_daily / 1000,
                color=[BLUE]*5 + [TEAL]*2)
    axes[2].set(title="Day of week", ylabel="Mean daily rentals (thousands)")
    fig.suptitle("Seoul  |  July 2023 – December 2024", fontweight="bold")
    finish(fig, "city")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for label, mask, color in [("Selected", quality.selected, BLUE),
                               ("Other observed", ~quality.selected & quality.hours.gt(0), ORANGE)]:
        values = np.sort(quality.loc[mask, "rentals"])
        axes[0].step(values, np.arange(1, len(values)+1)/len(values), where="post", label=label, color=color)
    axes[0].set(xscale="log", title="Station volume", xlabel="Total recorded rentals (log scale)",
                ylabel="Fraction of stations")
    axes[0].legend(frameon=False)
    profile = hourly[hourly.policy.eq("active_day")].copy()
    profile["share"] = profile["mean"] / profile.groupby("series")["mean"].transform("sum") * 100
    for ax, kind in zip(axes[1:], ["weekday", "weekend"], strict=True):
        for sid, g in profile[profile.daytype.eq(kind)].groupby("series"):
            ax.plot(g.hour, g.share, label=sid)
        ax.set(title=kind.title(), xlabel="Hour (KST)", ylabel="Share of 48-bin profile (%)",
               xticks=[0, 6, 12, 18, 23])
    axes[2].sharey(axes[1])
    axes[2].legend(title="Station ID", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Training stations  |  Active-day assumption for hourly profiles", fontweight="bold")
    finish(fig, "stations")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), layout="constrained")
    f = curves[curves.series.eq("city") & curves.lag.gt(0)]
    for key, color in [("acf", BLUE), ("pacf", ORANGE)]:
        axes[0].plot(f.lag, f[key], label=key.upper(), color=color, linewidth=1.1)
    axes[0].axhline(0, color=".4", linewidth=.6)
    axes[0].set(xlabel="Lag (hours)", ylabel="Correlation", title="Seoul hourly series", xticks=[1, 24, 48, 72, 96, 120, 144, 168])
    axes[0].legend(frameon=False)
    positions = np.arange(len(diagnostics))
    for offset, col, color in [(-.19, "daily_strength", TEAL), (.19, "weekly_strength", BLUE)]:
        axes[1].bar(positions+offset, diagnostics[col], .36, color=color, label=col.split("_")[0])
    axes[1].set(xticks=positions, xticklabels=diagnostics.series, ylabel="MSTL seasonal strength",
                ylim=(0, 1), title="Same uninterrupted window")
    axes[1].legend(frameon=False)
    c = components[components.series.eq("city")].set_index("timestamp")
    axes[2].plot(c.rentals.resample("D").mean(), color=".7", lw=1, label="Daily mean")
    axes[2].plot(c.trend, color=TEAL, label="MSTL trend")
    axes[2].xaxis.set_major_locator(mdates.MonthLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[2].set(ylabel="Rentals per hour", title="Seoul trend")
    axes[2].legend(frameon=False)
    fig.suptitle(f"{pd.Timestamp(diagnostics.start.iloc[0]).date()} – {pd.Timestamp(diagnostics.end.iloc[0]).date()}  |  Local time", fontweight="bold")
    finish(fig, "seasonality")
