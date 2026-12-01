"""Profiles and spread, Ward hierarchy and PCA, actual station-day and station-hour records."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from extended_cases import KEY
from extended_features import FIG, OUT
from extended_grid import design, read, save

COLORS = ("#28709b", "#476451", "#bd532e")
TITLES = ("Morning peak", "Broad peak", "Evening peak / low weekends")


def finish(fig, name):
    fig.savefig(FIG / f"extended_{name}.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def profiles(f, labels):
    fig, axes = plt.subplots(3, 3, figsize=(11, 7.3), layout="constrained", sharex="col", sharey="col")
    for j, (color, title) in enumerate(zip(COLORS, TITLES)):
        sub = f.loc[labels == j+1]
        for ax, day in zip(axes[j, :2], ("weekday", "weekend")):
            p = sub.filter(regex=f"^A_{day}").to_numpy()
            shares = 100*p/p.sum(axis=1, keepdims=True)
            lo, hi = np.quantile(shares, [.1, .9], axis=0)
            ax.fill_between(range(24), lo, hi, color=color, alpha=.17)
            ax.plot(shares.mean(axis=0), color=color, lw=2)
            ax.set_xticks([0, 6, 12, 18, 23])
        axes[j, 0].set_ylabel(f"G{j+1}  ·  {len(sub):,} stations\nShare of day (%)")
        axes[j, 2].hist(sub.C_weekend, bins=np.linspace(0, max(2.4, f.C_weekend.max()), 39),
                        weights=np.full(len(sub), 100/len(sub)), color=color, alpha=.85)
        axes[j, 2].axvline(sub.C_weekend.median(), color="#282828", ls="--", lw=1)
        axes[j, 2].set_ylabel("Stations (%)")
    for ax, title in zip(axes[0], ("Weekday hourly profile", "Weekend hourly profile", "Weekend / weekday level")):
        ax.set_title(title, loc="left", weight="bold")
    for ax in axes[-1, :2]:
        ax.set_xlabel("Hour of day (KST)")
    axes[-1, 2].set_xlabel("Ratio of daily profile sums")
    fig.suptitle("Three groups from interpretable usage features", fontsize=14, weight="bold")
    finish(fig, "profiles")


def structure(f, labels):
    x, _ = design(f, "C_use")
    model = PCA(n_components=2, svd_solver="full").fit(x)
    points = model.transform(x)
    tree = linkage(x, method="ward")
    ward = cut_tree(tree, n_clusters=3).ravel()
    save("structure.csv", pd.DataFrame(points, columns=["pc1", "pc2"], index=f.index).assign(
        c3=labels, ward3=ward+1).reset_index())
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), layout="constrained")
    for j, (color, title) in enumerate(zip(COLORS, TITLES)):
        v = points[labels == j+1]
        axes[0].scatter(*v.T, s=7, alpha=.54, c=color, label=f"G{j+1}  {title}", edgecolors="none")
    axes[0].legend(frameon=False, fontsize=8)
    pc1, pc2 = model.explained_variance_ratio_*100
    axes[0].set(title="Usage features projected after fitting", xlabel=f"PC1 ({pc1:.1f}%)",
                ylabel=f"PC2 ({pc2:.1f}%)")
    dendrogram(tree, ax=axes[1], truncate_mode="lastp", p=15, show_leaf_counts=True,
               color_threshold=0, above_threshold_color="#42657e", leaf_font_size=8, leaf_rotation=45)
    axes[1].set(title=f"Ward tree · three-way cut vs k-means ARI {adjusted_rand_score(labels, ward):.2f}",
                xlabel="Collapsed branches (number of stations)", ylabel="Ward merge height")
    axes[1].grid(axis="x", visible=False)
    finish(fig, "structure")


def cases():
    c = pd.read_csv(OUT / "cases.csv", dtype={"station_id": str}).set_index("case")
    examples = [("friday_excess", "Friday / night"), ("season_shift", "Seasonal shape"),
                ("weekend_high", "Weekend level"), ("repeat_high", "High weekly r"),
                ("repeat_low", "Low weekly r"), ("coverage_gap", "Coverage gap")]
    days = pd.read_csv(OUT / "case_days.csv.gz", dtype={"station_id": str}, parse_dates=["date"])
    weekly = pd.read_csv(OUT / "case_week.csv.gz", dtype={"station_id": str})
    fig, axes = plt.subplots(len(examples), 2, figsize=(11.8, 9.5), layout="constrained", sharex="col")
    for (key, title), (ax, bx) in zip(examples, axes):
        sid = c.loc[key, "station_id"]
        g = days[days.station_id == sid]
        ax.plot(g.date, g.recorded_sum, c="#477491", lw=.67)
        for date in g.loc[g.recorded_hours == 0, "date"]:
            ax.axvspan(date, date + pd.Timedelta(days=1), color="#c2c2c2", lw=0)
        ax.set_ylabel(f"{sid} · {title}\nRentals / day", fontsize=8)
        week = weekly[weekly.station_id == sid]
        t = np.arange(168)
        bx.plot(t, week.observed, color="#386451", lw=.65, marker=".", ms=2.1)
        missing = week.observed.isna() & week.active_day.eq(0)
        bx.scatter(t[missing], np.zeros(missing.sum()), s=4, c="#c08340")
        bx.set_ylabel("Rentals / hour", fontsize=8)
    axes[0, 0].set_title("Recorded daily totals · shaded days have no records", loc="left")
    axes[0, 1].set_title("Recorded hours · amber dots are conditional zeros", loc="left")
    axes[-1, 0].set_xlabel("July 2023 – December 2024")
    axes[-1, 1].set_xticks(np.arange(7)*24, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[-1, 1].set_xlabel("20–26 May 2024 (KST)")
    finish(fig, "cases")


def calendar_examples(f, labels):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.7), layout="constrained")
    group = f.loc[labels == 3].filter(regex="^B_").to_numpy().reshape(-1, 7, 24)
    for name, days, color in (("Mon–Thu", slice(0, 4), "#326789"), ("Fri", slice(4, 5), "#945234"),
                              ("Sat", slice(5, 6), "#4a7358"), ("Sun", slice(6, 7), "#815d8c")):
        y = group[:, days].mean(axis=(0, 1))*100
        axes[0].plot(y, lw=2, color=color, label=name)
    axes[0].set(title="G3 · volume by day and hour", ylabel="Share of typical week (%)",
                xlabel="Hour (KST)")
    c = pd.read_csv(OUT / "cases.csv").set_index("case")
    sid = c.loc["season_shift", "station_id"]
    series = pd.read_csv(OUT / "case_seasons.csv")
    for name, sub in series[series.station_id == sid].groupby("season", sort=False):
        axes[1].plot(sub.hour, 100*sub.share, lw=1.8, label=name.title())
    axes[1].set(title=f"{sid} · seasonal timing in 2024", ylabel="Share of seasonal day (%)",
                xlabel="Hour (KST)")
    sid = str(c.loc["season_volume", "station_id"])
    rates = f.filter(regex="^M_month")
    months = np.arange(1, 13)
    lo, hi = rates.quantile([.1, .9]).to_numpy()
    axes[2].fill_between(months, lo, hi, color="#d8e2e6", label="Cohort 10–90%")
    axes[2].plot(months, rates.median(), color="#4b6472", label="Cohort median")
    axes[2].plot(months, rates.loc[sid], color="#b25730", label=sid, lw=2)
    axes[2].set(title=f"{sid} · annual profile in 2024", ylabel="Month daily mean / 12-month mean",
                xlabel="Month", xticks=[1, 3, 6, 9, 12])
    for ax in axes[:2]:
        ax.set_xticks([0, 6, 12, 18, 23])
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    finish(fig, "calendar")


def run():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .14, "axes.axisbelow": True})
    a = pd.read_csv(OUT / "assignments.csv", dtype={"station_id": str}).set_index("station_id")
    labs = a.loc[a.in_screen, KEY].astype(int)
    f = read().loc[labs.index]
    profiles(f, labs)
    structure(f, labs)
    calendar_examples(f, labs)
    cases()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
