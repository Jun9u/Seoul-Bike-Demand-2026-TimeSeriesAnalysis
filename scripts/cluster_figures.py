"""Decision figures; PCA is fitted after clustering on the same 48 input coordinates."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cluster_inputs import OUT
from eda_features import BINS
from eda_panel import FIGURES
from sklearn.decomposition import PCA

COLORS = ("#126a91", "#bd542e", "#398659", "#885899")


def finish(fig, name):
    fig.savefig(FIGURES / f"clusters_{name}.png", dpi=165, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def draw(x, labels, aux, curves, moves):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.16,
            "axes.axisbelow": True,
        }
    )
    grid = pd.read_csv(OUT / "grid.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for method, color in zip(("kmedoids", "kmeans"), COLORS):
        for policy, style in (("active_day", "-"), ("observed", "--")):
            g = grid[(grid.method == method) & (grid.policy == policy)]
            axes[0].plot(
                g.k, g.silhouette_tvd, style, color=color, label=f"{method} / {policy}", marker="."
            )
        g = grid[(grid.method == method) & (grid.policy == "active_day")]
        axes[1].plot(g.k, g.policy_ari, color=color, marker="o", ms=3, label=method)
    axes[0].set(
        xlabel="Number of clusters", ylabel="Silhouette in common TV distance", title="Separation"
    )
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set(
        xlabel="Number of clusters", ylabel="Adjusted Rand index", title="Policy agreement", ylim=(0, 1)
    )
    axes[1].legend(frameon=False)
    perc = moves.div(moves.sum(axis=1), axis=0)
    axes[2].imshow(perc, vmin=0, vmax=1, cmap="Blues")
    for i, j in np.ndindex(moves.shape):
        axes[2].text(
            j,
            i,
            f"{moves.iloc[i, j]:,}\n{100 * perc.iloc[i, j]:.1f}%",
            ha="center",
            va="center",
            color="white" if perc.iloc[i, j] > 0.64 else "#173049",
        )
    ticks = np.arange(len(moves))
    axes[2].set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=moves.columns,
        yticklabels=moves.index,
        xlabel="Observed-only cluster (aligned)",
        ylabel="Active-day cluster",
        title="Same stations after policy change",
    )
    axes[2].grid(False)
    fig.suptitle(
        f"Model comparison and policy sensitivity  |  {len(labels):,} common stations, Jul 2023 – Dec 2024"
    )
    finish(fig, "comparison")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    chars = pd.read_csv(OUT / "characteristics.csv").query("cohort=='common'")
    for j in np.unique(labels):
        name, color = f"C{j + 1}", COLORS[j]
        for ax, day in zip(axes[:2], ("weekday", "weekend")):
            g = curves[(curves.cluster == j + 1) & curves.bin.str.startswith(day)]
            ax.fill_between(np.arange(24), 100 * g.p10_share, 100 * g.p90_share, color=color, alpha=0.13)
            ax.plot(np.arange(24), 100 * g.mean_share, color=color, label=name)
            ax.set(xlabel="Hour (KST)", xticks=[0, 6, 12, 18, 23], title=day.title())
        features = ["am_share", "pm_share", "hour_coverage", "hour_r2", "lag24", "lag168"]
        g = chars[chars.cluster == j + 1].set_index("feature").loc[features]
        y = np.arange(len(g)) + (j - 0.5) * 0.21
        axes[2].hlines(y, g.p10, g.p90, color=color, alpha=0.75)
        axes[2].scatter(g["median"], y, color=color, s=18, label=name)
    for ax in axes[:2]:
        ax.set_ylim(0, 105 * curves.p90_share.max())
    axes[0].set_ylabel("Share of unit-sum 48-bin profile (%)")
    axes[0].legend(frameon=False)
    axes[2].set(
        yticks=np.arange(6),
        yticklabels=["AM share", "PM share", "Recorded hours", "Daily R²", "Lag 24 h", "Lag 168 h"],
        title="Median and 10th–90th percentiles",
    )
    axes[2].invert_yaxis()
    fig.suptitle("Common stations  |  Mean profile and station-level 10th–90th percentiles")
    finish(fig, "profiles")

    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(x)
    loads = pd.DataFrame(pca.components_, columns=BINS)
    loads.insert(0, "variance_ratio", pca.explained_variance_ratio_)
    loads.insert(0, "component", [1, 2])
    loads.to_csv(OUT / "pca.csv", index=False, float_format="%.10g")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), layout="constrained")
    for j in np.unique(labels):
        ok = labels == j
        color = COLORS[j]
        axes[0].scatter(*coords[ok].T, s=8, c=color, alpha=0.40, edgecolors="none", label=f"C{j + 1}")
        site = aux[ok]
        axes[1].scatter(site.lon, site.lat, s=8, c=color, alpha=0.48, edgecolors="none")
        rep = site.distance.idxmin()
        axes[1].scatter(
            site.at[rep, "lon"],
            site.at[rep, "lat"],
            s=95,
            c=color,
            marker="*",
            edgecolor="black",
            linewidth=0.65,
        )
        axes[1].annotate(
            str(rep),
            (site.at[rep, "lon"], site.at[rep, "lat"]),
            xytext=(4, 5),
            textcoords="offset points",
        )
    axes[0].set(
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
        title="PCA projection",
    )
    axes[0].legend(frameon=False)
    axes[1].set(
        title="Seoul station coordinates, Dec 2024",
        xlabel="Longitude (°E)",
        ylabel="Latitude (°N)",
        aspect=1 / np.cos(np.radians(aux.lat.mean())),
    )
    fig.suptitle("Common stations  |  Fitted cluster labels and nearest representatives (stars)")
    finish(fig, "locations")
