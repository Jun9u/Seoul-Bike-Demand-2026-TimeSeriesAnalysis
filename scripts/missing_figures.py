"""Decision plots from exported tables, with comparable axes and explicit denominators."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from missing_policies import OUT, POLICIES, ROOT

FIG = ROOT / "results/figures/missing_sensitivity"
NAMES = [
    "Observed only",
    "All zero",
    "Isolated zero",
    "Active-day zero",
    "Linear",
    "Day/hour mean",
    "Previous day",
    "Previous week",
    "Moving mean",
    "Hybrid",
]


def render():
    FIG.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(OUT / "policies.csv").set_index("policy").loc[list(POLICIES)]
    y = np.arange(len(p))
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.1), layout="constrained", sharey=True)
    ax[0].barh(y, 100 * p.recovery, color="#437897")
    ax[0].set(
        yticks=y, yticklabels=NAMES, xlabel="Filled / originally missing (%)", title="Training gaps"
    )
    ax[0].invert_yaxis()
    ax[1].barh(y, p.added / 1e6, color="#b56738")
    ax[1].set(xlabel="Additional rentals (millions)", title="Implied volume")
    m = (
        pd.read_csv(OUT / "mstl.csv")
        .query("series=='cohort_sum'")
        .set_index("policy")
        .loc[list(POLICIES)]
    )
    for col, color in [("daily", "#086959"), ("weekly", "#be6239")]:
        ax[2].scatter(m[col], y, label=col, color=color)
    ax[2].set(xlim=(0, 1), xlabel="MSTL strength", title="Cohort hourly sum, 56 days")
    ax[2].legend(frameon=False)
    fig.suptitle("1,938 stations  |  Jul 2023 – Dec 2024")
    fig.savefig(FIG / "imputation.png", dpi=150)
    plt.close(fig)
    g = pd.read_csv(OUT / "cluster_metrics.csv")
    pairs = [
        ("A48", 2),
        ("C", 2),
        ("C", 3),
        ("C", 6),
        ("weekday", 2),
        ("weekday", 3),
        ("weekend", 2),
        ("weekend", 3),
        ("rest", 2),
        ("rest", 3),
    ]

    def matrix(table, value):
        return (
            table.pivot(index="policy", columns=["space", "k"], values=value)
            .loc[list(POLICIES), pairs]
            .to_numpy()
        )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained", sharey=True)
    periods = pd.read_csv(OUT / "period_stability.csv")
    for ax, data, title in zip(
        axes,
        [matrix(g, "ari_active"), matrix(periods, "refit_ari")],
        ["Agreement with active-day policy", "Early vs late independent fits"],
    ):
        ax.imshow(data, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for i, j in np.ndindex(data.shape):
            ax.text(
                j,
                i,
                f"{data[i, j]:.2f}",
                ha="center",
                va="center",
                size=7,
                color="white" if data[i, j] > 0.65 else "#162e3c",
            )
        ax.set(
            title=title,
            xticks=range(len(pairs)),
            xticklabels=[f"{s}\n{k}" for s, k in pairs],
            yticks=y,
            yticklabels=NAMES,
        )
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("Adjusted Rand index  |  Matched stations within each comparison")
    fig.savefig(FIG / "cluster_agreement.png", dpi=150)
    plt.close(fig)
    h = (
        pd.read_csv(OUT / "holidays.csv")
        .query("holiday=='holiday' and sample=='same_ids'")
        .set_index("policy")
        .loc[list(POLICIES)]
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for key, lab, color in [
        ("weekday", "Ordinary weekday", "#b56738"),
        ("weekend", "Ordinary weekend", "#23788a"),
    ]:
        axes[0].scatter(h[key + "_tvd"], y, label=lab, color=color)
        axes[1].scatter(h["holiday_" + key + "_ratio"], y, label=lab, color=color)
    axes[0].set(
        yticks=y, yticklabels=NAMES, xlabel="Median total variation distance", title="Holiday shape"
    )
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axvline(1, ls="--", color=".5", lw=0.8)
    axes[1].set(xlabel="Median holiday / comparison level", title="Holiday volume")
    fig.suptitle(f"Same {h.n.iloc[0]:,} stations  |  at least 8 days in each hourly bin")
    fig.savefig(FIG / "holidays.png", dpi=150)
    plt.close(fig)
