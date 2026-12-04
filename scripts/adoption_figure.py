"""Decision chart from the frozen, station-matched validation tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adoption_profiles import DESIGNS, OUT, ROOT


def render():
    scores = (
        pd.read_csv(OUT / "validation.csv")
        .query(
            "policy=='observed' and outcome=='observed' and calendar=='weekday_rest' and window=='2025H1'"
        )
        .set_index("method")
    )
    stable = pd.read_csv(OUT / "stability.csv").query(
        "policy=='observed' and window.str.endswith('_matched')", engine="python"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    methods = ["pooled", *DESIGNS, "own"]
    colors = ["#83919a", "#176a77", "#bd6935", "#414369"]
    vals = scores.loc[methods, "mean_h2"].to_numpy()
    axes[0].barh(range(4), vals, color=colors, height=0.61)
    axes[0].set(
        yticks=range(4),
        yticklabels=[
            "All-station profile",
            "Existing two groups",
            "Holiday-aware two groups",
            "Station history",
        ],
        xlabel="Mean squared Hellinger distance",
        title=f"Future profile error  ·  H1 2025, n={scores.n.iloc[0]:,}",
    )
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, max(vals) * 1.3)
    for i, v in enumerate(vals):
        axes[0].text(v + max(vals) * 0.018, i, f"{v:.5f}", va="center", fontsize=9)
    for j, (design, label) in enumerate(
        zip(DESIGNS, ("Existing two groups", "Holiday-aware two groups"))
    ):
        tab = stable[stable.design.eq(design)].set_index("window")
        y = tab.loc[["2025Q1_matched", "2025Q2_matched"], "ari_refit"]
        x = np.arange(2) + (j - 0.5) * 0.28
        axes[1].bar(x, y, width=0.26, color=colors[j + 1], label=label)
        for a, v in zip(x, y):
            axes[1].text(a, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["Jan–Mar", "Apr–Jun"],
        ylim=(0, 1),
        ylabel="Adjusted Rand index",
        title=f"Refit agreement  ·  same {stable.eligible.iloc[0]:,} stations",
    )
    axes[1].legend(loc="upper left", fontsize=8, frameon=False)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Seoul Bike station profiles  |  Observed records only", fontsize=14)
    target = ROOT / "results/figures/cluster_adoption.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=170)
    plt.close(fig)
