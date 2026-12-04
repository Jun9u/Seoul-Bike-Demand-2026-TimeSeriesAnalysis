"""Compare station patterns at finer resolutions on the original training cohort."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from threadpoolctl import threadpool_limits

from cluster_methods import SEEDS, mapping
from extended_features import OUT, baseline
from extended_grid import cohort, design, eligible, fit, save
from extended_validation import WINDOWS, data, order_labels, partition

BUNDLE = "C_use"
MEASURES = ["C_am_pm", "C_weekend", "C_width", "C_morning", "C_midday", "C_evening", "C_night",
            "E_lag168", "q_summer_winter_ratio", "q_recorded", "q_days", "L_log_daily"]


def compare_pair(bundle, k, anchor, left, right):
    """Match each independent fit separately to full-period labels on shared IDs."""
    shared = anchor.index[eligible(left, bundle) & eligible(right, bundle)]
    ref = anchor.loc[shared].to_numpy()-1
    a, _ = partition(left.loc[shared], bundle, "kmeans", k)
    b, _ = partition(right.loc[shared], bundle, "kmeans", k)
    ari = adjusted_rand_score(a, b)
    a = mapping(ref, a, k)[a]+1
    b = mapping(ref, b, k)[b]+1
    def best_overlap(mask, fit_labels):
        intersections = np.bincount(fit_labels[mask], minlength=k+1)[1:]
        unions = mask.sum()+np.bincount(fit_labels, minlength=k+1)[1:]-intersections
        return np.max(intersections/unions)

    groups = []
    for j in range(1, k+1):
        overlap = ((a == j) & (b == j)).sum()
        union = ((a == j) | (b == j)).sum()
        groups.append(dict(cluster=j, left_n=(a == j).sum(), right_n=(b == j).sum(),
                           overlap=overlap, union=union, jaccard=overlap/union,
                           anchor_n=(ref == j-1).sum(),
                           best_left_jaccard=best_overlap(ref == j-1, a),
                           best_right_jaccard=best_overlap(ref == j-1, b)))
    return len(shared), ari, groups


def make_figure(f, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from extended_features import FIG

    fig, axes = plt.subplots(2, 3, layout="constrained", sharex=True, sharey=True, figsize=(10.8, 5.6))
    for j, ax in enumerate(axes.flat, start=1):
        g = f.loc[labels == j]
        # One denominator per station for both day types; preserve the weekend/weekday level.
        a = g.filter(regex="^A_").to_numpy().reshape(-1, 2, 24)
        p = a*100/a[:, 0].sum(axis=1)[:, None, None]
        for y, lab, color in zip(p.transpose(1, 0, 2), ("Weekday", "Weekend"), ("#195b86", "#c26a29")):
            ax.plot(y.mean(axis=0), color=color, label=lab, lw=2)
            band = np.quantile(y, [.1, .9], axis=0)
            ax.fill_between(range(24), *band, color=color, alpha=.11)
        ax.set_title(f"S{j}   ·   {len(g):,} stations", loc="left")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Hour (KST)")
    fig.supylabel("Hourly share of weekday total (%)")
    fig.savefig(FIG / "extended_six_profiles.png", dpi=155)
    plt.close(fig)


def run():
    full = data()
    f = full.loc[cohort(full)]
    archived = pd.read_csv(OUT / "grid_labels.csv.gz", dtype={"station_id": str}).set_index("station_id").loc[f.index]
    grid = pd.read_csv(OUT / "grid.csv").set_index("setting")
    baseline_labels = baseline().loc[full.index]
    table = baseline_labels[["role", "cluster"]].rename(columns={"cluster": "pr4"}).copy()
    table["fit"] = table.index.isin(f.index)
    measures, groups, profiles, members, centers = [], [], [], [], []
    pairs = [("half_period", "early", "late", "active_day"), ("policy", "full", "full", "observed"),
             ("fortnight", "odd14", "even14", "active_day")]
    pairs += [("seasons", a, b, "active_day") for a, b in WINDOWS]
    for bundle in (BUNDLE, "B168", "F_stats", "F_all"):
        x, audit = design(f, bundle)
        if bundle == BUNDLE:
            supported = full.loc[eligible(full, bundle)]
            projected, _ = design(f, bundle, project=supported)
        for k in range(3, 11):
            key = f"{bundle}-kmeans-{k}"
            labs, _ = fit(x, "kmeans", k)
            assert adjusted_rand_score(labs, archived[key]) == 1
            labels = pd.Series(order_labels(labs, f), index=f.index)
            prefix = dict(bundle=bundle, k=k)
            for check, a, b, policy in pairs:
                if bundle == "F_all" and check in ("half_period", "seasons"):
                    continue  # neither window contains a complete annual cycle
                left, right = data(a).loc[f.index], data(b, policy).loc[f.index]
                n, ari, matched = compare_pair(bundle, k, labels, left, right)
                measures.append(dict(**prefix, check=check, left=a, right=b+"/"+policy, n=n, ari=ari))
                if bundle == BUNDLE:
                    groups.extend(dict(**prefix, check=check, left=a, right=b+"/"+policy, **r) for r in matched)
            if bundle != BUNDLE:
                continue
            single = [fit(x, "kmeans", k, seed=s, n_init=1)[0] for s in SEEDS]
            for (a, first), (b, second) in combinations(zip(SEEDS, single), 2):
                measures.append(dict(**prefix, check="seed", left=a, right=b, n=len(f),
                                     ari=adjusted_rand_score(first, second)))
            for seed in SEEDS:
                pos = np.sort(np.random.default_rng(seed).choice(len(f), int(.8*len(f)), replace=False))
                new, _ = partition(f.iloc[pos], bundle, "kmeans", k)
                measures.append(dict(**prefix, check="station_sample", left="full", right=seed, n=len(pos),
                                     ari=adjusted_rand_score(labels.iloc[pos], new)))
            for method in ("kmedoids", "ward", "gmm"):
                other = archived[f"{bundle}-{method}-{k}"]
                measures.append(dict(**prefix, check="method", left="kmeans", right=method, n=len(f),
                                     ari=adjusted_rand_score(labels, other)))
            cent = np.stack([x[labels == j].mean(axis=0) for j in range(1, k+1)])
            names = [r["feature"] for r in audit if r["keep"]]
            centers.append(pd.DataFrame(cent, columns=names).assign(k=k, cluster=range(1, k+1)))
            dist = cdist(projected, cent)
            table[f"C{k}"] = pd.Series(dist.argmin(axis=1)+1, index=supported.index, dtype="Int64")
            np.testing.assert_array_equal(labels, table.loc[f.index, f"C{k}"])
            if k == 6:
                ranked = np.sort(dist, axis=1)
                table["C6_margin"] = pd.Series(1-ranked[:, 0]/ranked[:, 1], index=supported.index)
                make_figure(f, labels)
            sil = silhouette_samples(x, labs)
            assert np.isclose(grid.loc[key, "silhouette"], sil.mean())
            for j in range(1, k+1):
                mask = (labels == j).to_numpy()
                g = f.loc[mask, MEASURES].copy()
                g["daily_recorded"] = np.expm1(g.pop("L_log_daily"))
                center_id = g.index[cdist(x[mask], cent[j-1:j]).argmin()]
                stats = dict(k=k, cluster=j, n=len(g), nearest_id=center_id, silhouette=sil[mask].mean(),
                             negative_silhouette=(sil[mask] < 0).mean())
                for col in g:
                    stats[col] = g[col].median()
                    stats[col+"_p10"], stats[col+"_p90"] = g[col].quantile([.1, .9])
                early = data("early").loc[g.index, "C_weekend"]
                late = data("late").loc[g.index, "C_weekend"]
                stats.update(fixed_early_weekend=early.median(), fixed_late_weekend=late.median(),
                             both_halves_weekend_above_one=(early.gt(1) & late.gt(1)).sum())
                profiles.append(stats)
            for other in (3, 5, 6, 8):
                if other >= k:
                    continue
                overlap = pd.crosstab(table.loc[f.index, f"C{other}"], labels)
                for a in overlap.index:
                    for b in overlap:
                        members.append(dict(left_k=other, left_cluster=a, right_k=k, right_cluster=b,
                                            n=overlap.loc[a, b]))
    save("resolution_checks.csv", pd.DataFrame(measures))
    save("resolution_group_stability.csv", pd.DataFrame(groups))
    save("resolution_profiles.csv", pd.DataFrame(profiles))
    save("resolution_overlap.csv", pd.DataFrame(members))
    save("resolution_centers.csv", pd.concat(centers))
    save("resolution_assignments.csv", table.reset_index())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
