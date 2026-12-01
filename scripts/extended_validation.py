"""Refit selected partitions on common IDs across policies, windows, seeds and subsamples."""
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from threadpoolctl import threadpool_limits

from extended_features import OUT, baseline
from cluster_methods import SEEDS
from extended_grid import BUNDLES, cohort, design, eligible, fit, read, save, scores

# Exploratory shortlist, fixed here after the full-cohort screen. See report for rationale.
SHORTLIST = [
    ("A48", "kmeans", 2), ("B168", "kmeans", 3), ("C_use", "kmeans", 2), ("C_use", "kmeans", 3),
    ("D_season", "kmeans", 3), ("E_stats", "kmeans", 3), ("F_stats", "kmeans", 4),
    ("F_all", "kmeans", 3),
]
SUB_BUNDLES = ("A48", "C_use", "D_season", "E_stats", "F_stats")
WINDOWS = tuple(combinations(("winter", "spring", "summer", "autumn"), 2))


@lru_cache(maxsize=12)
def data(window="full", policy="active_day"):
    return read(window, policy)


def partition(frame, bundle, method, k, seed=7):
    x, _ = design(frame, bundle)
    lab, _ = fit(x, method, k, seed=seed)
    return lab, x


def order_labels(lab, frame):
    # Sorted by weekday AM-minus-PM share, like PR #4; numbering is local to a setting.
    means = frame.filter(regex="^A_weekday").groupby(lab).mean().to_numpy()
    order = np.argsort(-(means[:, 7:10].sum(axis=1)-means[:, 17:20].sum(axis=1)))
    return np.argsort(order)[lab]+1


def pair_test(config, ids, a, b):
    bundle, method, k = config
    left, right = data(*a).loc[ids], data(*b).loc[ids]
    shared = eligible(left, bundle) & eligible(right, bundle)
    n = int(shared.sum())
    row = dict(left="/".join(a), right="/".join(b), n=n, target_n=len(ids))
    if n < 2*k:
        return dict(**row, ari=np.nan, reason="insufficient_common_support")
    lab1, _ = partition(left.loc[shared], *config)
    lab2, _ = partition(right.loc[shared], *config)
    return dict(**row, ari=adjusted_rand_score(lab1, lab2), reason="",
                min_left=np.bincount(lab1).min(), min_right=np.bincount(lab2).min())


def stability(config, frame, labels, x):
    bundle, method, k = config
    rows = []
    initial = [fit(x, method, k, seed=s, n_init=1)[0] for s in SEEDS]
    for (i, lab), (j, other) in combinations(zip(SEEDS, initial), 2):
        rows.append(dict(check="initialization", left=i, right=j, n=len(x),
                         ari=adjusted_rand_score(lab, other)))
    for seed in SEEDS:
        pos = np.sort(np.random.default_rng(seed).choice(len(frame), int(.8*len(frame)), replace=False))
        new, _ = partition(frame.iloc[pos], *config)
        rows.append(dict(check="station_subsample", left="full", right=seed, n=len(pos),
                         ari=adjusted_rand_score(labels[pos], new)))
    pairs = [("policy", ("full", "active_day"), ("full", "observed")),
             ("interleaved_weeks", ("odd", "active_day"), ("even", "active_day")),
             ("interleaved_fortnights", ("odd14", "active_day"), ("even14", "active_day"))]
    if not {"M", "S"}.intersection(BUNDLES[bundle]):
        for a, b in (("early", "late"), *WINDOWS):
            pairs.append(("half_period" if a == "early" else "season_pair",
                          (a, "active_day"), (b, "active_day")))
    for check, a, b in pairs:
        rows.append(dict(check=check, **pair_test(config, frame.index, a, b)))
    for quality in (0, 1, 2):
        take = pd.qcut(frame.q_recorded, 3, labels=False) == quality
        new, _ = partition(frame[take], *config)
        rows.append(dict(check="coverage_tercile", left="full", right=quality+1, n=take.sum(),
                         ari=adjusted_rand_score(labels[take], new)))
    if "E" in BUNDLES[bundle]:
        new, _ = partition(frame.drop(columns="E_zero"), *config)
        rows.append(dict(check="omit_zero_share", left="full", right="omit", n=len(x),
                         ari=adjusted_rand_score(labels, new)))
    if bundle.startswith("F"):
        w = dict(BUNDLES[bundle], A=2)
        xx, _ = design(frame, bundle, w)
        new, _ = fit(xx, method, k)
        rows.append(dict(check="double_profile_weight", left="equal", right="double_A", n=len(x),
                         ari=adjusted_rand_score(labels, new)))
    return rows


def summarize(frame, lab, key):
    numeric = frame.filter(regex=r"^(A_|B_|C_|E_|M_|L_|q_)").copy()
    numeric["daily_recorded"] = np.expm1(frame.L_log_daily)
    rows = []
    for group, sub in numeric.groupby(lab):
        stat = pd.DataFrame({"mean": sub.mean(), "p10": sub.quantile(.1),
                             "median": sub.median(), "p90": sub.quantile(.9)})
        rows.append(stat.rename_axis("feature").reset_index().assign(setting=key, cluster=group, n=len(sub)))
    return pd.concat(rows)


def run():
    base = baseline()
    ids = cohort(data())
    frame = data().loc[ids]
    archived = pd.read_csv(OUT / "grid_labels.csv.gz", dtype={"station_id": str}).set_index("station_id")
    labels = base[["role", "cluster", "relative_margin"]].rename(columns={"cluster": "pr4"})
    labels["in_screen"] = labels.index.isin(ids)
    comparisons, details, stats, links, fits = [], [], [], [], []
    for parent in (1, 2):
        sub = frame.loc[base.loc[ids, "cluster"] == parent]
        parent_labels = {}
        for bundle in SUB_BUNDLES:
            x, _ = design(sub, bundle)
            d = squareform(pdist(x))
            for k in (2, 3, 4):
                lab, _ = fit(x, "kmeans", k)
                key = f"C{parent}-{bundle}-kmeans-{k}"
                comparisons.append(dict(parent=parent, bundle=bundle, k=k, setting=key,
                    **scores(x, d, lab, sub, base.loc[sub.index, "cluster"].to_numpy())))
                parent_labels[key] = order_labels(lab, sub)
        save(f"within_C{parent}_labels.csv.gz", pd.DataFrame(parent_labels, index=sub.index).reset_index())
    save("within_grid.csv", pd.DataFrame(comparisons))
    # Three distinct mechanisms in each fixed PR #4 group, including annual constraints.
    for parent, choices in [(0, SHORTLIST), (1, [(b, "kmeans", 2) for b in ("C_use", "D_season", "E_stats")]),
                            (2, [(b, "kmeans", 2) for b in ("C_use", "D_season", "E_stats")])]:
        sub = frame if parent == 0 else frame.loc[base.loc[ids, "cluster"] == parent]
        for bundle, method, k in choices:
            config = (bundle, method, k)
            tag = f"{bundle}-{method}-{k}"
            key = tag if not parent else f"C{parent}-{tag}"
            lab, x = partition(sub, *config)
            if parent == 0 and adjusted_rand_score(archived.loc[sub.index, tag], lab) != 1:
                raise ValueError(f"Detailed fit differs from grid: {tag}")
            ordered = order_labels(lab, sub)
            labels[key] = pd.Series(ordered, index=sub.index, dtype="Int64")
            details.extend(dict(setting=key, **r) for r in stability(config, sub, lab, x))
            stats.append(summarize(sub, ordered, key))
            d = squareform(pdist(x))
            s = silhouette_samples(d, lab, metric="precomputed")
            for j in np.unique(ordered):
                take = ordered == j
                centers = x[take].mean(axis=0, keepdims=True)
                nearest = sub.index[take][cdist(x[take], centers).argmin()]
                fits.append(dict(setting=key, cluster=j, n=take.sum(), silhouette=s[take].mean(),
                                 negative_fraction=(s[take] < 0).mean(), nearest_mean_id=nearest))
            counts = pd.crosstab(base.loc[sub.index, "cluster"], ordered)
            for old in counts.index:
                for new in counts:
                    links.append(dict(setting=key, pr4=old, cluster=new, n=counts.loc[old, new]))
    # Opposite centered day contrasts are highly correlated. Retain one per pair.
    trimmed = frame.drop(columns=frame.filter(regex=r"^W_[03]_").columns)
    redundancy = []
    contrast_labels = {}
    for bundle in ("F_day", "F_all", "F_all_volume"):
        for k in (2, 3, 4):
            tag = f"{bundle}-kmeans-{k}"
            lab, x = partition(trimmed, bundle, "kmeans", k)
            contrast_labels[tag] = order_labels(lab, frame)
            redundancy.append(dict(setting=tag, remaining_dim=x.shape[1], n=len(lab),
                                   ari=adjusted_rand_score(archived.loc[ids, tag], lab)))
    save("day_contrast_check.csv", pd.DataFrame(redundancy))
    save("day_contrast_labels.csv.gz", pd.DataFrame(contrast_labels, index=ids).reset_index())
    # Project all C-eligible stations onto the fixed exploratory solution.
    name = "C_use-kmeans-3"
    new = data().loc[eligible(data(), "C_use")]
    x, _ = design(frame, "C_use")
    centers = np.stack([x[labels.loc[ids, name].eq(j).to_numpy(dtype=bool)].mean(axis=0)
                        for j in (1, 2, 3)])
    _, transforms = design(frame, "C_use")
    columns = [r["feature"] for r in transforms if r["keep"]]
    save("C3_centers.csv", pd.DataFrame(centers, columns=columns).assign(cluster=[1, 2, 3]))
    applied, _ = design(frame, "C_use", project=new)
    distance = cdist(applied, centers)
    rank = np.sort(distance, axis=1)
    labels["C3_fixed"] = pd.Series(distance.argmin(axis=1)+1, index=new.index, dtype="Int64")
    labels["C3_margin"] = pd.Series(1-rank[:, 0]/rank[:, 1], index=new.index)
    labels["C3_role"] = np.select([labels.in_screen, labels.C3_fixed.isna()],
                                  ["fit", "unsupported"], default="project")
    np.testing.assert_array_equal(labels.loc[ids, name], labels.loc[ids, "C3_fixed"])
    shared = ids[eligible(data("full", "observed").loc[ids], "C_use")]
    for b, k in (("A48", 2), ("C_use", 3)):
        details.append(dict(setting=f"{b}-kmeans-{k}", check="policy_matched_A_C",
                            **pair_test((b, "kmeans", k), shared,
                                        ("full", "active_day"), ("full", "observed"))))
    stats.append(summarize(frame, base.loc[frame.index, "cluster"].to_numpy(), "PR4_on_screen"))
    save("assignments.csv", labels.reset_index())
    save("stability.csv", pd.DataFrame(details))
    save("correspondence.csv", pd.DataFrame(links))
    save("group_summary.csv.gz", pd.concat(stats))
    save("groups.csv", pd.DataFrame(fits))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
