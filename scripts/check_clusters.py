"""Independently tabulate training bins, reconstruct assignments, and audit all 28 grid scores."""

import numpy as np
import pandas as pd
from cluster_inputs import OUT, POLICIES, load_inputs
from cluster_methods import alternate_medoids, refine_swaps
from eda_features import BINS
from eda_panel import LOCAL, TRAIN
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits


def training_bins(ids):
    shape = (len(ids), 48)
    totals = {p: np.zeros(shape, dtype=np.int64) for p in POLICIES}
    counts = {p: np.zeros(shape, dtype=np.int64) for p in POLICIES}
    for month in TRAIN:
        d = pd.read_parquet(LOCAL / "panel" / f"{month.strftime('%Y%m')}.parquet")
        sites = ids.get_indexer(d.station_id)
        if sites.min() < 0 or not d.timestamp.dt.to_period("M").eq(month).all():
            raise ValueError(f"Invalid key in {month}")
        bins = d.timestamp.dt.hour.to_numpy() + 24 * (d.timestamp.dt.dayofweek >= 5).to_numpy()
        code = sites * 48 + bins
        original = d.observed_rentals.notna().to_numpy()
        conditional = d.status.isin(["isolated_gap", "active_day_gap"]).to_numpy()
        value = d.observed_rentals.fillna(0).to_numpy(dtype=np.int64)
        for p, valid in (("active_day", original | conditional), ("observed", original)):
            counts[p] += np.bincount(code[valid], minlength=len(ids) * 48).reshape(shape)
            np.add.at(totals[p].ravel(), code[valid], value[valid])
    return totals, counts


def manual_scores(d, labels):
    sizes = np.bincount(labels)
    sums = np.stack([d[:, labels == j].sum(axis=1) for j in range(len(sizes))], axis=1)
    rows = np.arange(len(d))
    own = sums[rows, labels] / np.maximum(1, sizes[labels] - 1)
    means = sums / sizes
    means[rows, labels] = np.inf
    other = means.min(axis=1)
    s = np.divide(
        other - own, np.maximum(other, own), out=np.zeros_like(own), where=np.maximum(other, own) > 0
    )
    s[sizes[labels] == 1] = 0
    pairs = (sizes * (sizes - 1)).sum()
    within = sums[rows, labels].sum()
    return s, within / pairs, (d.sum() - within) / (len(d) * (len(d) - 1) - pairs)


def validate():
    stations, stats, profiles, common = load_inputs()
    ids = stations.index
    totals, counts = training_bins(ids)
    normalized = {}
    for p in POLICIES:
        expected = np.divide(
            totals[p], counts[p], out=np.full(totals[p].shape, np.nan), where=counts[p] > 0
        )
        np.testing.assert_allclose(expected, profiles[p].to_numpy(), rtol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(counts[p].min(axis=1), stats[p].min_bin_days)
        np.testing.assert_array_equal(totals[p].sum(axis=1), stations.rentals)
        normalized[p] = expected / expected.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(
        common, (counts["observed"].min(axis=1) >= 8) & (counts["active_day"].min(axis=1) >= 8)
    )
    a = (
        pd.read_csv(OUT / "assignments.csv", dtype={"station_id": str})
        .set_index("station_id", verify_integrity=True)
        .loc[ids]
    )
    np.testing.assert_array_equal(a.role.eq("fit_common"), common)
    if (
        len(pd.read_csv(OUT / "assignments.csv")) != len(ids)
        or a[["features", "policy", "method", "k", "train_start", "train_end"]]
        .drop_duplicates()
        .shape[0]
        != 1
    ):
        raise ValueError("Assignment key or model metadata mismatch")
    centers = pd.read_csv(OUT / "centers.csv").set_index("cluster")[BINS]
    x = np.sqrt(normalized["active_day"])
    lab = a.cluster.to_numpy() - 1
    d = cdist(x, centers)
    np.testing.assert_array_equal(lab, d.argmin(axis=1))
    np.testing.assert_allclose(d.min(axis=1), a.center_distance, atol=2e-10)
    for j in range(len(centers)):
        np.testing.assert_allclose(centers.iloc[j], x[common & (lab == j)].mean(axis=0), atol=2e-10)
    other = a.loc[common, "observed_refit_cluster"].to_numpy(dtype=int) - 1
    co = pd.read_csv(OUT / "comparisons.csv").set_index("comparison")
    np.testing.assert_allclose(adjusted_rand_score(lab[common], other), co.loc["policy_refit", "ari"])
    obs_dist = cdist(np.sqrt(normalized["observed"][common]), centers)
    np.testing.assert_array_equal(obs_dist.argmin(axis=1) + 1, a.loc[common, "observed_fixed_cluster"])
    grid = pd.read_csv(OUT / "grid.csv")
    groups = pd.read_csv(OUT / "grid_groups.csv")
    for (policy, method), sub in grid.groupby(["policy", "method"]):
        p = normalized[policy][common]
        tv = cdist(p, p, "cityblock") / 2
        v = np.sqrt(p) if method == "kmeans" else p
        dist = cdist(v, v) if method == "kmeans" else tv
        for row in sub.itertuples():
            if method == "kmeans":
                model = KMeans(row.k, random_state=row.best_seed, n_init=1, max_iter=500, tol=1e-8).fit(
                    v
                )
                labels, objective = model.labels_, model.inertia_
            else:
                _, med = alternate_medoids(dist, row.k, row.best_seed)
                labels, med = refine_swaps(dist, med)
                objective = dist[:, med].min(axis=1).sum()
            sil, win, between = manual_scores(dist, labels)
            tv_sil = sil if method == "kmedoids" else manual_scores(tv, labels)[0]
            np.testing.assert_allclose(
                [sil.mean(), tv_sil.mean(), win, between, objective],
                [
                    row.silhouette,
                    row.silhouette_tvd,
                    row.mean_within_pair,
                    row.mean_between_pair,
                    row.objective,
                ],
                rtol=1e-8,
            )
            g = groups[(groups.policy == policy) & (groups.method == method) & (groups.k == row.k)]
            np.testing.assert_array_equal(np.sort(np.bincount(labels)), np.sort(g.n))
    print(
        f"{len(ids):,} unique assignments, {common.sum():,} common, "
        f"{len(TRAIN)} months × 2 policies × 48 bins and {len(grid)} grid comparisons verified."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        validate()
