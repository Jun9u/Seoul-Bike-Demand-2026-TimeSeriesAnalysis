"""Distance geometry, reproducible multi-start fits and permutation-invariant comparison."""

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples

METHODS = ("kmedoids", "kmeans")
SEEDS = (7, 19, 41, 83, 167, 337)
KS = range(2, 9)


def geometry(profile, method):
    if not np.isfinite(profile).all() or (profile < 0).any() or not np.allclose(profile.sum(axis=1), 1):
        raise ValueError("Expected complete unit-sum profiles")
    return profile if method == "kmedoids" else np.sqrt(profile)


def distances(x, y, method):
    if method == "kmedoids":
        return 0.5 * cdist(x, y, "cityblock")
    return cdist(x, y, "euclidean")


def pairwise(x, method):
    return squareform(0.5 * pdist(x, "cityblock") if method == "kmedoids" else pdist(x))


@dataclass
class Fit:
    labels: np.ndarray
    centers: np.ndarray
    objective: float
    seed: int


def alternate_medoids(d, k, seed):
    """Distance-weighted seeding, exact within-cluster medoid updates (alternate algorithm)."""
    rng = np.random.default_rng(seed)
    centers = [rng.integers(len(d))]
    nearest = d[:, centers[0]]
    for _ in range(1, k):
        centers.append(rng.choice(len(d), p=nearest / nearest.sum()))
        nearest = np.minimum(nearest, d[:, centers[-1]])
    centers = np.array(centers)
    for _ in range(200):
        labels = d[:, centers].argmin(axis=1)
        updated = centers.copy()
        for j in range(k):
            members = np.flatnonzero(labels == j)
            costs = d[np.ix_(members, members)].sum(axis=1)
            if costs.min() < costs[members == centers[j]][0]:
                updated[j] = members[costs.argmin()]
        if np.array_equal(centers, updated):
            return labels, centers
        centers = updated
    raise RuntimeError("Medoid updates did not converge")


def refine_swaps(d, centers):
    """PAM SWAP: evaluate every single replacement, reusing each candidate's add gain."""
    centers = centers.copy()
    for _ in range(200):
        to_centers = d[:, centers]
        labels = to_centers.argmin(axis=1)
        nearest, second = np.partition(to_centers, 1, axis=1)[:, :2].T
        with_added = np.minimum(d, nearest[:, None])
        gain = with_added.sum(axis=0) - nearest.sum()
        swaps = np.empty((len(centers), len(d)))
        for j in range(len(centers)):
            member = labels == j
            penalty = np.minimum(d[member], second[member, None]) - with_added[member]
            swaps[j] = gain + penalty.sum(axis=0)
        swaps[:, centers] = np.inf
        j, h = np.unravel_index(swaps.argmin(), swaps.shape)
        if swaps[j, h] >= -1e-9:
            return labels, centers
        centers[j] = h
    raise RuntimeError("PAM swaps did not converge")


def best_fit(x, d, method, k, seeds=SEEDS):
    candidates = []
    start = perf_counter()
    for seed in seeds:
        if method == "kmedoids":
            _, c = alternate_medoids(d, k, seed)
            labels, c = refine_swaps(d, c)
            centers = x[c]
            objective = d[np.arange(len(d)), c[labels]].sum()
        else:
            model = KMeans(n_clusters=k, random_state=seed, n_init=1, max_iter=500, tol=1e-8).fit(x)
            labels, centers, objective = model.labels_, model.cluster_centers_, model.inertia_
        candidates.append(Fit(labels, centers, float(objective), seed))
    seconds = perf_counter() - start
    aris = [adjusted_rand_score(a.labels, b.labels) for a, b in combinations(candidates, 2)]
    return min(candidates, key=lambda f: f.objective), min(aris), np.median(aris), seconds


def canonical(fit, p):
    """Order groups by descending weekday 07–09 share minus 17–19 share."""
    means = np.stack([p[fit.labels == j].mean(axis=0) for j in range(len(fit.centers))])
    order = np.argsort(-(means[:, 7:10].sum(axis=1) - means[:, 17:20].sum(axis=1)), kind="stable")
    return Fit(np.argsort(order)[fit.labels], fit.centers[order], fit.objective, fit.seed)


def mapping(ref, other, k):
    table = np.zeros((k, k), dtype=int)
    np.add.at(table, (ref, other), 1)
    a, b = linear_sum_assignment(-table)
    result = np.empty(k, dtype=int)
    result[b] = a
    return result


def score_fit(profile, d, tv, fit, method):
    lab = fit.labels
    native = silhouette_samples(d, lab, metric="precomputed")
    common = (
        native if method == "kmedoids" and d is tv else silhouette_samples(tv, lab, metric="precomputed")
    )
    n = len(lab)
    total = d.sum()
    internal_sum, internal_pairs, rows = 0.0, 0, []
    for j in range(len(fit.centers)):
        members = np.flatnonzero(lab == j)
        size = len(members)
        subtotal = d[np.ix_(members, members)].sum()
        pairs = size * (size - 1)
        internal_sum += subtotal
        internal_pairs += pairs
        avg = profile[members].mean(axis=0)
        rows.append(
            {
                "cluster": j + 1,
                "n": size,
                "silhouette": native[members].mean(),
                "mean_within_pair": subtotal / max(1, pairs),
                "weekday_peak": avg[:24].argmax(),
                "weekend_peak": avg[24:].argmax(),
                "am_share": avg[7:10].sum() / avg[:24].sum(),
                "pm_share": avg[17:20].sum() / avg[:24].sum(),
                "weekend_ratio": avg[24:].sum() / avg[:24].sum(),
            }
        )
    return {
        "silhouette": native.mean(),
        "silhouette_tvd": common.mean(),
        "min_size": min(r["n"] for r in rows),
        "mean_within_pair": internal_sum / internal_pairs,
        "mean_between_pair": (total - internal_sum) / (n * (n - 1) - internal_pairs),
    }, rows
