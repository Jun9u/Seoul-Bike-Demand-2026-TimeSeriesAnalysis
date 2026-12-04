"""Screen feature bundles on one station intersection, preserving every fitted partition."""
from math import sqrt

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from check_clusters import manual_scores
from cluster_methods import alternate_medoids
from extended_features import CACHE, OUT, baseline

BUNDLES = {
    "A48": {"A": 1}, "B168": {"B": 1}, "C_use": {"C": 1},
    "D_season": {"M": .5, "S": .5}, "E_stats": {"E": 1},
    "F_day": {"A": 1, "W": 1}, "F_season": {"A": 1, "M": .5, "S": .5},
    "F_stats": {"A": 1, "E": 1}, "F_all": {"A": 1, "W": 1, "M": .5, "S": .5, "E": 1},
    "F_all_volume": {"A": 1, "W": 1, "M": .5, "S": .5, "E": 1, "L": 1},
}
SCALAR = {"C", "M", "E", "L"}


def read(window="full", policy="active_day"):
    return pd.read_parquet(CACHE / f"{policy}_{window}.parquet")


def eligible(frame, bundle):
    ok = pd.Series(True, index=frame.index)
    for block in BUNDLES[bundle]:
        cols = frame.filter(regex=f"^{block}_")
        if cols.empty:
            return ok & False
        ok &= np.isfinite(cols).all(axis=1)
        if block == "A":
            ok &= frame.q_min48 >= 8
        if block in ("B", "W", "C"):
            ok &= frame.q_min168 >= 4
        if block in ("M", "S"):
            ok &= (frame.q_month_coverage >= .5) & (frame.q_season_min >= 4)
    return ok


def cohort(frame):
    base = baseline()
    available = pd.DataFrame({b: eligible(frame, b) for b in BUNDLES}).all(axis=1)
    return base.index[base.role.eq("fit_common") & available.reindex(base.index, fill_value=False)]


def design(frame, bundle, weights=None, project=None):
    """Fit transforms on the supplied stations only. Weights specify relative squared distances."""
    parts, audit = [], []
    for block, weight in (weights or BUNDLES[bundle]).items():
        data = frame.filter(regex=f"^{block}_")
        if not np.isfinite(data).all().all():
            raise ValueError(f"Incomplete block {block}")
        target = frame if project is None else project
        if block in SCALAR:
            keep = []
            correlations = data.corr(method="spearman").abs()
            for col in data:
                duplicate = next((j for j in keep if correlations.loc[j, col] > .95), None)
                if data[col].nunique() < 2 or duplicate:
                    audit.append(dict(block=block, feature=col, keep=False, redundant_with=duplicate))
                else:
                    keep.append(col)
            data = data[keep]
            low, med, high = data.quantile([.25, .5, .75]).to_numpy()
            scale = high-low
            scale = np.where(scale > 1e-10, scale, data.std(ddof=0))
            x = np.clip((data.to_numpy()-med)/scale, -5, 5)
            applied = x if project is None else np.clip((target[data.columns].to_numpy()-med)/scale, -5, 5)
        else:
            x = data.to_numpy()
            applied = target[data.columns].to_numpy()
            if block in ("A", "B"):
                x = np.sqrt(x)
                applied = x if project is None else np.sqrt(applied)
        # E||Xi-Xj||² for two training draws, independent of dimension.
        norm = sqrt(2*np.var(x, axis=0).sum())
        if norm == 0:
            raise ValueError(f"No variation in {block}")
        parts.append(applied * sqrt(weight)/norm)
        for i, col in enumerate(data):
            row = dict(block=block, feature=col, keep=True, weight=weight, block_norm=norm)
            if block in SCALAR:
                row.update(center=med[i], scale=scale[i])
            audit.append(row)
    return np.concatenate(parts, axis=1), audit


def fit(x, method, k, seed=7, distance=None, tree=None, n_init=4):
    convergence = True
    if method == "kmeans":
        est = KMeans(n_clusters=k, n_init=n_init, random_state=seed, max_iter=500, tol=1e-6).fit(x)
        labels = est.labels_
    elif method == "kmedoids":
        if distance is None:
            distance = squareform(pdist(x))
        starts = [alternate_medoids(distance, k, s) for s in (seed, seed+12)]
        labels, _ = min(starts, key=lambda r: distance[np.arange(len(x)), r[1][r[0]]].sum())
    elif method == "ward":
        labels = cut_tree(linkage(x, method="ward") if tree is None else tree, n_clusters=k).ravel()
    elif method == "gmm":
        est = GaussianMixture(n_components=k, covariance_type="diag", n_init=2, reg_covar=1e-6,
                              random_state=seed, max_iter=200).fit(x)
        labels = est.predict(x)
        convergence = est.converged_
    elif method == "hdbscan":
        labels = HDBSCAN(min_cluster_size=k, min_samples=10, n_jobs=1, copy=True).fit_predict(x)
    else:
        raise ValueError(method)
    return labels, convergence


def eta2(x, labels):
    total = ((x-x.mean())**2).sum()
    return sum((labels == j).sum()*(x[labels == j].mean()-x.mean())**2
               for j in np.unique(labels))/total if total else np.nan


def scores(x, d, labels, frame, base):
    inside = labels >= 0
    lab = labels[inside]
    sizes = np.unique(lab, return_counts=True)[1]
    result = dict(n=len(labels), assigned=inside.sum(), coverage=inside.mean(), groups=len(sizes),
                  sizes="|".join(map(str, sizes)), noise=(~inside).sum())
    if 1 < len(sizes) < len(lab):
        xx, dd = (x, d) if inside.all() else (x[inside], d[np.ix_(inside, inside)])
        _, lab = np.unique(lab, return_inverse=True)
        sil, within, between = manual_scores(dd, lab)
        result.update(silhouette=sil.mean(), within=within, between=between,
                      ch=calinski_harabasz_score(xx, lab), db=davies_bouldin_score(xx, lab),
                      min_size=sizes.min(), baseline_ari=adjusted_rand_score(base[inside], lab),
                      coverage_eta2=eta2(frame.q_recorded.to_numpy()[inside], lab),
                      log_daily_eta2=eta2(frame.L_log_daily.to_numpy()[inside], lab))
    return result


def save(name, frame):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, float_format="%.9g",
                 compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)


def screen():
    frame = read()
    base = baseline()
    ids = cohort(frame)
    rows, labels, eligibility, audits, corrs = [], {}, {}, [], []
    for bundle in BUNDLES:
        eligibility[bundle] = eligible(frame, bundle)
        sub = frame.loc[ids]
        x, audit = design(sub, bundle)
        audits.extend(dict(bundle=bundle, **r) for r in audit)
        d = squareform(pdist(x))
        tree = linkage(x, method="ward")
        for method in ("kmeans", "kmedoids", "ward", "gmm", "hdbscan"):
            for k in ((20, 50, 100) if method == "hdbscan" else range(2, 11)):
                lab, converged = fit(x, method, k, distance=d, tree=tree)
                key = f"{bundle}-{method}-{k}"
                labels[key] = np.where(lab >= 0, lab+1, -1)
                rows.append(dict(setting=key, bundle=bundle, method=method, parameter=k,
                                 converged=converged, dim=x.shape[1],
                                 **scores(x, d, lab, sub, base.loc[ids, "cluster"].to_numpy())))
        print(bundle, len(ids), flush=True)
    # Audit within-block profile redundancies as well as scalar-feature pruning.
    for block in ("A", "B", "C", "M", "S", "W", "E"):
        corr = frame.loc[ids].filter(regex=f"^{block}_").corr(method="spearman")
        a, b = np.where(np.triu(corr.abs().to_numpy() > .95, 1))
        corrs.extend(dict(block=block, feature=corr.index[i], other=corr.index[j],
                          spearman=corr.iat[i, j]) for i, j in zip(a, b))
    save("correlations.csv", pd.DataFrame(corrs))
    save("grid.csv", pd.DataFrame(rows))
    save("grid_labels.csv.gz", pd.DataFrame(labels, index=ids).reset_index())
    save("transform.csv", pd.DataFrame(audits))
    save("eligibility.csv", pd.DataFrame(eligibility).assign(role=base.role,
         in_screen=frame.index.isin(ids)).reset_index())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        screen()
