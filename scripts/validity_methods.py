"""Small, targeted comparisons. Fitting operates on a single phase and a single policy."""
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import softmax, xlogy
from sklearn.cluster import KMeans, SpectralClustering, kmeans_plusplus
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from cluster_methods import SEEDS as BASE_SEEDS, alternate_medoids
from daytype_clustering import fit_one, transformed
from extended_grid import design
from validity_inputs import raw
from validity_shape import shape_fit

SEEDS = (7, 19, 41)


@dataclass(frozen=True)
class Spec:
    rep: str
    method: str = "km"
    k: int = 3
    metric: str = "euclidean"
    parameter: float = 0

    @property
    def minimum_rows(self):
        if self.method == "spectral":
            return max(self.k + 1, int(self.parameter) + 1)
        if self.rep.startswith("pca"):
            return max(self.k + 1, int(self.rep[3:]))
        return self.k + 1

    @property
    def key(self):
        return f"{self.rep}-{self.method}{self.k}-{self.metric}-{self.parameter:g}"


def configurations(view):
    bases = [Spec("hellinger", k=2), Spec("hellinger"), Spec("bin3"), Spec("gauss"),
             Spec("pca4", "fcm", parameter=1.5), Spec("gauss", "fcm", parameter=1.5)]
    if view != "joint":
        return bases + [Spec("raw", "kshape", metric="sbd")]
    bases += [Spec(s) for s in ("raw", "bin2", "bin4", "moving3", "bands", "fft3", "pca4",
                                "pca8", "weekday2", "weekend2")]
    bases += [Spec("use", k=k) for k in (3, 6)]
    bases += [Spec("raw", "medoid", metric=m) for m in
              ("euclidean", "cityblock", "cosine", "correlation", "hellinger", "jensenshannon")]
    bases += [Spec("hellinger", "fcm", parameter=m) for m in (1.5, 2.0)]
    bases += [Spec("use", "fcm", k, parameter=m) for k in (3, 6) for m in (1.5, 2.0)]
    bases += [Spec("raw", "medoid", metric="dtw", parameter=r) for r in (1, 2)]
    bases += [Spec("hellinger", "spectral", parameter=n) for n in (10, 30, 60)]
    return bases


def representation(f, view, kind):
    p = raw(f, view)
    days = p.reshape(len(p), -1, 24)
    restored = None
    if kind == "use":
        return design(f, "C_use")[0], None
    if kind == "raw":
        return p, p
    if kind in ("hellinger", "weekday2", "weekend2"):
        x = np.sqrt(p)
        if kind != "hellinger":
            idx = slice(0, 24) if kind == "weekday2" else slice(24, 48)
            x[:, idx] *= np.sqrt(2)
        return x, p
    if kind in ("gauss", "moving3"):
        y = (gaussian_filter1d(days, 1.0, axis=-1, mode="wrap") if kind == "gauss"
             else uniform_filter1d(days, 3, axis=-1, mode="wrap"))
        return y.reshape(p.shape), y.reshape(p.shape)
    if kind.startswith("bin") or kind == "bands":
        edges = [0, 6, 10, 16, 20, 24] if kind == "bands" else list(range(0, 25, int(kind[3:])))
        masses = np.stack([days[:, :, a:b].sum(axis=2) for a, b in zip(edges, edges[1:])], axis=2)
        restored = np.repeat(masses/np.diff(edges), np.diff(edges), axis=2)
        return masses.reshape(len(p), -1), restored.reshape(p.shape)
    if kind == "fft3":
        z = np.fft.rfft(days, axis=-1, norm="ortho")
        z[:, :, 4:] = 0
        x = np.concatenate([z[:, :, :1].real, np.sqrt(2)*z[:, :, 1:4].real,
                            np.sqrt(2)*z[:, :, 1:4].imag], axis=2)
        restored = np.fft.irfft(z, n=24, axis=-1, norm="ortho").reshape(p.shape)
        x = x.reshape(len(p), -1)
    elif kind.startswith("pca"):
        model = PCA(n_components=int(kind[3:]), svd_solver="full")
        x = model.fit_transform(p)
        restored = model.inverse_transform(x)
    else:
        raise ValueError(kind)
    restored = np.maximum(restored, 0)
    return x, restored/restored.sum(axis=1, keepdims=True)


def dtw_block(a, b, radius):
    """Squared local costs with endpoint anchoring and a Sakoe–Chiba band; no cross-day paths."""
    shape = (len(a), len(b))
    inf = np.full(shape, np.inf)
    previous = {0: np.zeros(shape)}
    for i in range(1, a.shape[1]+1):
        current = {}
        for j in range(max(1, i-radius), min(b.shape[1], i+radius)+1):
            cost = (a[:, i-1, None]-b[None, :, j-1])**2
            current[j] = cost + np.minimum(np.minimum(previous.get(j, inf), previous.get(j-1, inf)),
                                           current.get(j-1, inf))
        previous = current
    return previous[b.shape[1]]


def distance_matrix(x, metric, parameter=0):
    if metric == "hellinger":
        return squareform(pdist(np.sqrt(x)))/np.sqrt(2)
    if metric != "dtw":
        return squareform(pdist(x, metric=metric))
    result = np.empty((len(x), len(x)))
    for a in range(0, len(x), 32):
        b = min(len(x), a+32)
        cost = sum(dtw_block(x[a:b, h:h+24], x[a:, h:h+24], int(parameter)) for h in range(0, x.shape[1], 24))
        result[a:b, a:] = np.sqrt(cost)
        result[a:, a:b] = np.sqrt(cost).T
    return result


def fuzzy(x, k, m, seed):
    centers, _ = kmeans_plusplus(x, k, random_state=seed)
    previous = np.zeros((len(x), k))
    for step in range(1, 501):
        d2 = cdist(x, centers, "sqeuclidean")
        u = softmax(-np.log(np.maximum(d2, 1e-300))/(m-1), axis=1)
        w = u**m
        centers = (w.T @ x)/w.sum(axis=0)[:, None]
        delta = np.abs(u-previous).max()
        if delta < 1e-6:
            break
        previous = u
    d2 = cdist(x, centers, "sqeuclidean")
    objective = (w*d2).sum()
    gap = pdist(centers, metric="sqeuclidean").min()
    collapsed = gap < 1e-10*np.var(x, axis=0).sum()
    details = dict(iterations=step, converged=delta < 1e-6, fpc=(u*u).sum(axis=1).mean(),
                   xb=np.nan if collapsed else objective/(len(x)*gap), center_collapse=collapsed,
                   entropy=-xlogy(u, u).sum(axis=1).mean()/np.log(k),
                   max_u_p10=np.quantile(u.max(axis=1), .1), max_u_median=np.median(u.max(axis=1)),
                   max_u_p90=np.quantile(u.max(axis=1), .9), above_70=np.mean(u.max(axis=1) >= .7),
                   below_50=np.mean(u.max(axis=1) < .5))
    return u, objective, details


def neighbor_graph(x, n):
    nn = NearestNeighbors(n_neighbors=n).fit(x)
    d, idx = nn.kneighbors()  # query omitted excludes each observation itself
    bandwidth = np.maximum(d[:, -1], 1e-12)
    weight = np.exp(-d**2/(bandwidth[:, None]*bandwidth[idx]))
    g = csr_matrix((weight.ravel(), (np.repeat(np.arange(len(x)), n), idx.ravel())),
                   shape=(len(x), len(x)))
    return g.maximum(g.T)


def fit(f, view, spec, seeds=SEEDS):
    start = perf_counter()
    x, restored = representation(f, view, spec.rep)
    d, graph = None, None
    if spec.method == "medoid":
        d = distance_matrix(x, spec.metric, spec.parameter)
    if spec.method == "spectral":
        graph = neighbor_graph(x, int(spec.parameter))
    legacy_use = spec.method == "km" and spec.rep == "use"
    legacy_day = spec.method == "km" and spec.rep == "hellinger" and view != "joint"
    if spec == Spec("hellinger", k=2) and view == "joint" and seeds == SEEDS:
        seeds = BASE_SEEDS
    if legacy_day:
        x = transformed(raw(f, view))
    attempts = []
    for seed in seeds:
        detail = {}
        if spec.method == "fcm":
            u, objective, detail = fuzzy(x, spec.k, spec.parameter, seed)
        else:
            if legacy_day:
                attempt = fit_one(x, spec.k, seed)
                lab, objective = attempt["labels"], attempt["objective"]
            elif spec.method == "km":
                model = KMeans(n_clusters=spec.k, n_init=4 if legacy_use else 1, random_state=seed, max_iter=500,
                               tol=1e-6 if legacy_use else 1e-8).fit(x)
                lab, objective = model.labels_, model.inertia_
            elif spec.method == "medoid":
                lab, idx = alternate_medoids(d, spec.k, seed)
                objective = d[np.arange(len(x)), idx[lab]].sum()
            elif spec.method == "kshape":
                lab, objective, detail["iterations"] = shape_fit(x, spec.k, seed)
            elif spec.method == "spectral":
                lab = SpectralClustering(n_clusters=spec.k, affinity="precomputed", n_init=4,
                                         random_state=seed).fit_predict(graph)
                # Multiway normalized cut; select the lowest across starts.
                objective = sum(graph[lab == j][:, lab != j].sum()/graph[lab == j].sum() for j in np.unique(lab))
                detail["graph_components"] = connected_components(graph, directed=False)[0]
            else:
                raise ValueError(spec.method)
            u = np.eye(spec.k)[lab]
        attempts.append((u, objective, detail))
    u, objective, detail = min(attempts, key=lambda t: (not t[2].get("converged", True), t[1]))
    if legacy_use:
        u, objective, detail = attempts[0]  # PR #6 used seed 7 with four internal starts
    aris = [adjusted_rand_score(a[0].argmax(axis=1), b[0].argmax(axis=1)) for a, b in combinations(attempts, 2)]
    return u, x, d, restored, dict(**detail, objective=objective, fit_seconds=perf_counter()-start,
                                   seed_ari=np.median(aris) if aris else np.nan)
