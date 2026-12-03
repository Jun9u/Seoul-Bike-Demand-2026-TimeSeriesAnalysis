"""Intrinsic separation, reconstruction of peaks and matched-ID stability of selected fits."""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import xlogy
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from validity_inputs import ROOT, VIEWS, eligible, frame, raw, result_writer, save
from validity_methods import SEEDS, configurations, fit
from validity_shape import sbd_matrix


def specs(view, stage):
    def category(s):
        if s.method == "kshape":
            return "shift"
        return "extra" if s.method == "spectral" or s.metric == "dtw" else "core"
    return [s for s in configurations(view) if category(s) == stage]


def selection(f, view, spec, n):
    mask = eligible(f, view, n)
    if spec.rep == "use":
        mask &= f.q_min168.ge(4) & f.filter(regex="^C_").notna().all(axis=1)
    return mask


def agreement(a, b):
    # Same stations; align membership columns by least total absolute difference.
    _, perm = linear_sum_assignment(cdist(a.T, b.T, metric="cityblock"))
    diff = .5*np.abs(a-b[:, perm]).sum(axis=1)
    return dict(ari=adjusted_rand_score(a.argmax(axis=1), b.argmax(axis=1)), membership_tv_mean=diff.mean(),
                membership_tv_p90=np.quantile(diff, .9), aligned_agreement=(a.argmax(1) == b[:, perm].argmax(1)).mean())


def membership_table(u, ids, **keys):
    f = pd.DataFrame(u, columns=[f"u{j+1}" for j in range(u.shape[1])], index=ids)
    return f.assign(**keys, cluster=u.argmax(axis=1)+1, max_u=u.max(axis=1),
                    entropy=-xlogy(u, u).sum(axis=1)/np.log(u.shape[1])).reset_index()


def peak_audit(p, restored):
    if restored is None:
        return {}
    p, z = [a.reshape(len(a), -1, 24) for a in (p, restored)]
    diff = np.abs(p.argmax(axis=2)-z.argmax(axis=2))
    err = np.minimum(diff, 24-diff)
    return dict(peak_shift_within1=np.mean(err <= 1), peak_shift_p90=np.quantile(err, .9),
                median_peak_height_ratio=np.median(z.max(axis=2)/p.max(axis=2)),
                reconstruction_tvd=(.5*np.abs(z-p).sum(axis=(1, 2))).mean())


def references():
    p = ROOT / "results/metrics"
    a = pd.read_csv(p/"clustering/grid.csv").query("k in [2,3,6]").assign(source="PR4", view="joint", rep="48")
    b = pd.read_csv(p/"extended_clustering/grid.csv").query(
        "bundle in ['A48','C_use'] and (parameter in [2,3,6] or method == 'hdbscan')").rename(
        columns={"bundle":"rep","groups":"k"}).assign(source="PR6", policy="active_day", view="joint")
    c = pd.read_csv(p/"daytype_clustering/grid.csv").query("k in [2,3,6]").rename(columns={"day":"view"}).assign(
        source="PR7", policy="active_day", rep="24", method="kmeans")
    ref = pd.concat([a, b, c], ignore_index=True)
    ref["coverage"] = ref["coverage"].fillna(1)
    save("published_references.csv", ref[["source","n","policy","view","rep","method","parameter","k",
                                         "coverage","silhouette","ch","db","policy_ari"]])


def run(stage, alternative="observed"):
    policy = "active_day"
    write = result_writer(alternative)
    full, other, early, late = [frame(p, phase) for p, phase in
                                ((policy,"full"),(alternative,"full"),(policy,"early"),(policy,"late"))]
    rows, checks, profiles, memberships, assignments = [], [], [], [], {}
    for view in VIEWS:
        if not specs(view, stage):
            continue
        for s in specs(view, stage):
            key = dict(view=view, setting=s.key)
            f = full.loc[selection(full, view, s, 8)]
            u, x, d, restored, detail = fit(f, view, s)
            labels = u.argmax(axis=1)
            assignments[view+"/"+s.key] = pd.Series(labels+1, index=f.index)
            p = raw(f, view)
            n_groups = np.unique(labels).size
            row = dict(**key, rep=s.rep, method=s.method, metric=s.metric, parameter=s.parameter,
                       k=s.k, n=len(f), actual_k=n_groups, min_size=np.bincount(labels, minlength=s.k).min(),
                       **detail, **peak_audit(p, restored))
            if 1 < n_groups < len(f):
                native = squareform(pdist(x)) if d is None else d
                if s.method == "kshape":
                    native = sbd_matrix(x)
                row.update(silhouette=silhouette_score(native, labels, metric="precomputed"),
                           raw_tvd_sil=silhouette_score(p, labels, metric="manhattan"),
                           raw_ch=calinski_harabasz_score(p,labels), raw_db=davies_bouldin_score(p,labels))
                if s.metric == "euclidean":
                    row.update(native_ch=calinski_harabasz_score(x, labels), native_db=davies_bouldin_score(x,labels))
            rows.append(row)
            for j in np.unique(labels):
                take = labels == j
                group = p[take]
                mean = group.mean(axis=0)
                rep = f.index[take][cdist(group, mean[None], "cityblock").argmin()]
                lo, hi = np.quantile(group, [.1,.9], axis=0)
                profiles.append(pd.DataFrame(dict(**key, cluster=j+1, n=len(group), representative=rep,
                    coordinate=np.arange(p.shape[1]), mean=mean, p10=lo, p90=hi)))
            if s.method == "fcm":
                memberships.append(membership_table(u, f.index, **key, policy=policy, phase="full"))
            for name, left, right, minimum in (("policy",full,other,8), ("half",early,late,4)):
                shared = f.index[selection(left.loc[f.index], view, s, minimum) &
                                 selection(right.loc[f.index], view, s, minimum)]
                if len(shared) < s.minimum_rows:
                    checks.append(dict(**key, check=name, n=len(shared), reason="insufficient_common_support"))
                    continue
                a = u if name == "policy" and shared.equals(f.index) else fit(left.loc[shared], view, s)[0]
                b = fit(right.loc[shared], view, s)[0]
                comparison = dict(**key, check=name, n=len(shared), **agreement(a,b))
                if name == "policy":
                    for tag, membership, panel in (("left",a,left), ("right",b,right)):
                        labs = membership.argmax(axis=1)
                        if np.unique(labs).size > 1:
                            comparison[tag+"_raw_tvd_sil"] = silhouette_score(raw(panel.loc[shared],view), labs,
                                                                               metric="manhattan")
                        if s.method == "fcm":
                            comparison[tag+"_fpc"] = np.square(membership).sum(axis=1).mean()
                checks.append(comparison)
                if s.method == "fcm":
                    for arr, label in ((a, name+"_left"), (b, name+"_right")):
                        memberships.append(membership_table(arr, shared, **key, policy=alternative if
                            name == "policy" and label.endswith("right") else policy, phase=label))
            for seed in SEEDS:
                pos = np.sort(np.random.default_rng(seed).choice(len(f), int(.8*len(f)), replace=False))
                sampled = fit(f.iloc[pos], view, s)[0]
                checks.append(dict(**key, check="sample", seed=seed, n=len(pos), **agreement(u[pos], sampled)))
            print(view, s.key, flush=True)
    write(f"screen_{stage}.csv", pd.DataFrame(rows))
    write(f"stability_{stage}.csv", pd.DataFrame(checks))
    write(f"profiles_{stage}.csv.gz", pd.concat(profiles))
    write(f"labels_{stage}.csv.gz", pd.DataFrame(assignments).reset_index())
    if memberships:
        write(f"memberships_{stage}.csv.gz", pd.concat(memberships))
    if stage == "core" and alternative == "observed":
        references()


def stages():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["core","extra","shift","all"], default="all")
    parser.add_argument("--alternative", default="observed")
    args = parser.parse_args()
    chosen = ("core","extra","shift") if args.stage == "all" else (args.stage,)
    return [(s,args.alternative) for s in chosen]


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for stage, alternative in stages():
            run(stage, alternative)
