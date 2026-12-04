"""Matched-station clustering under each evidence policy; keep date-type axes independent."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from cluster_methods import best_fit, mapping
from daytype_clustering import fit as fit_day, transformed
from extended_grid import design, fit as fit_extended
from missing_features import C_NAMES
from missing_policies import OUT, POLICIES, ROOT, write

SETTINGS = {"A48": (2,), "C": (2, 3, 6), "weekday": (2, 3), "weekend": (2, 3), "rest": (2, 3)}


def supported(f, space, window):
    limit = 8 if window == "full" else 4
    if space == "C":
        return (f["C_support"] >= 4) & np.isfinite(f["C"]).all(axis=1)
    if space == "A48":
        return np.minimum(f["weekday_original_support"], f["weekend_original_support"]) >= limit
    return f[space + "_support"] >= limit


def coords(f, ref, space, mask, refmask):
    if space == "C":
        base = pd.DataFrame(ref["C"][refmask], columns=C_NAMES)
        new = pd.DataFrame(f["C"][mask], columns=C_NAMES)
        return design(base, "C_use", project=new)[0]
    if space == "A48":
        return np.sqrt(f[space][mask])
    return transformed(f[space][mask])


def fit_labels(x, space, k):
    if space == "C":
        labels = fit_extended(x, "kmeans", k)[0]
    elif space == "A48":
        labels = best_fit(x, None, "kmeans", k)[0].labels
    else:
        labels = fit_day(x, k)["labels"]
    return labels, np.stack([x[labels == j].mean(axis=0) for j in range(k)])


def compare(a, b, k):
    align = mapping(a, b, k)[b]
    return adjusted_rand_score(a, b), align


def cluster(cache):
    prior = pd.read_csv(
        ROOT / "results/metrics/daytype_clustering/assignments.csv", dtype={"station_id": str}
    )
    ids = prior.station_id.to_numpy()
    info = (
        pd.read_csv(OUT / "station_missing.csv", dtype={"station_id": str})
        .set_index("station_id")
        .loc[ids]
    )
    effects = pd.read_csv(OUT / "station_effects.csv.gz", dtype={"station_id": str}).set_index(
        ["policy", "station_id"]
    )
    fs = {
        w: {p: dict(np.load(cache / f"{p}_{w}.npz")) for p in POLICIES}
        for w in ("full", "early", "late")
    }
    grid, pairs, groups, profiles, move, windows, elig, cal = [], [], [], [], [], [], [], []
    exports = []
    full_labels = {}
    for space, ks in SETTINGS.items():
        valid = {
            w: np.logical_and.reduce([supported(f, space, w) for f in ff.values()])
            for w, ff in fs.items()
        }
        main = valid["full"]
        half = main & valid["early"] & valid["late"]
        for w, ff in fs.items():
            take = main if w == "full" else half
            for p, f in ff.items():
                eligible = supported(f, space, w)
                elig.append(
                    dict(
                        space=space,
                        window=w,
                        policy=p,
                        pool=len(ids),
                        own_eligible=eligible.sum(),
                        matched=take.sum(),
                        below_support_or_nonfinite=(~eligible).sum(),
                        excluded_for_matching=(eligible & ~take).sum(),
                    )
                )
        for k in ks:
            bypolicy = {}
            lab_rows = {
                w: pd.DataFrame(
                    {
                        "station_id": ids[main if w == "full" else half],
                        "space": space,
                        "k": k,
                        "window": w,
                    }
                )
                for w in fs
            }
            anchor_x = coords(fs["full"]["active_zero"], fs["full"]["active_zero"], space, main, main)
            ref, _ = fit_labels(anchor_x, space, k)
            historical = {
                "A48": "pr4",
                "C": f"C{k}",
                "weekday": f"weekday_k{k}",
                "weekend": f"weekend_k{k}",
                "rest": f"weekend_k{k}",
            }[space]
            if historical in prior:
                old = prior.loc[main, historical].to_numpy() - 1
                ref = mapping(old, ref, k)[ref]
            for p in POLICIES:
                f = fs["full"][p]
                x = coords(f, fs["full"]["active_zero"], space, main, main)
                lab, centers = fit_labels(x, space, k)
                ari, aligned = compare(ref, lab, k)
                moved = aligned != ref
                bypolicy[p] = aligned
                lab_rows["full"][p] = aligned + 1
                sizes = np.bincount(aligned, minlength=k)
                grid.append(
                    dict(
                        policy=p,
                        space=space,
                        k=k,
                        n=len(x),
                        silhouette=silhouette_score(x, lab),
                        db=davies_bouldin_score(x, lab),
                        ch=calinski_harabasz_score(x, lab),
                        min_n=sizes.min(),
                        silhouette_on_active=silhouette_score(anchor_x, lab),
                        ari_active=ari,
                        moved=moved.sum(),
                        moved_fraction=moved.mean(),
                        ari_archive=adjusted_rand_score(old, lab) if historical in prior else np.nan,
                    )
                )
                effect = effects.loc[p].reindex(ids[main])
                for changed in (False, True):
                    take = moved == changed
                    ss = info[main].iloc[np.flatnonzero(take)]
                    move.append(
                        dict(
                            policy=p,
                            space=space,
                            k=k,
                            moved=changed,
                            n=len(ss),
                            median_rentals=ss.rentals.median(),
                            median_missing=ss.missing_rate.median(),
                            median_fill_fraction=(
                                (effect.n - effect.observed) / (13200 - effect.observed).clip(lower=1)
                            )[take].median(),
                        )
                    )
                shapes = f["A48" if space == "C" else space][main]
                for j in range(k):
                    shares = shapes[aligned == j].mean(axis=0)
                    groups.append(
                        dict(
                            policy=p,
                            space=space,
                            k=k,
                            cluster=j + 1,
                            n=sizes[j],
                            peak=int(shares[:24].argmax()),
                            weekend_peak=int(shares[24:].argmax()) if len(shares) > 24 else np.nan,
                        )
                    )
                    profiles.extend((p, space, k, j + 1, h, v) for h, v in enumerate(shares))
                fixed = []
                independent = []
                for w in ("early", "late"):
                    xx = coords(fs[w][p], fs[w]["active_zero"], space, half, half)
                    other, _ = fit_labels(xx, space, k)
                    independent.append(other)
                    lab_rows[w][p] = mapping(aligned[half[main]], other, k)[other] + 1
                    projected = coords(fs[w][p], fs["full"]["active_zero"], space, half, main)
                    fixed.append(cdist(projected, centers).argmin(axis=1))
                windows.append(
                    dict(
                        policy=p,
                        space=space,
                        k=k,
                        n=half.sum(),
                        refit_ari=adjusted_rand_score(*independent),
                        fixed_ari=adjusted_rand_score(*fixed),
                        fixed_same=np.mean(fixed[0] == fixed[1]),
                    )
                )
            for a, b in combinations(POLICIES, 2):
                ari, al = compare(bypolicy[a], bypolicy[b], k)
                pairs.append(
                    dict(
                        space=space,
                        k=k,
                        left=a,
                        right=b,
                        n=main.sum(),
                        ari=ari,
                        moved_fraction=(al != bypolicy[a]).mean(),
                    )
                )
            if space in ("weekend", "rest"):
                full_labels[space, k] = (main, bypolicy)
            exports.extend(lab_rows.values())
        print("cluster", space, flush=True)
    matched_designs(fs)
    for k in (2, 3):
        a, la = full_labels["weekend", k]
        b, lb = full_labels["rest", k]
        both = a & b
        for p in POLICIES:
            left = la[p][both[a]]
            right = lb[p][both[b]]
            ari, al = compare(left, right, k)
            cal.append(
                dict(
                    policy=p,
                    k=k,
                    n=both.sum(),
                    ari=ari,
                    moved=(left != al).sum(),
                    moved_fraction=(left != al).mean(),
                )
            )
    for name, records in (
        ("cluster_metrics", grid),
        ("policy_pairs", pairs),
        ("cluster_sizes", groups),
        ("migration", move),
        ("period_stability", windows),
        ("eligibility", elig),
        ("holiday_pooling", cal),
    ):
        write(name, records)
    write(
        "cluster_profiles",
        pd.DataFrame(profiles, columns=["policy", "space", "k", "cluster", "bin", "mean_share"]),
    )
    pd.concat(exports).to_csv(
        OUT / "labels.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


def matched_designs(fs):
    """Control cohort selection when contrasting split and integrated feature families."""
    mask = {
        w: np.logical_and.reduce([supported(f, space, w) for f in ff.values() for space in SETTINGS])
        for w, ff in fs.items()
    }
    full = mask["full"]
    half = full & mask["early"] & mask["late"]
    rows = []
    for scope, ks in SETTINGS.items():
        for k in ks:
            reference = None
            for policy in ("active_zero", "observed", "isolated_zero", "dow_mean"):
                x = coords(fs["full"][policy], fs["full"]["active_zero"], scope, full, full)
                lab, _ = fit_labels(x, scope, k)
                if reference is None:
                    reference = lab
                halves = [
                    fit_labels(coords(fs[w][policy], fs[w]["active_zero"], scope, half, half), scope, k)[
                        0
                    ]
                    for w in ("early", "late")
                ]
                rows.append(
                    dict(
                        policy=policy,
                        space=scope,
                        k=k,
                        n=len(x),
                        half_n=half.sum(),
                        silhouette=silhouette_score(x, lab),
                        db=davies_bouldin_score(x, lab),
                        ch=calinski_harabasz_score(x, lab),
                        policy_ari=adjusted_rand_score(reference, lab),
                        half_ari=adjusted_rand_score(*halves),
                        min_n=np.bincount(lab).min(),
                    )
                )
    write("matched_designs", rows)
