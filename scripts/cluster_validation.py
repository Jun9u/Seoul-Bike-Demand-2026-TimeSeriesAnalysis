"""Sensitivity to evidence policy, period, scale and cohort; primary labels stay fixed."""

from itertools import combinations

import numpy as np
import pandas as pd
from cluster_inputs import (
    BLOCKS,
    OUT,
    POLICIES,
    locations,
    temporal_features,
    train_panel,
    window_profile,
)
from cluster_methods import best_fit, distances, geometry, mapping, pairwise
from eda_features import BINS, normalize
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score, silhouette_samples

# Working experiment after inspecting the training-only k=2..8 grid.
METHOD = "kmeans"
K = 2


def save(name, data):
    pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def compare_labels(a, b, k):
    aligned = mapping(a, b, k)[b]
    return {"n": len(a), "ari": adjusted_rand_score(a, b), "aligned_fraction": (a == aligned).mean()}


def period_checks(times, panels, common, fits, profiles, stats):
    rows, pair_rows, saved, period_profiles = [], [], {}, {}
    for policy in POLICIES:
        raw = panels[policy][common]
        pooled, support = window_profile(raw, times, "2023-07", "2024-12")
        np.testing.assert_allclose(pooled, normalize(profiles[policy].to_numpy()[common]), atol=1e-12)
        np.testing.assert_array_equal(support, stats[policy].min_bin_days.to_numpy()[common])
        period_profiles[policy] = {
            b: window_profile(raw, times, *bounds) for b, bounds in BLOCKS.items()
        }
        for k in sorted({2, 3, K}):
            ref = fits[policy, METHOD, k]
            blocks = {}
            for label, (start, end) in BLOCKS.items():
                p, counts = period_profiles[policy][label]
                ok = counts >= 8
                idx = np.flatnonzero(ok)
                x = geometry(p[ok], METHOD)
                d = pairwise(x, METHOD) if METHOD == "kmedoids" else None
                independent = best_fit(x, d, METHOD, k)[0].labels
                fixed = distances(x, ref.centers, METHOD).argmin(axis=1)
                blocks[label] = pd.DataFrame({"fixed": fixed, "refit": independent}, index=idx)
                if k == K and policy == "active_day":
                    values = np.zeros(len(raw), dtype=int)
                    values[idx] = fixed + 1
                    saved[label] = values
                for kind, labels in (("refit", independent), ("fixed", fixed)):
                    a = ref.labels[ok]
                    rows.append(
                        dict(
                            policy=policy,
                            k=k,
                            block=label,
                            start=start,
                            end=end,
                            comparison=kind,
                            **compare_labels(a, labels, k),
                            fixed_fraction=(a == labels).mean() if kind == "fixed" else np.nan,
                        )
                    )
            for a, b in [("early", "late"), *combinations(["winter", "spring", "summer", "autumn"], 2)]:
                both = blocks[a].join(blocks[b], how="inner", lsuffix="_a", rsuffix="_b")
                for kind in ("fixed", "refit"):
                    x, y = both[kind + "_a"].to_numpy(), both[kind + "_b"].to_numpy()
                    pair_rows.append(
                        dict(
                            policy=policy,
                            k=k,
                            block_a=a,
                            block_b=b,
                            comparison=kind,
                            **compare_labels(x, y, k),
                            fixed_fraction=(x == y).mean() if kind == "fixed" else np.nan,
                        )
                    )
    matched = []
    for block in BLOCKS:
        a, ca = period_profiles["active_day"][block]
        b, cb = period_profiles["observed"][block]
        shared = (ca >= 8) & (cb >= 8)
        labels = []
        for p in (a, b):
            x = geometry(p[shared], METHOD)
            d = pairwise(x, METHOD) if METHOD == "kmedoids" else None
            labels.append(best_fit(x, d, METHOD, K)[0].labels)
        matched.append(dict(block=block, method=METHOD, k=K, **compare_labels(*labels, K)))
    save("window_policy", matched)
    forward = []
    for policy in POLICIES:
        early, n_early = period_profiles[policy]["early"]
        late, n_late = period_profiles[policy]["late"]
        shared = (n_early >= 8) & (n_late >= 8)
        # Fit early centers using only early support; use the common subset for evaluation.
        x = geometry(early[n_early >= 8], METHOD)
        d = pairwise(x, METHOD) if METHOD == "kmedoids" else None
        centers = best_fit(x, d, METHOD, K)[0].centers
        first, second = [
            distances(geometry(p[shared], METHOD), centers, METHOD).argmin(axis=1) for p in (early, late)
        ]
        forward.append(
            dict(
                policy=policy,
                k=K,
                reference_n=len(x),
                **compare_labels(first, second, K),
                fixed_fraction=(first == second).mean(),
            )
        )
    save("early_centers", forward)
    save("windows", rows)
    save("window_pairs", pair_rows)
    return saved


def scale_checks(x, volume, base):
    z = np.log1p(volume)
    z = (z - np.median(z)) / (np.quantile(z, 0.75) - np.quantile(z, 0.25))
    dist_shape = pairwise(x, METHOD)
    shape_median = np.median(dist_shape[np.triu_indices(len(x), 1)])
    volume_median = np.median(pdist(z[:, None], "cityblock"))
    rows = []
    for weight in (0.25, 1.0):
        factor = weight * shape_median / volume_median
        # In TVD's half-L1 geometry the extra coordinate must carry twice the desired weight.
        extra = z * factor * (2 if METHOD == "kmedoids" else 1)
        augmented = np.column_stack([x, extra])
        d = pairwise(augmented, METHOD)
        fit = best_fit(augmented, d, METHOD, K)[0]
        labels = mapping(base, fit.labels, K)[fit.labels]
        silhouette = silhouette_samples(d, labels, metric="precomputed").mean()
        for j in range(K):
            rows.append(
                {
                    "weight": weight,
                    "cluster": j + 1,
                    "n": (labels == j).sum(),
                    "scale_factor": factor,
                    "volume_median": np.median(volume[labels == j]),
                    "silhouette": silhouette,
                    "shape_ari": adjusted_rand_score(base, labels),
                    "retained_fraction": (base == labels).mean(),
                }
            )
    save("scale", rows)


def detailed(stations, stats, profiles, common, fits):
    ids = stations.index
    p = normalize(profiles["active_day"].to_numpy())
    x = geometry(p, METHOD)
    ref = fits["active_day", METHOD, K]
    obsfit = fits["observed", METHOD, K]
    to_ref = distances(x, ref.centers, METHOD)
    lab = to_ref.argmin(axis=1)
    np.testing.assert_array_equal(lab[common], ref.labels)
    full_d = pairwise(x, METHOD)
    full = best_fit(x, full_d, METHOD, K)[0]
    expanded = mapping(ref.labels, full.labels[common], K)[full.labels]
    obs_labels = mapping(ref.labels, obsfit.labels, K)[obsfit.labels]
    obs_x = geometry(normalize(profiles["observed"].to_numpy()[common]), METHOD)
    obs_fixed = distances(obs_x, ref.centers, METHOD).argmin(axis=1)
    assignment = pd.DataFrame(
        {
            "station_id": ids,
            "role": np.where(common, "fit_common", "project_added"),
            "cluster": lab + 1,
            "full_refit_cluster": expanded + 1,
            "policy": "active_day",
            "method": METHOD,
            "k": K,
            "features": "weekday_weekend_48_unit_sum_sqrt",
            "train_start": "2023-07",
            "train_end": "2024-12",
        }
    ).set_index("station_id")
    for name, labels in (("observed_refit_cluster", obs_labels), ("observed_fixed_cluster", obs_fixed)):
        assignment[name] = pd.Series(labels + 1, index=ids[common], dtype="Int64")
    ranked = np.sort(to_ref, axis=1)
    assignment["center_distance"] = ranked[:, 0]
    assignment["relative_margin"] = 1 - ranked[:, 0] / ranked[:, 1]
    assignment["common_silhouette"] = pd.Series(
        silhouette_samples(full_d[np.ix_(common, common)], lab[common], metric="precomputed"),
        index=ids[common],
    )
    checks = []
    for label, a, b in (
        ("policy_refit", ref.labels, obs_labels),
        ("policy_fixed", ref.labels, obs_fixed),
        ("expansion_common", ref.labels, expanded[common]),
        ("expansion_added", lab[~common], expanded[~common]),
        ("expansion_all", lab, expanded),
    ):
        checks.append(
            dict(comparison=label, **compare_labels(a, b, K), same_label_fraction=(a == b).mean())
        )
    save("comparisons", checks)
    moves = pd.crosstab(ref.labels + 1, obs_labels + 1).rename_axis(
        index="active_cluster", columns="observed_cluster"
    )
    save("policy_moves", moves.stack().rename("stations").reset_index())
    scale_checks(x[common], stations.rentals_per_calendar_day.to_numpy()[common], ref.labels)
    times, panels = train_panel(ids)
    windows = period_checks(times, panels, common, fits, profiles, stats)
    for block in ("early", "late"):
        assignment[f"{block}_fixed_cluster"] = pd.Series(
            windows[block], index=ids[common], dtype="Int64"
        ).replace(0, pd.NA)
    assignment.index.name = "station_id"
    save("assignments", assignment.reset_index())
    season = temporal_features(panels["active_day"], times).set_axis(ids)
    aux = (
        stations[["rentals", "rentals_per_calendar_day", "hour_coverage", "name", "district"]]
        .join(locations(ids))
        .join(season)
    )
    aux["cv"] = stats["active_day"].cv
    aux["weekend_ratio"] = p[:, 24:].sum(axis=1) / p[:, :24].sum(axis=1)
    aux["am_share"] = p[:, 7:10].sum(axis=1) / p[:, :24].sum(axis=1)
    aux["pm_share"] = p[:, 17:20].sum(axis=1) / p[:, :24].sum(axis=1)
    aux["distance"] = assignment.center_distance
    aux["margin"] = assignment.relative_margin
    summaries, curves, reps = [], [], []
    numeric = [
        "rentals",
        "rentals_per_calendar_day",
        "hour_coverage",
        "cv",
        "weekend_ratio",
        "am_share",
        "pm_share",
        "hour_r2",
        "week_increment_r2",
        "lag24",
        "lag168",
        "distance",
        "margin",
    ]
    for group, subset in (("common", common), ("added", ~common)):
        for j in range(K):
            mask = subset & (lab == j)
            data = aux[mask]
            for key in numeric:
                q = data[key].quantile([0.1, 0.5, 0.9])
                summaries.append(
                    {
                        "cohort": group,
                        "cluster": j + 1,
                        "n": len(data),
                        "feature": key,
                        "mean": data[key].mean(),
                        "p10": q.iloc[0],
                        "median": q.iloc[1],
                        "p90": q.iloc[2],
                    }
                )
            if group != "common":
                continue
            nearest = data.distance.idxmin()
            rep = data.loc[nearest]
            reps.append(
                dict(
                    cluster=j + 1,
                    station_id=nearest,
                    **rep[["name", "district", "lat", "lon", "distance"]].to_dict(),
                )
            )
            raw = profiles["active_day"].to_numpy()[mask]
            for b, bin_name in enumerate(BINS):
                values = p[mask, b]
                curves.append(
                    {
                        "cluster": j + 1,
                        "bin": bin_name,
                        "n": len(data),
                        "mean_share": values.mean(),
                        "p10_share": np.quantile(values, 0.1),
                        "p90_share": np.quantile(values, 0.9),
                        "mean_rentals": raw[:, b].mean(),
                        "representative_share": p[ids.get_loc(nearest), b],
                    }
                )
    save("characteristics", summaries)
    save("profiles", curves)
    save("representatives", reps)
    save(
        "centers",
        pd.DataFrame(
            ref.centers, index=pd.Index(range(1, K + 1), name="cluster"), columns=BINS
        ).reset_index(),
    )
    from cluster_figures import draw

    draw(x[common], lab[common], aux[common], pd.DataFrame(curves), moves)
