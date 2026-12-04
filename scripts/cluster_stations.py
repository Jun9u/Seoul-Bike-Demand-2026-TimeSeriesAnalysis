"""Q2 comparison grid, followed by validation of the specified working solution."""

import argparse
from time import perf_counter

import pandas as pd
from cluster_inputs import OUT, POLICIES, load_inputs
from cluster_methods import (
    KS,
    METHODS,
    best_fit,
    canonical,
    geometry,
    pairwise,
    score_fit,
)
from eda_features import normalize
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def grid():
    stations, stats, profiles, common = load_inputs()
    rows, groups, fits = [], [], {}
    for policy in POLICIES:
        p = normalize(profiles[policy].to_numpy()[common])
        tv = None
        for method in METHODS:
            start = perf_counter()
            x = geometry(p, method)
            d = pairwise(x, method)
            prep_seconds = perf_counter() - start
            if method == "kmedoids":
                tv = d
            for k in KS:
                fit, worst, typical, seconds = best_fit(x, d, method, k)
                fit = canonical(fit, p)
                measures, details = score_fit(p, d, tv, fit, method)
                key = {"policy": policy, "method": method, "k": k}
                rows.append(
                    dict(
                        **key,
                        **measures,
                        n=len(x),
                        best_seed=fit.seed,
                        objective=fit.objective,
                        seed_ari_min=worst,
                        seed_ari_median=typical,
                        fit_seconds_6_starts=seconds,
                        distance_seconds=prep_seconds,
                    )
                )
                groups.extend([{**key, **detail} for detail in details])
                fits[policy, method, k] = fit
    for r in rows:
        first, second = [fits[p, r["method"], r["k"]].labels for p in POLICIES]
        r["policy_ari"] = adjusted_rand_score(first, second)
        r["method_ari"] = adjusted_rand_score(*[fits[r["policy"], m, r["k"]].labels for m in METHODS])
    save("grid", pd.DataFrame(rows))
    save("grid_groups", pd.DataFrame(groups))
    return stations, stats, profiles, common, fits


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        inputs = grid()
        if not args.grid_only:
            from cluster_validation import detailed

            detailed(*inputs)


if __name__ == "__main__":
    run()
