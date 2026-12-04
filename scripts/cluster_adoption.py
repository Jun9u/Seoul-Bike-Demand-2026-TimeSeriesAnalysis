"""Compare fixed historical and holiday-aware station groups on future profiles."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from adoption_profiles import DESIGNS, OUT, POLICIES, PRIOR, ROOT, inputs
from cluster_methods import best_fit, canonical


def fitted(p):
    fit = best_fit(np.sqrt(p), None, "kmeans", 2)[0]
    return canonical(fit, p).labels + 1


def common(data, minimum):
    return np.logical_and.reduce([(n >= minimum) & np.isfinite(p).all(axis=1) for p, n in data.values()])


def prototype(p):
    # Fréchet mean for squared Hellinger loss on the probability simplex.
    v = np.sqrt(p).mean(axis=0)
    return v**2 / (v @ v)


def losses(truth, prediction):
    return (
        0.5 * np.sum((np.sqrt(truth) - np.sqrt(prediction)) ** 2, axis=1),
        0.5 * np.sum(np.abs(truth - prediction), axis=1),
    )


def predictions(train, labels, keep):
    preds = {"pooled": np.broadcast_to(prototype(train), (keep.sum(), 48)), "own": train[keep]}
    for design, y in labels.items():
        centers = np.stack([prototype(train[y == group]) for group in (1, 2)])
        preds[design] = centers[y[keep] - 1]
    return preds


def paired_interval(deltas):
    # Reuse identical station draws for related contrasts within each evaluation window.
    rng = np.random.default_rng(2026)
    means = np.concatenate(
        [deltas[rng.integers(len(deltas), size=(100, len(deltas)))].mean(axis=1) for _ in range(20)]
    )
    return np.quantile(means, [0.025, 0.975])


def write(frame, name):
    frame.to_csv(OUT / name, index=False, float_format="%.12g")


def run(root, cache):
    archive, train, windows = inputs(root, cache)
    assert common(train, 8).all()  # Preserves the intended training cohort and archived labels.
    sizes, stability, scores, contrasts, station_errors = [], [], [], [], []
    assignments = pd.DataFrame(index=archive.index)
    # Compare quarters on identical stations as well as each available sample.
    evaluation = {}
    for name, data in windows.items():
        minimum = 4 if name == "2025H1" else 2
        keep = common(data, minimum)
        evaluation[name] = data, minimum, keep
        assignments[f"eligible_{name}"] = keep
    both = evaluation["2025Q1"][2] & evaluation["2025Q2"][2]
    for name in ("2025Q1", "2025Q2"):
        evaluation[name + "_matched"] = windows[name], 2, both
    baseline_metrics = (
        pd.read_csv(PRIOR / "cluster_metrics.csv").query("space=='A48' and k==2").set_index("policy")
    )
    for policy in POLICIES:
        labels = {
            DESIGNS[0]: archive[policy].to_numpy(),
            DESIGNS[1]: fitted(train[policy, DESIGNS[1]][0]),
        }
        for design, y in labels.items():
            p = train[policy, design][0]
            s = silhouette_score(np.sqrt(p), y)
            if design == DESIGNS[0]:
                np.testing.assert_allclose(s, baseline_metrics.loc[policy, "silhouette"], atol=1e-9)
            assignments[f"{policy}_{design}"] = y
            for j in (1, 2):
                group = p[y == j].mean(axis=0)
                sizes.append(
                    dict(
                        policy=policy,
                        design=design,
                        cluster=j,
                        n=(y == j).sum(),
                        first_peak=group[:24].argmax(),
                        second_peak=group[24:].argmax(),
                        silhouette=s,
                        ari_vs_existing=adjusted_rand_score(labels[DESIGNS[0]], y),
                    )
                )
        for window, (future, minimum, keep) in evaluation.items():
            for design, y in labels.items():
                p = train[policy, design][0]
                target = future[policy, design][0][keep]
                comparison = fitted(target)
                centers = np.stack([np.sqrt(p[y == j]).mean(axis=0) for j in (1, 2)])
                projected = ((np.sqrt(target)[:, None, :] - centers) ** 2).sum(axis=2).argmin(axis=1) + 1
                stability.append(
                    dict(
                        policy=policy,
                        design=design,
                        window=window,
                        eligible=keep.sum(),
                        excluded=(~keep).sum(),
                        min_per_bin=minimum,
                        ari_refit=adjusted_rand_score(y[keep], comparison),
                        ari_fixed=adjusted_rand_score(y[keep], projected),
                        retained_fixed=np.mean(projected == y[keep]),
                    )
                )
            # Observed targets are shared by both policies. Isolated-zero targets are a secondary check.
            for outcome in dict.fromkeys(("observed", policy)):
                for calendar in DESIGNS:
                    truth = future[outcome, calendar][0][keep]
                    group_losses = {}
                    for method, pred in predictions(train[outcome, calendar][0], labels, keep).items():
                        h, tv = losses(truth, pred)
                        group_losses[method] = h
                        scores.append(
                            dict(
                                window=window,
                                policy=policy,
                                outcome=outcome,
                                calendar=calendar,
                                method=method,
                                n=len(h),
                                mean_h2=h.mean(),
                                mean_tvd=tv.mean(),
                            )
                        )
                    for a, b in (
                        ("pooled", DESIGNS[0]),
                        ("pooled", DESIGNS[1]),
                        (DESIGNS[0], DESIGNS[1]),
                        (DESIGNS[1], "own"),
                        ("pooled", "own"),
                    ):
                        delta = group_losses[a] - group_losses[b]
                        lo, hi = paired_interval(delta)
                        contrasts.append(
                            dict(
                                window=window,
                                policy=policy,
                                outcome=outcome,
                                calendar=calendar,
                                reference=a,
                                candidate=b,
                                n=len(delta),
                                delta_h2=delta.mean(),
                                ci_low=lo,
                                ci_high=hi,
                                relative_gain=delta.mean() / group_losses[a].mean(),
                                station_win=(delta > 0).mean(),
                            )
                        )
                    if calendar == DESIGNS[1] and outcome == "observed":
                        station_errors.append(
                            pd.DataFrame(
                                {
                                    "station_id": archive.index[keep],
                                    "window": window,
                                    "policy": policy,
                                    **group_losses,
                                }
                            )
                        )
    OUT.mkdir(parents=True, exist_ok=True)
    write(assignments.reset_index(), "assignments.csv")
    for name, rows in (
        ("training", sizes),
        ("stability", stability),
        ("validation", scores),
        ("contrasts", contrasts),
    ):
        write(pd.DataFrame(rows), name + ".csv")
    pd.concat(station_errors).to_csv(
        OUT / "station_losses.csv.gz",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT, help="PR #5 packaged data checkout")
    parser.add_argument("--pr8-cache", type=Path, help="Optional verified PR #8 full profile cache")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data_root, args.pr8_cache)
    from adoption_figure import render

    render()
