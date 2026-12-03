"""Audit observed-outcome station errors independently using grouped positive Parquet rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adoption_profiles import (
    OUT,
    POLICIES,
    DESIGNS,
    ROOT,
    TRAIN,
    VALIDATION,
    VALIDATION_HOLIDAYS,
    HOLIDAYS,
    packaged,
    cohort,
)


def profile_from_rows(read, ids, months):
    # No dense hour panel, imputation, profile cache or clustering code in this calculation.
    pieces = []
    for month in months:
        raw = read(f"data/processed/hourly/{month.strftime('%Y%m')}.parquet")
        raw = raw[raw.station_id.isin(ids)]
        time = raw.timestamp
        rest = (time.dt.weekday >= 5) | time.dt.normalize().isin(HOLIDAYS.union(VALIDATION_HOLIDAYS))
        grouped = raw.groupby([raw.station_id, time.dt.hour + 24 * rest.astype(int)]).rentals.agg(
            ["sum", "count"]
        )
        pieces.append(grouped)
    sums = pd.concat(pieces).groupby(level=[0, 1]).sum()
    rates = (sums["sum"] / sums["count"]).unstack().reindex(index=ids, columns=range(48))
    return rates.div(rates.sum(axis=1), axis=0)


def verify(root):
    assigned = pd.read_csv(OUT / "assignments.csv", dtype={"station_id": str}).set_index(
        "station_id", verify_integrity=True
    )
    prior = cohort().loc[assigned.index]
    assert len(assigned) == len(prior) == 1938
    for p in POLICIES:
        np.testing.assert_array_equal(assigned[p + "_weekday_weekend"], prior[p])
    read = packaged(root)
    training = profile_from_rows(read, assigned.index, TRAIN)
    errors = pd.read_csv(OUT / "station_losses.csv.gz", dtype={"station_id": str})
    assert not errors.duplicated(["window", "policy", "station_id"]).any()
    scores = pd.read_csv(OUT / "validation.csv").query(
        "outcome=='observed' and calendar=='weekday_rest'"
    )
    for window, months in (
        ("2025H1", VALIDATION),
        ("2025Q1", VALIDATION[:3]),
        ("2025Q2", VALIDATION[3:]),
    ):
        truth = profile_from_rows(read, assigned.index, months)
        for policy in POLICIES:
            saved = errors.query("window==@window and policy==@policy").set_index("station_id")
            assert saved.index.equals(assigned.index[assigned["eligible_" + window]])
            target = np.sqrt(truth.loc[saved.index])
            for method in ("pooled", "own", *DESIGNS):
                if method == "own":
                    predicted = np.sqrt(training.loc[saved.index])
                else:
                    labels = (
                        assigned[f"{policy}_{method}"]
                        if method in DESIGNS
                        else pd.Series(1, index=assigned.index)
                    )
                    centers = np.sqrt(training).groupby(labels).mean()
                    centers = centers.div(np.linalg.norm(centers, axis=1), axis=0)
                    predicted = centers.loc[labels.loc[saved.index]].set_axis(saved.index)
                # For two unit square-root probability vectors H^2 = 1 - inner product.
                h2 = 1 - (predicted * target).sum(axis=1, skipna=False)
                np.testing.assert_allclose(h2, saved[method], rtol=1e-8, atol=1e-12)
                row = scores.query("method==@method and window==@window and policy==@policy").iloc[0]
                tv = 0.5 * (predicted**2 - target**2).abs().sum(axis=1)
                np.testing.assert_allclose(
                    [h2.mean(), tv.mean()], [row.mean_h2, row.mean_tvd], rtol=1e-8
                )
    print(
        "Verified archived assignments and individual held-out errors for both policies, four methods and three windows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    verify(parser.parse_args().data_root)
