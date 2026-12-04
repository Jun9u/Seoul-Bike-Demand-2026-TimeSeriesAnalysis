"""Missing-policy sensitivity, with independent reproduction stages and isolated outputs."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from missing_features import describe, masking, seasonality, window_features
from missing_policies import OUT, POLICIES, ROOT, checked_inputs, classify, missing_structure

CACHE = ROOT / "data/processed/missing_sensitivity"
WINDOWS = ("full", "early", "late")


def prepare(root):
    ids, dates, raw = checked_inputs(root)
    flags = classify(raw)
    station = missing_structure(ids, dates, raw, flags)
    chosen = []
    for _, g in station.groupby("quartile"):
        chosen.append((g.rentals - g.rentals.median()).abs().idxmin())
    quality, full, mstls = {}, {}, []
    for policy in POLICIES:
        print("features", policy, flush=True)
        for win in WINDOWS:
            use = {
                "full": slice(None),
                "early": slice(None, dates.get_loc("2024-04-01")),
                "late": slice(dates.get_loc("2024-04-01"), None),
            }[win]
            f, s, b = window_features(
                raw[:, use], flags[:, use], dates[use], policy, 8 if win == "full" else 4
            )
            np.savez_compressed(CACHE / f"{policy}_{win}.npz", **f)
            if win == "full":
                full[policy] = f
                quality[policy] = s
                mstls.extend(seasonality(b, ids, chosen, policy))
    describe(ids, dates, full, quality, mstls)
    print("masked observations", flush=True)
    masking(raw, dates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT, help="PR #5 packaged-data checkout")
    parser.add_argument("--stage", choices=["prepare", "clusters", "check", "all"], default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage in ("prepare", "all"):
            prepare(args.data_root)
        if args.stage in ("clusters", "all"):
            from missing_clusters import cluster

            cluster(CACHE)
            from missing_figures import render

            render()
        if args.stage in ("check", "all"):
            from check_missing import verify

            verify(args.data_root)


if __name__ == "__main__":
    main()
