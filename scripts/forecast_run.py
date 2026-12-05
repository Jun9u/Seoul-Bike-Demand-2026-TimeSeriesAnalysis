"""Run day-ahead forecasts for one evaluation phase and save one file per station (parallel, resumable).

validation: every candidate setting, estimated on the 56 days before 2025-01-01.
test: settings fixed from validation (--selection), re-estimated on the 56 days before 2025-07-01.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from eda_panel import ROOT
from forecast_models import (ARIMA_ORDERS, HORIZON, HW_PERIODS, SARIMA_ORDERS, baselines, causal_fill,
                             holt_winters, name, sarimax)

LOCAL = ROOT / "data/processed/forecasting"
OUT = ROOT / "results/metrics/forecasting"
START = pd.Timestamp("2023-07-01")
PHASES = {"validation": ("2025-01-01", 181), "test": ("2025-07-01", 365)}
CANDIDATES = ([f"hw{m}" for m in HW_PERIODS] + [name(o) for o in ARIMA_ORDERS]
              + [name(o, s) for o, s in SARIMA_ORDERS])


def parse(model):
    if model.startswith("hw"):
        return "hw", int(model[2:])
    parts = model.split("_")
    order = tuple(int(c) for c in parts[1])
    if parts[0] == "arima":
        return "arima", (order, (0, 0, 0, 0))
    return "sarima", (order, tuple(int(c) for c in parts[2]) + (int(parts[3]),))


def run_station(sid, y, phase, models):
    start = int((pd.Timestamp(PHASES[phase][0]) - START) / pd.Timedelta(hours=1))
    origins = start + 24 * np.arange(PHASES[phase][1])
    x = causal_fill(y)
    preds = baselines(x, origins)
    rows = []
    for model in models:
        kind, spec = parse(model)
        try:
            if kind == "hw":
                pred, info = holt_winters(x, start, origins, spec)
            else:
                pred, info = sarimax(x, start, origins, *spec)
        except Exception as err:  # Record the failure; evaluation counts it instead of dropping the station.
            pred = np.full((len(origins), HORIZON), np.nan)
            info = dict(model=model, converged=False, error=f"{type(err).__name__}: {err}")
        preds[model] = pred
        rows.append(info)
    dest = LOCAL / phase
    np.savez_compressed(dest / f"{sid}.npz", origins=origins, **{k: v.astype("float32") for k, v in preds.items()})
    pd.DataFrame(rows).assign(station_id=sid, phase=phase).to_csv(dest / f"{sid}.csv", index=False)
    return sid, sum(r.get("seconds", 0) for r in rows)


def stations(which):
    sample = pd.read_csv(OUT / "sample.csv", dtype={"station_id": str})
    if which == "pilot":
        return sample.station_id[sample.pilot].tolist()
    if which == "sample":
        return sample.station_id[sample.in_sample].tolist()
    return sample.station_id.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=list(PHASES), default="validation")
    p.add_argument("--stations", choices=["pilot", "sample", "panel"], default="pilot")
    p.add_argument("--selection", help="test: CSV of station_id, model to estimate (from forecast_eval.py)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--force", action="store_true", help="재실행 시 기존 대여소 파일 덮어쓰기")
    a = p.parse_args()
    ids = stations(a.stations)
    if a.phase == "test":
        chosen = pd.read_csv(a.selection, dtype={"station_id": str})
        todo = {s: sorted(set(g.model) - {"naive", "snaive24", "snaive168"})
                for s, g in chosen.groupby("station_id") if s in ids}
    else:
        todo = {s: CANDIDATES for s in ids}
    dest = LOCAL / a.phase
    dest.mkdir(parents=True, exist_ok=True)
    if not a.force:
        todo = {s: m for s, m in todo.items() if not (dest / f"{s}.npz").exists()}
    panel = pd.read_parquet(LOCAL / "panel.parquet", columns=["station_id", "y"])
    series = {s: g.y.to_numpy(dtype=float) for s, g in panel.groupby("station_id", observed=True) if s in todo}
    print(f"{a.phase}: {len(todo)} stations, {a.jobs} workers", flush=True)
    tic = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        jobs = {pool.submit(run_station, s, series[s], a.phase, m): s for s, m in todo.items()}
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                sid, busy = f.result()
                print(f"[{i}/{len(jobs)}] {sid} {busy:.0f}s model time, {time.perf_counter() - tic:.0f}s elapsed",
                      flush=True)
            except Exception:
                print(f"[{i}/{len(jobs)}] {jobs[f]} FAILED\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
