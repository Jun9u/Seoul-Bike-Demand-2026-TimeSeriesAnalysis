"""Refit the fixed test-phase SARIMA on its 56-day window to report coefficients and residual ACF for the deck."""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from forecast_models import FIT_DAYS, causal_fill
from forecast_run import LOCAL, OUT, PHASES, START, stations

ORDER, SEASONAL = (1, 0, 0), (1, 1, 1, 24)
STATION = "1011"


def fit(item):
    sid, y = item
    start = int((pd.Timestamp(PHASES["test"][0]) - START) / pd.Timedelta(hours=1))
    x = causal_fill(y)[start - FIT_DAYS * 24:start]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        res = SARIMAX(x, order=ORDER, seasonal_order=SEASONAL, trend="n").fit(disp=False)
    p = dict(zip(res.model.param_names, np.asarray(res.params)))
    row = dict(station_id=sid, phi1=p["ar.L1"], Phi1=p["ar.S.L24"], Theta1=p["ma.S.L24"], sigma2=p["sigma2"],
               phi1_se=res.bse[0], Phi1_se=res.bse[1], Theta1_se=res.bse[2])
    resid = np.asarray(res.resid)[25:] if sid == STATION else None  # drop the seasonal-difference start-up
    return row, resid


def main():
    ids = stations("sample")
    panel = pd.read_parquet(LOCAL / "panel.parquet", columns=["station_id", "y"])
    series = {s: g.y.to_numpy(dtype=float) for s, g in panel.groupby("station_id", observed=True) if s in ids}
    with ProcessPoolExecutor(7) as pool:
        out = list(pool.map(fit, series.items()))
    table = pd.DataFrame([r for r, _ in out])
    table.to_csv(OUT / "test_coefficients.csv", index=False)
    resid = next(r for r, z in out if z is not None and r["station_id"] == STATION)
    np.save(LOCAL / f"resid_{STATION}.npy", next(z for _, z in out if z is not None))
    print(len(table), "stations")
    print(table[["phi1", "Phi1", "Theta1"]].describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())
    print("Theta1 <= -0.99:", round((table.Theta1 <= -0.99).mean(), 3))
    print(STATION, {k: round(v, 3) for k, v in resid.items() if k != "station_id"})


if __name__ == "__main__":
    main()
