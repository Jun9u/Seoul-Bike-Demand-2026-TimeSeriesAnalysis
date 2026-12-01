"""Diagnostics on regular training calendars, including explicit support at each lag."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from eda_panel import runs

LAGS = (1, 24, 168)


def common_window(frame, cap=84, minimum=42):
    if not frame.index.equals(pd.date_range(frame.index[0].normalize(), periods=len(frame), freq="h")):
        raise ValueError("Diagnostics require regular whole days")
    full = frame.notna().all(axis=1).to_numpy().reshape(-1, 24).all(axis=1)
    starts, stops = runs(full)
    if not len(stops) or max(stops-starts) < minimum:
        raise ValueError("Insufficient common uninterrupted support")
    length = min(cap, max(stops-starts))
    last = stops[stops-starts >= length][-1]
    return frame.iloc[(last-length)*24:last*24]


def lag_pairs(series, lag):
    a, b = series.iloc[:-lag].to_numpy(), series.iloc[lag:].to_numpy()
    valid = np.isfinite(a) & np.isfinite(b)
    return int(valid.sum()), np.corrcoef(a[valid], b[valid])[0, 1]


def stationarity(series):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="adfuller currently returns a plain tuple.*", category=FutureWarning)
        a = adfuller(series, maxlag=24, regression="c", autolag="AIC")
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", InterpolationWarning)
        k = kpss(series, regression="c", nlags="auto")
    bound = ("<=" if k[1] == .01 else ">=") if any(
        issubclass(w.category, InterpolationWarning) for w in messages) else "="
    return dict(adf=a[0], adf_p=a[1], adf_lags=a[2], adf_n=a[3], kpss=k[0],
                kpss_p=k[1], kpss_bound=bound, kpss_lags=k[2])


def diagnose(obs, active):
    window = common_window(active)
    rows, tests, pairs, curves, components = [], [], [], [], []
    for name in window:
        x = window[name].astype(float)
        fit = MSTL(x, periods=(24, 168), stl_kwargs={"robust": True}).fit()
        seas = fit.seasonal.to_numpy()
        if not np.allclose(fit.trend + seas.sum(axis=1) + fit.resid, x):
            raise ValueError("MSTL failed reconstruction")
        components.append(pd.DataFrame({"series": name, "timestamp": x.index, "rentals": x.to_numpy(),
            "trend": fit.trend.to_numpy(), "daily": seas[:, 0], "weekly": seas[:, 1], "residual": fit.resid.to_numpy()}))
        strengths = [max(0., 1-fit.resid.var() / (fit.resid+s).var()) for s in seas.T]
        ac = acf(x, nlags=168, fft=True)
        pc = pacf(x, nlags=168, method="ldbiased")
        for lag in range(169):
            curves.append((name, lag, ac[lag], pc[lag]))
        start, stop = runs(obs[name].notna().to_numpy())
        row = dict(series=name, longest_recorded_run_hours=int(max(stop-start)), start=x.index[0], end=x.index[-1], hours=len(x),
                   assumed_zero_share=obs.loc[x.index, name].isna().mean(),
                   daily_strength=strengths[0], weekly_strength=strengths[1])
        for lag in LAGS:
            row[f"acf_{lag}"], row[f"pacf_{lag}"] = ac[lag], pc[lag]
            cases = {"recorded": obs[name]} if name == "city" else {"observed": obs[name], "active_day": active[name]}
            for policy, series in cases.items():
                n, r = lag_pairs(series, lag)
                pairs.append((name, policy, lag, n, r))
        rows.append(row)
        for form, v in (("level", x), ("difference_24", x.diff(24).iloc[24:])):
            tests.append(dict(series=name, form=form, **stationarity(v)))
    return (pd.DataFrame(rows), pd.DataFrame(tests),
            pd.DataFrame(pairs, columns=["series", "policy", "lag", "pairs", "pearson"]),
            pd.DataFrame(curves, columns=["series", "lag", "acf", "pacf"]), pd.concat(components, ignore_index=True))
