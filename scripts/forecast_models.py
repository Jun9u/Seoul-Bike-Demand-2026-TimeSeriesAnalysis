"""Day-ahead forecasts from midnight origins: baselines, Holt-Winters, ARIMA and SARIMA.

Every model reads the same causally filled input and parameters stay fixed after estimation on a
fit window. Forecasts for all origins come from one forward pass, so no origin sees later values.
"""
import time
import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

HORIZON = 24
FIT_DAYS = 56
ARIMA_ORDERS = [(p, 0, q) for p in range(4) for q in range(4)]
SARIMA_ORDERS = [
    ((1, 0, 0), (0, 1, 1, 24)), ((2, 0, 0), (0, 1, 1, 24)), ((1, 0, 1), (0, 1, 1, 24)),
    ((2, 0, 1), (0, 1, 1, 24)), ((1, 0, 0), (1, 1, 1, 24)), ((2, 0, 1), (1, 1, 1, 24)),
]
HW_PERIODS = (24, 168)
LB_LAGS = (24, 48, 168)


def causal_fill(y):
    """Replace a missing input with the filled value one week (else one day) earlier, else 0."""
    x = np.asarray(y, dtype=float).copy()
    for t in np.flatnonzero(~np.isfinite(x)):
        x[t] = x[t - 168] if t >= 168 else x[t - 24] if t >= 24 else 0.0
    return x


def baselines(x, origins):
    """Naive repeats the last hour; seasonal naive repeats the hour 24 or 168 hours earlier."""
    k = np.arange(HORIZON)
    return {
        "naive": np.repeat(x[origins - 1][:, None], HORIZON, axis=1),
        "snaive24": x[origins[:, None] - 24 + k],
        "snaive168": x[origins[:, None] - 168 + k],
    }


def name(order, seasonal=None):
    p, d, q = order
    if seasonal is None or seasonal[3] == 0:
        return f"arima_{p}{d}{q}"
    P, D, Q, m = seasonal
    return f"sarima_{p}{d}{q}_{P}{D}{Q}_{m}"


def hw_filter(x, alpha, gamma, level, seasons):
    """Additive Holt-Winters without trend. Returns pre-observation levels and seasonal states."""
    m, n = len(seasons), len(x)
    lvl = np.empty(n + 1)
    s = np.empty(n + m)
    lvl[0], s[:m] = level, seasons
    for t in range(n):
        lvl[t + 1] = alpha * (x[t] - s[t]) + (1 - alpha) * lvl[t]
        s[t + m] = gamma * (x[t] - lvl[t]) + (1 - gamma) * s[t]
    return lvl, s


def holt_winters(x, start, origins, m):
    """Fit on x[start - FIT_DAYS*24 : start], then run the recursion forward with fixed parameters."""
    begin = start - FIT_DAYS * 24
    tic = time.perf_counter()
    fit = ExponentialSmoothing(x[begin:start], seasonal="add", seasonal_periods=m,
                               initialization_method="heuristic").fit()
    a, g = fit.params["smoothing_level"], fit.params["smoothing_seasonal"]
    lvl, s = hw_filter(x[begin:origins.max()], a, g, fit.params["initial_level"],
                       fit.params["initial_seasons"])
    rel = origins - begin
    pred = lvl[rel][:, None] + s[rel[:, None] + np.arange(HORIZON)]
    resid = x[begin:start] - fit.fittedvalues
    info = dict(model=f"hw{m}", alpha=a, gamma=g, aicc=fit.aicc, converged=True,
                seconds=time.perf_counter() - tic, **ljung_box(resid[2 * m:]))
    return pred, info


def ljung_box(resid):
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(resid, lags=list(LB_LAGS))
    return {f"lb_p{k}": p for k, p in zip(LB_LAGS, lb.lb_pvalue)}


def state_space_forecasts(result, origins):
    """h-step means from each origin's one-step-ahead predicted state, propagated without new data."""
    ssm = result.model.ssm
    z = np.asarray(ssm["design"])[0]
    d = np.asarray(ssm["obs_intercept"])[0]
    tr = np.asarray(ssm["transition"])
    c = np.asarray(ssm["state_intercept"])
    c = c[:, 0] if c.ndim == 2 else c
    a = result.filter_results.predicted_state[:, origins]
    out = np.empty((len(origins), HORIZON))
    for h in range(HORIZON):
        out[:, h] = z @ a + d
        a = tr @ a + c[:, None]
    return out


def sarimax(x, start, origins, order, seasonal=(0, 0, 0, 0)):
    """Estimate on the fit window, then filter the window plus forecast period with fixed parameters."""
    begin = start - FIT_DAYS * 24
    trend = "c" if seasonal[1] == 0 and order[1] == 0 else "n"
    spec = dict(order=order, seasonal_order=seasonal, trend=trend)
    tic = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        fit = SARIMAX(x[begin:start], **spec).fit(disp=False)
        run = SARIMAX(x[begin:origins.max()], **spec).filter(fit.params)
    pred = state_space_forecasts(run, origins - begin)
    var = fit.get_forecast(HORIZON).var_pred_mean
    lb = fit.test_serial_correlation("ljungbox", lags=max(LB_LAGS))[0, 1]
    info = dict(model=name(order, seasonal), aicc=fit.aicc, converged=bool(fit.mle_retvals.get("converged", True)),
                sigma2=float(np.asarray(fit.params)[-1]), seconds=time.perf_counter() - tic,
                **{f"lb_p{k}": lb[k - 1] for k in LB_LAGS}, **{f"var_h{h + 1}": v for h, v in enumerate(var)})
    return pred, info
