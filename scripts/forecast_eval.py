"""Score saved day-ahead forecasts on a common target set and fix model settings before the test.

validation: station x candidate scores, then three selection rules per model family
  global  - one setting minimising the mean relative MAE (MAE / seasonal-naive-168 MAE) over all stations
  cluster - the same rule within each of the two clusters (Q4)
  aicc    - each station's own minimum AICc on the fit window (ARIMA and SARIMA only)
test: scores of the fixed roles, breakdowns, residual tests and 95% interval coverage.
"""
import argparse

import numpy as np
import pandas as pd

from forecast_models import HORIZON
from forecast_run import LOCAL, OUT, START
from forecast_run import stations as station_ids

BASE = ("naive", "snaive24", "snaive168")
REF = "snaive168"
FAMILIES = {"hw": "hw", "arima": "arima_", "sarima": "sarima_"}


def load(phase, ids):
    panel = pd.read_parquet(LOCAL / "panel.parquet", columns=["station_id", "y"])
    y = {s: g.y.to_numpy() for s, g in panel.groupby("station_id", observed=True)}
    data = {}
    for s in ids:
        z = np.load(LOCAL / phase / f"{s}.npz")
        origins = z["origins"]
        truth = y[s][origins[:, None] + np.arange(HORIZON)]
        preds = {k: z[k].astype(float) for k in z.files if k != "origins"}
        data[s] = origins, truth, preds
    info = pd.concat([pd.read_csv(LOCAL / phase / f"{s}.csv", dtype={"station_id": str}) for s in ids],
                     ignore_index=True)
    return data, info


def common_mask(truth, preds):
    """Hours with a defined target where every model produced a forecast."""
    mask = np.isfinite(truth)
    for p in preds.values():
        mask &= np.isfinite(p)
    return mask


def scores(data):
    rows = []
    for s, (_, truth, preds) in data.items():
        mask = common_mask(truth, preds)
        for model, p in preds.items():
            e = np.clip(p, 0, None)[mask] - truth[mask]
            rows.append(dict(station_id=s, model=model, n=int(mask.sum()), mae=np.abs(e).mean(),
                             rmse=np.sqrt((e ** 2).mean()), bias=e.mean(),
                             failed=int((np.isfinite(truth) & ~np.isfinite(p)).sum()),
                             negative=int((p[mask] < 0).sum())))
    frame = pd.DataFrame(rows)
    ref = frame[frame.model.eq(REF)].set_index("station_id").mae
    frame["rel_mae"] = frame.mae / frame.station_id.map(ref)
    return frame


def family(model):
    return next((f for f, prefix in FAMILIES.items() if model.startswith(prefix)), None)


def select(score, info, sample):
    score = score.assign(family=score.model.map(family)).dropna(subset=["family"])
    score = score.merge(sample[["station_id", "cluster"]], on="station_id")
    rows = []
    for fam, g in score.groupby("family"):
        best = g.groupby("model").rel_mae.mean().idxmin()
        rows += [dict(station_id=s, family=fam, rule="global", model=best) for s in g.station_id.unique()]
        for c, gc in g.groupby("cluster"):
            best_c = gc.groupby("model").rel_mae.mean().idxmin()
            rows += [dict(station_id=s, family=fam, rule="cluster", model=best_c) for s in gc.station_id.unique()]
        if fam != "hw":
            fit = info[info.model.map(family).eq(fam) & info.aicc.notna()]
            pick = fit.loc[fit.groupby("station_id").aicc.idxmin(), ["station_id", "model"]]
            rows += [dict(station_id=s, family=fam, rule="aicc", model=m) for s, m in pick.itertuples(index=False)]
    base = [dict(station_id=s, family="baseline", rule=b, model=b) for s in score.station_id.unique() for b in BASE]
    return pd.DataFrame(base + rows).sort_values(["station_id", "family", "rule"])


def roles(data, selection):
    """Rename saved model arrays to fixed roles such as sarima_global."""
    out = {}
    for s, (origins, truth, preds) in data.items():
        sel = selection[selection.station_id.eq(s)]
        named = {r.model if r.family == "baseline" else f"{r.family}_{r.rule}": preds[r.model]
                 for r in sel.itertuples()}
        out[s] = origins, truth, named
    return out


def long_errors(data, sample, calendar):
    frames = []
    for s, (origins, truth, preds) in data.items():
        mask = common_mask(truth, preds)
        day = START + pd.to_timedelta(origins, unit="h")
        base = pd.DataFrame({"station_id": s, "date": np.repeat(day, HORIZON),
                             "h": np.tile(np.arange(1, HORIZON + 1), len(origins)), "y": truth.ravel()})
        for m, p in preds.items():
            base[m] = np.abs(np.clip(p, 0, None) - truth).ravel()
        frames.append(base[mask.ravel()])
    err = pd.concat(frames, ignore_index=True)
    err = err.merge(calendar[["date", "day_type"]], on="date").merge(
        sample[["station_id", "cluster", "volume_bin"]], on="station_id")
    err["month"] = err.date.dt.month
    return err


def breakdown(err, models, by):
    g = err.groupby(by)[models].mean()
    return g.join(err.groupby(by).size().rename("n")).reset_index()


def coverage(data, info, selection):
    rows = []
    for s, (_, truth, preds) in data.items():
        sel = selection[selection.station_id.eq(s) & selection.family.isin(["arima", "sarima"])]
        for r in sel.itertuples():
            fit = info[info.station_id.eq(s) & info.model.eq(r.model)].iloc[0]
            half = 1.96 * np.sqrt(fit[[f"var_h{h}" for h in range(1, HORIZON + 1)]].to_numpy(float))
            p, ok = preds[r.model], np.isfinite(truth)
            inside = (truth >= p - half) & (truth <= p + half)
            rows.append(dict(station_id=s, role=f"{r.family}_{r.rule}", model=r.model,
                             coverage95=inside[ok].mean(), lb_p24=fit.lb_p24, lb_p168=fit.lb_p168))
    return pd.DataFrame(rows)


PAIRS = [("sarima_global", "hw_global"), ("sarima_global", "snaive168"), ("hw_global", "snaive168"),
         ("sarima_aicc", "sarima_global"), ("arima_global", "snaive168"), ("snaive24", "snaive168")]


def paired(score, sample, draws=10000):
    """Station-paired relative-MAE differences with a percentile bootstrap over stations."""
    rel = score.pivot(index="station_id", columns="model", values="rel_mae")
    cluster = sample.set_index("station_id").cluster.reindex(rel.index)
    rng = np.random.default_rng(2026)
    rows = []
    for a, b in PAIRS:
        for c in ("all", 1, 2):
            d = (rel[a] - rel[b])[cluster.eq(c) if c != "all" else slice(None)].to_numpy()
            boot = rng.choice(d, (draws, len(d))).mean(axis=1)
            rows.append(dict(model=a, versus=b, cluster=c, stations=len(d), mean_diff=d.mean(),
                             ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                             wins=(d < 0).mean()))
    return pd.DataFrame(rows)


def summary(score, sample):
    s = score.merge(sample[["station_id", "cluster"]], on="station_id")
    overall = s.groupby("model").agg(stations=("station_id", "size"), mae=("mae", "mean"), rmse=("rmse", "mean"),
                                     rel_mae=("rel_mae", "mean"), failed=("failed", "sum"),
                                     negative=("negative", "sum")).assign(cluster="all")
    by = s.groupby(["cluster", "model"]).agg(stations=("station_id", "size"), mae=("mae", "mean"),
                                             rmse=("rmse", "mean"), rel_mae=("rel_mae", "mean"),
                                             failed=("failed", "sum"), negative=("negative", "sum"))
    return pd.concat([overall.reset_index(), by.reset_index().assign(cluster=lambda d: d.cluster.astype(str))])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["validation", "test"], default="validation")
    p.add_argument("--stations", choices=["pilot", "sample", "panel"], default="sample")
    a = p.parse_args()
    ids = station_ids(a.stations)
    sample = pd.read_csv(OUT / "sample.csv", dtype={"station_id": str})
    calendar = pd.read_csv(OUT / "calendar.csv", parse_dates=["date"])
    data, info = load(a.phase, ids)
    tag = "" if a.stations == "sample" else f"_{a.stations}"
    dest = OUT if a.stations == "sample" else LOCAL
    if a.phase == "validation":
        score = scores(data)
        selection = select(score, info, sample)
        score.to_csv(dest / f"validation_scores{tag}.csv", index=False, float_format="%.6g")
        info.drop(columns=[c for c in info if c.startswith("var_h")]).to_csv(
            dest / f"validation_fits{tag}.csv", index=False, float_format="%.6g")
        selection.to_csv(dest / f"selection{tag}.csv", index=False)
        summary(score, sample).to_csv(dest / f"validation_summary{tag}.csv", index=False, float_format="%.6g")
        print(summary(score, sample).query("cluster == 'all'").sort_values("rel_mae").head(12).to_string(index=False))
        print(selection.drop_duplicates(["family", "rule", "model"]).query("rule != 'aicc'").to_string(index=False))
        print(selection[selection.rule.eq("aicc")].groupby(["family", "model"]).size().to_string())
        return
    selection = pd.read_csv(dest / f"selection{tag}.csv", dtype={"station_id": str})
    selection = selection[selection.station_id.isin(ids)]
    named = roles(data, selection)
    score = scores(named)
    models = list(next(iter(named.values()))[2])
    err = long_errors(named, sample, calendar)
    score.to_csv(dest / f"test_scores{tag}.csv", index=False, float_format="%.6g")
    summary(score, sample).to_csv(dest / f"test_summary{tag}.csv", index=False, float_format="%.6g")
    info.drop(columns=[c for c in info if c.startswith("var_h")]).to_csv(
        dest / f"test_fits{tag}.csv", index=False, float_format="%.6g")
    for by in ("h", "day_type", "month", "volume_bin"):
        breakdown(err, models, ["cluster", by]).to_csv(dest / f"test_by_{by}{tag}.csv", index=False,
                                                        float_format="%.6g")
    coverage(data, info, selection).to_csv(dest / f"test_intervals{tag}.csv", index=False, float_format="%.6g")
    paired(score, sample).to_csv(dest / f"test_paired{tag}.csv", index=False, float_format="%.6g")
    print(summary(score, sample).sort_values(["cluster", "rel_mae"]).to_string(index=False))


if __name__ == "__main__":
    main()
