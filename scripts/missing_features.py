"""Training-only summaries and positive-record masking evaluation."""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf

from daytype_clustering import calendar, profile
from extended_features import lag_correlation
from missing_policies import OUT, POLICIES, classify, fill, masks_for_test, write


def window_features(raw, flags, dates, policy, minimum):
    parts = {}
    masks = calendar(dates)
    masks["rest"] = masks["weekend"] | masks["holiday"]
    ranges = {"am": slice(7, 10), "midday": slice(11, 15), "pm": slice(17, 20), "night": slice(0, 6)}
    full = minimum == 8
    diag_values, rows = [], []
    for start in range(0, len(raw), 48):
        sub = raw[start : start + 48]
        v = fill(sub, flags[start : start + 48], dates, policy)

        def add(key, a):
            parts.setdefault(key, []).append(a)

        means = {}
        for key, mask in masks.items():
            shap, avg, support, valid = profile(v, mask, minimum)
            means[key] = avg
            add(key, shap)
            add(key + "_support", support)
            if full:
                add(key + "_level", avg.sum(axis=1))
        weekday, weekend = means["weekday_original"], means["weekend_original"]
        combined = np.column_stack([weekday, weekend])
        add("A48", combined / combined.sum(axis=1, keepdims=True))
        shape = np.nanmean(v, axis=1, dtype=float)
        shape /= shape.sum(axis=1, keepdims=True)
        w = weekday / weekday.sum(axis=1, keepdims=True)
        dows = [profile(v, dates.dayofweek == i, 1) for i in range(7)]
        levels = np.stack([x[1].sum(axis=1) for x in dows], axis=1)
        levels /= levels.sum(axis=1, keepdims=True)
        c = [shape[:, s].sum(axis=1) for s in ranges.values()]
        c.extend(
            [
                w[:, 7:10].sum(axis=1) / w[:, 17:20].sum(axis=1),
                weekend.sum(axis=1) / weekday.sum(axis=1),
                w.max(axis=1),
                (w >= 0.5 * w.max(axis=1, keepdims=True)).sum(axis=1),
                (shape**2).sum(axis=1),
                levels.std(axis=1) * 7,
            ]
        )
        add("C", np.column_stack(c))
        add("C_support", np.min([x[2] for x in dows], axis=0))
        if full:
            flat = v.reshape(len(v), -1).astype(float)
            active = np.isfinite(flat)
            n = active.sum(axis=1)
            total = np.nansum(flat, axis=1)
            mean = total / n
            var = np.nanvar(flat, axis=1)
            data = dict(
                n=n,
                observed=np.isfinite(sub).sum(axis=(1, 2)),
                total=total,
                mean=mean,
                variance=var,
                cv=np.sqrt(var) / mean,
                zeros=(flat == 0).sum(axis=1),
                peak=shape.argmax(axis=1),
            )
            for lag in (1, 24, 168):
                data[f"acf{lag}"] = lag_correlation(flat, lag)
                data[f"pairs{lag}"] = (active[:, :-lag] & active[:, lag:]).sum(axis=1)
            rows.append(pd.DataFrame(data))
            diag_values.append(
                v[:, (dates >= "2024-09-01") & (dates < "2024-10-27"), :].reshape(len(v), -1)
            )
    feats = {k: np.concatenate(p) for k, p in parts.items()}
    return (
        feats,
        (pd.concat(rows, ignore_index=True) if rows else None),
        (np.concatenate(diag_values) if rows else None),
    )


C_NAMES = [
    "C_morning",
    "C_midday",
    "C_evening",
    "C_night",
    "C_am_pm",
    "C_weekend",
    "C_peak",
    "C_width",
    "C_concentration",
    "C_dow_cv",
]


def masking(raw, dates):
    rows = []
    for j, kind in enumerate(("random", "block", "hour_pattern")):
        for start in range(0, len(raw), 48):
            truth = raw[start : start + 48]
            target = masks_for_test(truth, kind, 2026 + start + j * 10000)
            hidden = np.where(target, np.nan, truth)
            flags = classify(hidden)
            y = truth[target].astype(float)
            predictions = {p: fill(hidden, flags, dates, p)[target] for p in POLICIES}
            joint = np.logical_and.reduce(
                [
                    np.isfinite(predictions[p])
                    for p in ("linear", "dow_mean", "lag24", "lag168", "moving_mean", "hybrid")
                ]
            )
            for p, pred in predictions.items():
                for subset, ok in [
                    ("available", np.isfinite(pred)),
                    ("shared_donors", joint & np.isfinite(pred)),
                ]:
                    if subset == "shared_donors" and p in ("observed", "isolated_zero"):
                        continue
                    err = pred[ok] - y[ok]
                    rows.append(
                        dict(
                            mask=kind,
                            policy=p,
                            subset=subset,
                            hidden=len(y),
                            scored=ok.sum(),
                            absolute=np.abs(err).sum(),
                            square=np.square(err).sum(),
                            error=err.sum(),
                            target_sum=y[ok].sum(),
                        )
                    )
    d = pd.DataFrame(rows).groupby(["mask", "policy", "subset"], as_index=False).sum()
    n = d.scored.replace(0, np.nan)
    d = d.assign(
        coverage=d.scored / d.hidden,
        mae=d.absolute / n,
        rmse=np.sqrt(d.square / n),
        bias=d.error / n,
        zero_baseline_mae=d.target_sum / n,
    )
    write("masking", d)


def seasonality(block, ids, chosen, policy):
    assert block.shape[1] == 56 * 24
    sums = np.nansum(block, axis=0, dtype=float)
    sums[~np.isfinite(block).any(axis=0)] = np.nan
    rows = []
    for sid, series in [("cohort_sum", sums), *((ids[i], block[i]) for i in chosen)]:
        ok = np.isfinite(series)
        row = dict(
            policy=policy,
            series=sid,
            hours=len(series),
            available=ok.sum(),
            start="2024-09-01",
            end="2024-10-26",
        )
        if ok.all():
            regular_acf = acf(series.astype(float), nlags=168, fft=True)
            row.update({f"acf{lag}": regular_acf[lag] for lag in (1, 24, 168)})
            result = MSTL(series.astype(float), periods=(24, 168), stl_kwargs={"robust": True}).fit()
            resid = np.asarray(result.resid)
            seas = np.asarray(result.seasonal)
            np.testing.assert_allclose(result.trend + seas.sum(axis=1) + resid, series, atol=1e-7)
            for i, key in enumerate(["daily", "weekly"]):
                row[key] = max(0.0, 1 - np.var(resid) / np.var(seas[:, i] + resid))
        rows.append(row)
    return rows


def describe(ids, dates, features, quality, mstls):
    station, overall, hol, profiles = [], [], [], []
    reference = quality["observed"]
    paired = np.logical_and.reduce([features[p]["holiday_support"] >= 8 for p in POLICIES])
    for p, s in quality.items():
        f = features[p]
        n = s.n.sum()
        size = len(ids) * len(dates) * 24
        changes = s.total - reference.total
        s = s.assign(station_id=ids, policy=p, added=changes, zero_fraction=s.zeros / s.n)
        station.append(s)
        avg = s.total.sum() / n
        overall.append(
            dict(
                policy=p,
                calendar=size,
                observed=s.observed.sum(),
                usable=n,
                filled=n - s.observed.sum(),
                recovery=(n - s.observed.sum()) / (size - s.observed.sum()),
                remaining=(size - n) / size,
                total=s.total.sum(),
                added=changes.sum(),
                mean=avg,
                variance=np.average(s.variance + (s["mean"] - avg) ** 2, weights=s.n),
                station_cv_median=s.cv.median(),
                zero_fraction=s.zeros.sum() / n,
                peak_changed=(s.peak != reference.peak).mean(),
                **{f"acf{lag}_median": s[f"acf{lag}"].median() for lag in (1, 24, 168)},
            )
        )
        for day in ("weekday", "weekend", "holiday", "rest"):
            ok = f[day + "_support"] >= 8
            for h, m in enumerate(f[day][ok].mean(axis=0)):
                profiles.append(dict(policy=p, day=day, n=ok.sum(), hour=h, mean_station_share=m))
        for typ in ("holiday", "weekday_holiday"):
            ok = f[typ + "_support"] >= 8
            shared = (
                paired
                if typ == "holiday"
                else np.logical_and.reduce([features[q][typ + "_support"] >= 8 for q in POLICIES])
            )
            for label, take in (("eligible", ok), ("same_ids", shared)):
                a = 0.5 * np.abs(f[typ][take] - f["weekday"][take]).sum(axis=1)
                b = 0.5 * np.abs(f[typ][take] - f["weekend"][take]).sum(axis=1)
                w = f["weekday_level"][take]
                e = f["weekend_level"][take]
                h = f[typ + "_level"][take]
                hol.append(
                    dict(
                        policy=p,
                        holiday=typ,
                        sample=label,
                        n=take.sum(),
                        excluded=len(ids) - take.sum(),
                        weekday_tvd=np.median(a),
                        weekend_tvd=np.median(b),
                        weekend_closer=(b < a).sum(),
                        weekend_fraction=(b < a).mean(),
                        holiday_weekday_ratio=np.median(h / w),
                        holiday_weekend_ratio=np.median(h / e),
                        weekend_weekday_ratio=np.median(e / w),
                        weekday_level=np.median(w),
                        weekend_level=np.median(e),
                        holiday_level=np.median(h),
                    )
                )
    allstats = pd.DataFrame(overall)
    allstats["cv"] = np.sqrt(allstats.variance) / allstats["mean"]
    write("policies", allstats)
    write("holidays", hol)
    write("hour_profiles", profiles)
    write("mstl", mstls)
    pd.concat(station).to_csv(
        OUT / "station_effects.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
