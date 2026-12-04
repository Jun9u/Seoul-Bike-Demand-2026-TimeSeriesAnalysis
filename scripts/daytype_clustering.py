"""Recompute weekday/weekend partitions and holiday statistics from the fixed training data.

Default: check the committed CSVs without overwriting. --write regenerates numeric
tables. Data are from PR #5 and cohort/holiday dates from PR #6.
"""
import argparse
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from extended_features import HOLIDAYS, ROOT, TRAIN, panel

OUT = ROOT / "results/metrics/daytype_clustering"
SEEDS = (7, 19, 41)


def calendar(dates):
    holiday = dates.isin(HOLIDAYS)
    weekend = dates.dayofweek >= 5
    return {
        "weekday": ~weekend & ~holiday,
        "weekend": weekend & ~holiday,
        "holiday": holiday,
        "weekday_holiday": holiday & ~weekend,
        "weekday_original": ~weekend,
        "weekend_original": weekend,
    }


def profile(values, mask, minimum=8):
    a = values[:, mask, :]
    support = np.isfinite(a).sum(axis=1)
    means = np.divide(np.nansum(a, axis=1, dtype=np.float64), support,
                      out=np.zeros(support.shape, dtype=float), where=support > 0)
    totals = means.sum(axis=1)
    shares = np.divide(means, totals[:, None], out=np.zeros_like(means),
                       where=totals[:, None] > 0)
    valid = (support.min(axis=1) >= minimum) & (totals > 0)
    return shares, means, support.min(axis=1), valid


def transformed(shares):
    # Match the explicitly recorded precision of the numerical experiment.
    q = np.floor(shares * 1e8 + .5)
    return np.sqrt(q / q.sum(axis=1, keepdims=True))


def fit_one(x, k, seed):
    state = seed
    def rng():
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xffffffff
        return state / 4294967296
    n = len(x)
    centers = []
    nearest = np.full(n, np.inf)
    pick = int(rng() * n)
    for j in range(k):
        centers.append(x[pick].copy())
        nearest = np.minimum(nearest, ((x - centers[-1]) ** 2).sum(axis=1))
        if j + 1 < k:
            csum = np.cumsum(nearest)
            pick = min(n-1, int(np.searchsorted(csum, rng()*csum[-1], side="right")))
    centers = np.array(centers)
    labels = np.full(n, -1)
    converged = False
    for _ in range(100):
        distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new = distances.argmin(axis=1)
        counts = np.bincount(new, minlength=k)
        for j in np.flatnonzero(counts == 0):
            eligible = counts[new] > 1
            idx = np.argmax(np.where(eligible, distances[np.arange(n), new], -np.inf))
            if not eligible[idx]:
                raise ValueError("Empty group cannot be repaired")
            counts[new[idx]] -= 1
            counts[j] += 1
            new[idx] = j
        centers = np.stack([x[new == j].mean(axis=0) for j in range(k)])
        if np.array_equal(new, labels):
            converged = True
            labels = new
            break
        labels = new
    return dict(labels=labels, centers=centers, seed=seed, converged=converged,
                objective=float(((x-centers[labels])**2).sum()))


def fit(x, k):
    attempts = [fit_one(x, k, s) for s in SEEDS]
    valid = [a for a in attempts if a["converged"]]
    if not valid:
        raise ValueError("No converged fit")
    best = min(valid, key=lambda a: a["objective"])
    best["seed_ari"] = np.median([adjusted_rand_score(a["labels"], b["labels"])
                                  for a, b in combinations(attempts, 2)])
    best["converged_starts"] = len(valid)
    return best


def ordered_groups(x, f, k):
    labels = f["labels"]
    means = np.stack([(x[labels == j]**2).mean(axis=0) for j in range(k)])
    order = sorted(range(k), key=lambda j: (means[j].argmax(), means[j] @ np.arange(24), j))
    inverse = np.empty(k, dtype=int)
    inverse[order] = np.arange(1, k+1)
    return inverse[labels], means[order]


def matched_holidays(observed, dates, masks):
    daily = np.nansum(observed, axis=2, dtype=np.float64)
    daily[~np.isfinite(observed).any(axis=2)] = np.nan
    count = np.zeros(len(observed), dtype=int)
    real, ref = np.zeros(len(observed)), np.zeros(len(observed))
    for i in np.flatnonzero(masks["weekday_holiday"]):
        day = dates[i]
        same = masks["weekday"] & (dates.year == day.year) & (dates.month == day.month) & (dates.dayofweek == day.dayofweek)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            other = np.nanmean(daily[:, same], axis=1)
        ok = np.isfinite(daily[:, i]) & np.isfinite(other)
        count += ok
        real[ok] += daily[ok, i]
        ref[ok] += other[ok]
    return count, np.divide(real, ref, out=np.full(len(real), np.nan), where=ref > 0)


def analyze():
    meta = pd.read_csv(ROOT / "results/metrics/extended_clustering/resolution_assignments.csv",
                       dtype={"station_id": str})
    meta = meta.loc[meta["fit"].eq(True)].reset_index(drop=True)
    assert len(meta) == 1951 and meta.station_id.is_unique
    dates, panels, _ = panel(pd.Index(meta.station_id))
    masks = calendar(dates)
    assert (masks["weekday"].sum(), masks["weekend"].sum(), masks["holiday"].sum()) == (369,154,27)
    obs = panels["observed"]
    assert np.nansum(obs, dtype=np.float64) == 57728224
    pp = {day: {pol: profile(v, mask) for pol,v in panels.items()} for day,mask in masks.items()}
    common = np.logical_and.reduce([pp[d][p][3] for d in ("weekday","weekend") for p in panels])
    assert common.sum() == 1938
    selected = meta.loc[common, ["station_id","pr4","C3","C6"]].reset_index(drop=True)
    support = pd.DataFrame({"station_id": meta.station_id, "common": common.astype(int),
        "weekday_observed": pp["weekday"]["observed"][2], "weekend_observed": pp["weekend"]["observed"][2],
        "weekday_active": pp["weekday"]["active_day"][2], "weekend_active": pp["weekend"]["active_day"][2],
        "holiday_active": pp["holiday"]["active_day"][2], "holiday_observed": pp["holiday"]["observed"][2],
        "weekday_holiday_observed": pp["weekday_holiday"]["observed"][2]})
    coverage = pd.read_csv(ROOT/"data/metadata/coverage.csv", dtype={"period": str}).set_index("period")
    monthly = []
    for month in TRAIN:
        key = month.strftime("%Y%m")
        q = coverage.loc[key]
        v = obs[:, dates.to_period("M") == month, :]
        monthly.append(dict(month=key, rows=q.parquet_rows, total=q.parquet_rentals,
                            stations=q.stations, city_hours=month.days_in_month*24-q.missing_city_hours,
                            selected_rows=np.isfinite(v).sum(), selected_total=np.nansum(v,dtype=np.float64)))
    grid, groups, profiles = [], [], []
    for day in ("weekday","weekend"):
        x = transformed(pp[day]["active_day"][0][common])
        xo = transformed(pp[day]["observed"][0][common])
        old = transformed(pp[day+"_original"]["active_day"][0][common])
        early = profile(panels["active_day"], masks[day] & (dates <= pd.Timestamp("2024-03-31")),4)
        late = profile(panels["active_day"], masks[day] & (dates > pd.Timestamp("2024-03-31")),4)
        half = common & early[3] & late[3]
        xe, xl = transformed(early[0][half]), transformed(late[0][half])
        fitted, rows = {}, []
        for k in range(2,9):
            f = fit(x,k)
            fitted[k] = f
            labels, means = ordered_groups(x,f,k)
            selected[f"{day}_k{k}"] = labels
            counts = np.bincount(labels)[1:]
            rows.append(dict(day=day,k=k,n=len(x),silhouette=silhouette_score(x,f["labels"]),
                             min_cluster=counts.min(),seed_ari=f["seed_ari"],objective=f["objective"],
                             best_seed=f["seed"],converged_starts=f["converged_starts"]))
            for c,v in enumerate(means,1):
                profiles.extend(dict(day=day,k=k,cluster=c,hour=h,n=counts[c-1],mean_share=s)
                                for h,s in enumerate(v))
                groups.append(dict(day=day,k=k,cluster=c,n=counts[c-1],peak=v.argmax(),
                                   morning_share=v[7:10].sum(),midday_share=v[11:15].sum(),
                                   evening_share=v[17:20].sum(),night_share=v[:6].sum(),
                                   half_peak_hours=(v>=.5*v.max()).sum()))
        chosen = max((r for r in rows if r["min_cluster"]>=30),key=lambda r:r["silhouette"])["k"]
        for k in sorted({chosen,3,4}):
            r=rows[k-2]; lab=fitted[k]["labels"]
            r.update(policy_ari=adjusted_rand_score(lab,fit(xo,k)["labels"]),
                     calendar_ari=adjusted_rand_score(lab,fit(old,k)["labels"]),
                     half_n=half.sum(),half_ari=adjusted_rand_score(fit(xe,k)["labels"],fit(xl,k)["labels"]))
        grid.extend(rows)
    cross=[]
    for k in (2,3,4):
        for i in range(1,k+1):
            for j in range(1,k+1):
                cross.append(dict(k=k,weekday_cluster=i,weekend_cluster=j,
                                  n=((selected[f"weekday_k{k}"]==i)&(selected[f"weekend_k{k}"]==j)).sum()))
    matched_count, matched_ratio = matched_holidays(obs,dates,masks)
    detail, holiday_summary=[],[]
    w,e=pp["weekday"]["active_day"],pp["weekend"]["active_day"]
    for typ in ("holiday","weekday_holiday"):
        h,ho=pp[typ]["active_day"],pp[typ]["observed"]
        valid=h[3]&w[3]&e[3]
        for i in np.flatnonzero(valid):
            detail.append(dict(type=typ,station_id=meta.station_id[i],c6=meta.C6[i],
                               active_min_support=h[2][i],observed_min_support=ho[2][i],
                               tvd_weekday=.5*np.abs(h[0][i]-w[0][i]).sum(),
                               tvd_weekend=.5*np.abs(h[0][i]-e[0][i]).sum(),
                               holiday_weekday_ratio=h[1][i].sum()/w[1][i].sum(),
                               holiday_weekend_ratio=h[1][i].sum()/e[1][i].sum(),
                               matched_pairs=matched_count[i],matched_weekday_ratio=matched_ratio[i]))
        d=pd.DataFrame(detail).query("type == @typ")
        for c in range(7):
            z=d if c==0 else d.loc[d.c6.eq(c)]
            holiday_summary.append(dict(type=typ,c6=c,n=len(meta) if c==0 else meta.C6.eq(c).sum(),
                active_supported=len(z),observed_supported_4=z.observed_min_support.ge(4).sum(),
                observed_supported_8=z.observed_min_support.ge(8).sum(),
                median_tvd_weekday=z.tvd_weekday.median(),median_tvd_weekend=z.tvd_weekend.median(),
                weekend_closer=z.tvd_weekend.lt(z.tvd_weekday).sum(),
                median_holiday_weekday_ratio=z.holiday_weekday_ratio.median(),
                median_holiday_weekend_ratio=z.holiday_weekend_ratio.median(),
                median_matched_ratio=z.matched_weekday_ratio.median(),median_matched_pairs=z.matched_pairs.median()))
    return {"monthly_check":pd.DataFrame(monthly),"support":support,
            "holiday_summary":pd.DataFrame(holiday_summary),"holiday_detail":pd.DataFrame(detail),
            "grid":pd.DataFrame(grid),"assignments":selected,"profiles":pd.DataFrame(profiles),
            "groups":pd.DataFrame(groups),"cross":pd.DataFrame(cross)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true",help="Regenerate committed numeric tables")
    args=p.parse_args()
    for name,result in analyze().items():
        path=OUT/f"{name}.csv"
        if args.write:
            path.parent.mkdir(parents=True,exist_ok=True)
            result.to_csv(path,index=False,float_format="%.12g")
        else:
            old=pd.read_csv(path,dtype={"station_id":str,"month":str})
            result=result[old.columns]
            # When objectives tie, a different winning initialization is immaterial.
            if name=="grid":
                old=old.drop(columns="best_seed"); result=result.drop(columns="best_seed")
            pd.testing.assert_frame_equal(old,result,check_dtype=False,rtol=1e-6,atol=1e-6)
        print(name,len(result),"OK",flush=True)


if __name__=="__main__":
    main()
