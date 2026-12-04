"""Independent monthly-input, frozen-template, membership and loss audit for the two published policies."""
import numpy as np
import pandas as pd

from extended_features import HOLIDAYS, ROOT, TRAIN
from validity_inputs import OUT, frame, raw


def check_months():
    ids = frame("active_day","early").index
    base = pd.read_csv(ROOT/"results/metrics/daytype_clustering/assignments.csv", dtype={"station_id":str})
    np.testing.assert_array_equal(ids, base.station_id)
    shape = (2,4,len(ids),24)
    totals = np.zeros(shape, dtype=np.int64)
    observed = np.zeros_like(totals)
    active = np.zeros_like(totals)
    for i,m in enumerate(TRAIN):
        tab = pd.read_parquet(ROOT/f"data/processed/hourly/{m.strftime('%Y%m')}.parquet")
        assert tab.timestamp.nunique() == 24*m.days_in_month
        pos = ids.get_indexer(tab.station_id)
        tab = tab.loc[pos>=0]
        pos = pos[pos>=0]
        day = tab.timestamp.dt.day.to_numpy()-1
        dates = pd.date_range(m.start_time, periods=m.days_in_month)
        typ = (dates.dayofweek>=5).astype(int)+2*dates.isin(HOLIDAYS).astype(int)
        code = (typ[day]*len(ids)+pos)*24+tab.timestamp.dt.hour.to_numpy()
        size = 4*len(ids)*24
        phase = int(i>=9)
        totals[phase] += np.bincount(code, weights=tab.rentals, minlength=size).reshape(shape[1:]).astype(int)
        observed[phase] += np.bincount(code,minlength=size).reshape(shape[1:])
        days_seen = np.bincount(pos*len(dates)+day,minlength=len(ids)*len(dates)).reshape(len(ids),-1)>0
        for j in range(4):
            active[phase,j] += days_seen[:,typ==j].sum(axis=1)[:,None]
    dt = dict(weekday_original=[0,2],weekend_original=[1,3],weekday=[0],weekend=[1],holiday=[2,3],off=[1,2,3])
    for phase, subset in (("early",[0]),("late",[1]),("full",[0,1])):
        for policy, denominator in (("active_day",active),("observed",observed)):
            f = frame(policy,phase)
            for label, groups in dt.items():
                count = denominator[subset].sum(axis=0)[groups].sum(axis=0)
                mass = totals[subset].sum(axis=0)[groups].sum(axis=0)
                means = np.divide(mass,count,out=np.zeros_like(mass,dtype=float),where=count>0)
                np.testing.assert_equal(count.min(axis=1),f["n_"+label].to_numpy())
                np.testing.assert_allclose(means,f[[f"{label}_{h:02}" for h in range(24)]])
    print("18 monthly Parquets, 1938 IDs, six date masks × three periods × two policies verified")


def check_reference_and_null():
    from sklearn.metrics import adjusted_rand_score
    from scipy.spatial.distance import cdist
    from scipy.special import softmax
    from validity_methods import representation
    prior = pd.read_csv(ROOT/"results/metrics/daytype_clustering/assignments.csv",dtype={"station_id":str}).set_index("station_id")
    labels = pd.read_csv(OUT/"labels_core.csv.gz",dtype={"station_id":str}).set_index("station_id").loc[prior.index]
    for day in ("weekday","weekend"):
        for k in (2,3):
            assert adjusted_rand_score(labels[f"{day}/hellinger-km{k}-euclidean-0"], prior[f"{day}_k{k}"]) == 1

    paths = pd.read_csv(OUT/"early_memberships_core.csv.gz", dtype={"station_id":str})
    subset = paths.query("policy=='active_day' and cohort=='primary' and view=='joint'")
    f = frame("active_day","early")
    case = subset[subset.setting.eq("pca4-fcm3-euclidean-1.5")].set_index("station_id").loc[f.index]
    u = case[["u1","u2","u3"]].to_numpy()
    x, _ = representation(f,"joint","pca4")
    center = np.stack([np.average(x,weights=w**1.5,axis=0) for w in u.T])
    rebuilt = softmax(-2*np.log(np.maximum(cdist(x,center,"sqeuclidean"),1e-300)),axis=1)
    np.testing.assert_allclose(u,rebuilt,atol=2e-6)

    c6 = subset[subset.setting.eq("use-km6-euclidean-0")].set_index("station_id").loc[f.index,"cluster"]
    y, target = raw(f,"joint"), raw(frame("active_day","late"),"joint")
    rng = np.random.default_rng(421)
    tvd = []
    for _ in range(100):
        random = rng.permutation(c6.to_numpy())
        centers = np.stack([y[random==j].mean(axis=0) for j in range(1,7)])
        tvd.append(np.abs(centers[random-1]-target).sum(axis=1).mean()/2)
    placebo = pd.read_csv(OUT/"future_random_core.csv.gz").query(
        "setting=='use-km6-euclidean-0' and policy=='active_day' and cohort=='primary' and route=='joint'")
    np.testing.assert_allclose(tvd,placebo.sort_values("draw").tvd,atol=1e-9)
    print("PR #7 original partitions, early-only fuzzy membership equations and 100 size-matched null draws verified")


def check_blends():
    rows = pd.read_csv(OUT/"history_blend.csv.gz",dtype={"station_id":str})
    priors = pd.read_csv(OUT/"early_templates_core.csv.gz").query("route=='joint' and target=='joint48'")
    states = pd.read_csv(OUT/"early_memberships_core.csv.gz",dtype={"station_id":str}).query("view=='joint'")
    for key, sub in rows.groupby(["policy","cohort","setting"]):
        policy, cohort, setting = key
        prediction = "soft" if "-fcm" in setting else "hard"
        weights = states.query("policy==@policy and cohort==@cohort and setting==@setting").set_index("station_id")
        centers = priors.query("policy==@policy and cohort==@cohort and setting==@setting and prediction==@prediction")
        by_part = [t.sort_values("cluster").filter(regex=r"^h[0-9]+$").to_numpy() for _,t in centers.groupby("part")]
        u = weights.loc[sub.station_id].filter(regex=r"^u[0-9]+$").dropna(axis=1,how="all").to_numpy()
        full = raw(frame(policy,"early").loc[weights.index],"joint")
        own = raw(frame(policy,"early").loc[sub.station_id],"joint")
        target = raw(frame(policy,"late").loc[sub.station_id],"joint")
        for name, other in (("own",own),("global_blend",full.mean(axis=0)),("cluster_blend",u@np.hstack(by_part))):
            error = np.abs((3*own+other)/4-target).sum(axis=1)/2
            np.testing.assert_allclose(error,sub[name],atol=1e-9)
    print("Station-level history blends verified on both policies")


def check_stage(stage):
    rows = pd.read_csv(OUT/f"future_{stage}.csv")
    memberships = pd.read_csv(OUT/f"early_memberships_{stage}.csv.gz",dtype={"station_id":str})
    templates = pd.read_csv(OUT/f"early_templates_{stage}.csv.gz")
    states = {}
    for key, tab in memberships.groupby(["policy","cohort","view","setting"]):
        u = tab.filter(regex=r"^u\d+$").dropna(axis=1,how="all").to_numpy()
        np.testing.assert_allclose(u.sum(axis=1),1,atol=1e-9)
        assert np.isfinite(u).all() and (u>=0).all() and not tab.station_id.duplicated().any()
        states[key] = tab.station_id, u
    saved = templates.groupby(["policy","cohort","route","target","setting","prediction"])
    routes = {"joint":["joint","joint"],"independent_regular":["weekday","weekend"],"independent_off":["weekday","off"]}
    targets = {"joint48":"joint","weekday24":"weekday","weekend24":"weekend","holiday24":"holiday"}
    for key, tpl in saved:
        policy, cohort, route, target, setting, version = key
        views = routes[route]
        if target != "joint48":
            views = [views[int(target != "weekday24")]]
        ids = states[policy,cohort,views[0],setting][0]
        early, late = [frame(policy,t).loc[ids] for t in ("early","late")]
        actual = raw(late,targets[target])
        if target == "joint48":
            mask = late[["n_weekday_original","n_weekend_original"]].min(axis=1)>=4
            parts = np.hsplit(raw(early,"joint"),2)
        else:
            mask = late["n_"+targets[target]]>=4
            source = "weekday" if target=="weekday24" else ("off" if route=="independent_off" else "weekend")
            parts = [raw(early,source)]
        pred = []
        for j,(view,y) in enumerate(zip(views,parts,strict=True)):
            ordered, u = states[policy,cohort,view,setting]
            np.testing.assert_array_equal(ordered,ids)
            if version=="hard":
                u = np.eye(u.shape[1])[u.argmax(axis=1)]
            power = float(setting.split("-")[-1]) if version=="soft" else 1
            centers = np.array([np.average(y,weights=w**power,axis=0) if w.sum() else np.zeros(y.shape[1]) for w in u.T])
            cols = [f"h{h:02}" for h in range(24)]
            np.testing.assert_allclose(centers,tpl[tpl.part==j].sort_values("cluster")[cols],atol=2e-9)
            pred.append(u@centers)
        p = np.hstack(pred)[mask]
        error = np.abs(actual[mask]-p/p.sum(axis=1,keepdims=True))
        row = rows[(rows.policy==policy)&(rows.cohort==cohort)&(rows.route==route)&(rows.target==target)
                   &(rows.setting==setting)&(rows.prediction==version)].iloc[0]
        assert (row.n_fit,row.n)==(len(ids),mask.sum())
        np.testing.assert_allclose([row.mae,row.tvd],[error.mean(),error.sum(axis=1).mean()/2],atol=2e-9)
    print(f"{stage}: {len(saved)} training prototypes and held-out mean errors reproduced")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        check_months()
        check_reference_and_null()
        check_blends()
        for stage in ("core","extra","shift"):
            check_stage(stage)
