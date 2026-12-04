"""Phase semantics, continuous-reference separation and paired forward-error diagnostics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from validity_future import prototypes
from validity_inputs import OUT, eligible, frame, raw, save
from validity_methods import representation, dtw_block
from validity_shape import normalized, shift_rows

PCA_FUZZY = "pca4-fcm3-euclidean-1.5"


def phase_check(f):
    day = raw(f, "weekday")
    peak = day.argmax(axis=1)
    rng = np.random.default_rng(19)
    am = rng.choice(np.flatnonzero((peak>=7)&(peak<=9)), 1500)
    pm = rng.choice(np.flatnonzero((peak>=17)&(peak<=19)), 1500)
    a, b = normalized(day[am]), normalized(day[pm])
    lags = np.arange(-23, 24)
    cc = np.stack([(a*shift_rows(b, np.full(len(b),lag))).sum(axis=1) for lag in lags], axis=1)
    save("shift_pairs.csv.gz", pd.DataFrame(dict(am_station=f.index[am], pm_station=f.index[pm],
        am_peak=peak[am], pm_peak=peak[pm], best_lag=lags[cc.argmax(axis=1)], corr_zero=cc[:,23],
        corr_band2=cc[:,21:26].max(axis=1), corr_unrestricted=cc.max(axis=1))))
    # Identical impulse shape at nearby or opposite rush hours, with flat background.
    pulse = np.ones((1,24))
    pulse[0,8] += 8
    pulse /= pulse.sum()
    rows = []
    for shift in (1,2,10):
        other = np.roll(pulse, shift, axis=1)
        for radius in (0,1,2):
            rows.append(dict(shift=shift, radius=radius, distance=np.sqrt(dtw_block(pulse,other,radius)[0,0])))
    save("dtw_clock_test.csv", pd.DataFrame(rows))


def gaussian_reference(f):
    x, _ = representation(f, "joint", "pca4")
    rng = np.random.default_rng(61)
    from sklearn.cluster import KMeans
    rows = []
    for repeat in range(50):
        # Single unimodal cloud with the observed four score variances.
        null = rng.normal(size=x.shape)*x.std(axis=0)
        attempts = [KMeans(n_clusters=3,n_init=1,random_state=s,tol=1e-8,max_iter=500).fit(null) for s in (7,19,41)]
        best = min(attempts,key=lambda model:model.inertia_)
        rows.append(dict(draw=repeat,n=len(f),silhouette=silhouette_score(null,best.labels_)))
    save("pca_unimodal_reference.csv", pd.DataFrame(rows))


def holiday_check():
    a, o = frame("active_day","full"), frame("observed","full")
    rows = []
    for n in (4,8):
        shared = eligible(o,"holiday",n) & eligible(a,"holiday",n)
        for p, f in (("active_day",a),("observed",o)):
            h, w, e = [raw(f[shared],d) for d in ("holiday","weekday","weekend")]
            dw, de = [.5*np.abs(h-y).sum(axis=1) for y in (w,e)]
            rows.append(dict(min_days=n,policy=p,n=shared.sum(),weekend_closer=(de<dw).sum(),
                             tvd_to_weekend=np.median(de),tvd_to_weekday=np.median(dw)))
    save("holiday_matched.csv", pd.DataFrame(rows))


def confidence_check():
    states = pd.read_csv(OUT/"early_memberships_core.csv.gz").query(
        "policy=='active_day' and cohort=='primary' and view=='joint' and setting==@PCA_FUZZY")
    loss = pd.read_csv(OUT/"future_loss_core.csv.gz").query(
        "policy=='active_day' and cohort=='primary' and route=='joint' and setting==@PCA_FUZZY")
    wide = loss.pivot(index="station_id", columns="prediction", values="tvd").join(states.set_index("station_id").max_u)
    wide["band"] = pd.cut(wide.max_u,[0,.6,.8,1], labels=["0–0.6","0.6–0.8","0.8–1.0"])
    stats = wide.assign(gain=wide.hard-wide.soft).groupby("band",observed=True).agg(
        n=("gain","size"), hard_tvd=("hard","mean"), soft_tvd=("soft","mean"), mean_gain=("gain","mean"))
    save("fuzzy_boundary_future.csv", stats.reset_index())


def shrinkage_check():
    states = pd.read_csv(OUT/"early_memberships_core.csv.gz", dtype={"station_id":str})
    settings = ("use-km6-euclidean-0", PCA_FUZZY)
    selected = states[states.view.eq("joint") & states.setting.isin(settings)]
    rows = []
    for (policy, cohort, setting), sub in selected.groupby(["policy","cohort","setting"]):
        ids = sub.station_id
        early = raw(frame(policy,"early").loc[ids], "joint")
        late = frame(policy,"late").loc[ids]
        score = eligible(late,"joint",4).to_numpy()
        target = raw(late,"joint")[score]
        def errors(prediction):
            return .5*np.abs(prediction[score]-target).sum(axis=1)
        u = sub.filter(regex=r"^u[0-9]+$").dropna(axis=1,how="all").to_numpy()
        m = 1.5 if setting == PCA_FUZZY else 1
        group = u@prototypes(early,u,m)
        rows.append(pd.DataFrame(dict(policy=policy, cohort=cohort, station_id=ids.to_numpy()[score],
            setting=setting, own=errors(early), global_blend=errors(.75*early+.25*early.mean(axis=0)),
            cluster_blend=errors(.75*early+.25*group))))
    stations = pd.concat(rows, ignore_index=True)
    save("history_blend.csv.gz", stations)
    totals = stations.assign(improved=stations.cluster_blend < stations.own).groupby(
        ["policy","cohort","setting"],as_index=False).agg(n=("station_id","size"), own=("own","mean"),
        global_blend=("global_blend","mean"), cluster_blend=("cluster_blend","mean"),
        fraction_improved=("improved","mean"))
    save("history_blend_summary.csv", totals)


def comparison_table():
    def stack(prefix):
        return pd.concat([pd.read_csv(OUT/f"{prefix}_{s}.csv") for s in ("core","extra","shift")], ignore_index=True)
    screen, stability, future = stack("screen"), stack("stability"), stack("future")
    ari = stability.pivot_table(index=["view","setting"],columns="check",values="ari",aggfunc="median").add_prefix("ari_")
    screen = screen.join(ari,on=["view","setting"])
    future = future.query("policy == 'active_day' and cohort == 'primary'")
    keys = {"joint":("joint","joint48"), "weekday":("independent_regular","weekday24"),
            "weekend":("independent_regular","weekend24"), "off":("independent_off","weekend24")}
    rows = []
    for row in screen.to_dict("records"):
        route, target = keys[row["view"]]
        results = future[(future.route == route) & (future.target == target) & (future.setting == row["setting"])]
        row.update(forward_route=route, forward_target=target)
        for r in results.itertuples():
            row["forward_tvd_"+r.prediction] = r.tvd
        rows.append(row)
    save("method_comparison.csv", pd.DataFrame(rows))


def figures(f):
    u = pd.read_csv(OUT/"memberships_core.csv.gz", dtype={"station_id":str}).query(
        "view=='joint' and setting==@PCA_FUZZY and phase=='full'").set_index("station_id").loc[f.index,["u1","u2","u3"]].to_numpy()
    p = raw(f,"joint")
    am_pm = 100*(p[:,7:10].sum(axis=1)-p[:,17:20].sum(axis=1))/p[:,:24].sum(axis=1)
    corners = np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
    xy = u@corners
    fig, axes = plt.subplots(1,2,figsize=(10.8,4),layout="constrained")
    ax, bx = axes
    ax.plot(*np.vstack([corners,corners[0]]).T,color=".55",lw=.8)
    points=ax.scatter(*xy.T,c=am_pm,cmap="coolwarm",vmin=-25,vmax=25,s=8,alpha=.65)
    for name,(tx,ty) in zip(("U1","U2","U3"),corners):
        ax.text(tx,ty+(.025 if ty>.5 else -.045),name,ha="center")
    ax.set(aspect="equal",title="Station memberships · PCA4, m=1.5",ylim=(-.08,.97))
    ax.axis("off")
    fig.colorbar(points,ax=ax,shrink=.72,label="Weekday AM minus PM share (pp)")
    centers = prototypes(p,u,1.5).reshape(3,2,24)*100
    for j, (group,color) in enumerate(zip(centers,("#2e658b","#ab552c","#42724e")),1):
        bx.plot(group[0],color=color,label=f"U{j} weekday")
        bx.plot(group[1],color=color,ls="--",label=f"U{j} weekend")
    bx.set(xticks=[0,6,12,18,23],xlabel="Hour (KST)",ylabel="Share of 48-bin profile (%)",
           title="Membership-weighted original profiles")
    bx.legend(ncol=2,frameon=False,fontsize=8)
    fig.savefig(OUT/"fuzzy_memberships.png",dpi=160)
    plt.close(fig)
    scores = pd.read_csv(OUT/"future_core.csv").query("policy=='active_day' and cohort=='primary' and target=='joint48' and route=='joint'")
    labels = [("global","single","All-station mean"),("hellinger-km2-euclidean-0","hard","Legacy 2"),
              ("use-km3-euclidean-0","hard","Legacy 3"),(PCA_FUZZY,"hard","PCA + FCM (hard)"),
              (PCA_FUZZY,"soft","PCA + FCM (soft)"),("use-km6-euclidean-0","hard","Legacy 6"),
              ("station_history","single","Station history")]
    vals = scores.set_index(["setting","prediction"])
    fig, ax = plt.subplots(figsize=(7.2,3.8),layout="constrained")
    ax.barh([s[2] for s in labels],[vals.loc[(s[0],s[1]),"tvd"] for s in labels],color="#436e88")
    ax.axvline(vals.loc[("use-km6-euclidean-0","hard"),"random_tvd_mean"],
               color="#b75f38",ls="--",label="Size-matched random mean (k=6)")
    ax.set(xlabel="Mean held-out TVD (lower is better)",title="Early profiles applied to the next nine months")
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="lower right",fontsize=8)
    fig.savefig(OUT/"future_comparison.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        training = frame("active_day","full")
        phase_check(training)
        gaussian_reference(training)
        holiday_check()
        confidence_check()
        shrinkage_check()
        comparison_table()
        figures(training)
