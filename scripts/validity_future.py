"""Freeze all station assignments on Jul 2023–Mar 2024; evaluate Apr–Dec 2024 original shares."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from validity_inputs import eligible, frame, raw, result_writer
from validity_methods import fit
from validity_screen import membership_table, specs, stages

ROUTES = {"joint": ("joint","joint"), "independent_regular": ("weekday","weekend"),
          "independent_off": ("weekday","off")}
TARGETS = {"joint48":"joint", "weekday24":"weekday", "weekend24":"weekend", "holiday24":"holiday"}


def prototypes(y, u, m):
    w = u**m
    mass = w.sum(axis=0)
    # Unused hard components receive zero weight in every prediction.
    return np.divide(w.T@y, mass[:, None], out=np.zeros((u.shape[1], y.shape[1])), where=mass[:, None] > 0)


def predict(parts, m):
    centers = [prototypes(y, u, m) for y, u in parts]
    pred = np.hstack([u@center for (_, u), center in zip(parts, centers)])
    return pred/pred.sum(axis=1, keepdims=True), centers


def losses(pred, truth):
    return .5*np.abs(pred-truth).sum(axis=1)


def common_training(f):
    mask = f.q_min168.ge(4) & f.filter(regex="^C_").notna().all(axis=1)
    for view in ("joint","weekday","weekend","off"):
        mask &= eligible(f, view, 4)
    return mask


def run(stage, alternative="observed"):
    write = result_writer(alternative)
    results, permutations, states, prototypes_out, per_station, supports = [], [], [], [], [], []
    for policy, cohort in (("active_day","primary"), (alternative,alternative+"_supported"),
                           ("active_day",alternative+"_supported")):
        early, late = frame(policy,"early"), frame(policy,"late")
        keep = common_training(early)
        if cohort != "primary":
            keep &= common_training(frame(alternative,"early")) & common_training(frame("active_day","early"))
        f = early.loc[keep]
        late = late.loc[f.index]
        pool = dict(policy=policy, cohort=cohort)
        if stage == "core":
            for target, name in TARGETS.items():
                supports.append(pd.DataFrame(dict(**pool, target=target, station_id=early.index,
                    early_eligible=keep, early_min_dow_hour=early.q_min168,
                    alternative_min_dow_hour=frame(alternative,"early").q_min168,
                    early_min_weekday=early.n_weekday, early_min_weekend=early.n_weekend,
                    late_target_eligible=eligible(frame(policy,"late"),name,4))))
        memberships = {}
        for view in ("joint","weekday","weekend","off"):
            for spec in specs(view, stage):
                if len(f) < spec.minimum_rows:
                    continue
                u = fit(f, view, spec)[0]  # only early data reaches the estimator
                memberships[view, spec] = u
                states.append(membership_table(u, f.index, **pool, view=view, setting=spec.key))
        for route, (weekday, weekend) in ROUTES.items():
            for target, name in TARGETS.items():
                take = eligible(late, name, 4).to_numpy()  # never feeds back to fitting
                truth = raw(late, name)[take]
                if not len(truth):
                    continue
                # Original 48-vector, including weekday/weekend proportions, for every strategy.
                # On independent 24h targets score a regular or pooled day template directly.
                if target == "joint48":
                    old = raw(f, "joint")
                    y = (old[:, :24], old[:, 24:])
                else:
                    source = "weekday" if name == "weekday" else ("off" if route == "independent_off" else "weekend")
                    old = raw(f, source)
                    y = (old,)
                global_loss = losses(old.mean(axis=0), truth)
                own_loss = losses(old[take], truth)
                common = dict(**pool, route=route, target=target, n_fit=len(f), n=len(truth))
                def score(label, version, loss):
                    paired = loss-global_loss
                    se = paired.std(ddof=1)/np.sqrt(len(loss)) if len(loss)>1 else np.nan
                    return dict(**common, setting=label, prediction=version, tvd=loss.mean(),
                                mae=2*loss.mean()/truth.shape[1], tvd_median=np.median(loss),
                                delta_global=paired.mean(), paired_se=se,
                                delta_own=(loss-own_loss).mean(), fraction_better_global=np.mean(loss<global_loss))
                if stage == "core":
                    results.extend([score("global","single",global_loss),score("station_history","single",own_loss)])
                for spec in specs(weekday, stage):
                    if (weekend, spec) not in memberships:
                        continue
                    left, right = memberships[weekday,spec], memberships[weekend,spec]
                    used = (left,right) if target == "joint48" else (left if name=="weekday" else right,)
                    for version in (("hard","soft") if spec.method == "fcm" else ("hard",)):
                        us = [np.eye(spec.k)[u.argmax(axis=1)] if version=="hard" else u for u in used]
                        m = spec.parameter if version=="soft" else 1
                        parts = list(zip(y, us))
                        pred, centers = predict(parts, m)
                        loss = losses(pred[take], truth)
                        row = score(spec.key, version, loss)
                        if target == "joint48":
                            ids = f.index[take]
                            per_station.append(pd.DataFrame(dict(**pool, route=route, setting=spec.key,
                                prediction=version, station_id=ids, tvd=loss, global_tvd=global_loss,
                                own_tvd=own_loss)))
                            rng = np.random.default_rng(421)
                            null = []
                            for repeat in range(100):
                                perm = rng.permutation(len(f))
                                placebo, _ = predict([(v, u[perm]) for v,u in parts], m)
                                null.append(losses(placebo[take],truth).mean())
                            permutations.append(pd.DataFrame(dict(**pool, route=route, setting=spec.key,
                                prediction=version, draw=np.arange(len(null)), tvd=null)))
                            row.update(random_tvd_mean=np.mean(null),random_tvd_p05=np.quantile(null,.05),
                                       random_tvd_p95=np.quantile(null,.95))
                        results.append(row)
                        for j, c in enumerate(centers):
                            prototypes_out.append(pd.DataFrame(c, columns=[f"h{h:02d}" for h in range(24)]).assign(
                                **pool, route=route, target=target, part=j, setting=spec.key, prediction=version,
                                cluster=np.arange(1,len(c)+1)))
        print(stage, policy, cohort, len(f), flush=True)
    write(f"future_{stage}.csv", pd.DataFrame(results))
    write(f"future_random_{stage}.csv.gz", pd.concat(permutations))
    write(f"early_memberships_{stage}.csv.gz", pd.concat(states))
    write(f"early_templates_{stage}.csv.gz", pd.concat(prototypes_out))
    write(f"future_loss_{stage}.csv.gz", pd.concat(per_station))
    if supports:
        write("future_eligibility.csv.gz", pd.concat(supports))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for stage, alternative in stages():
            run(stage, alternative)
