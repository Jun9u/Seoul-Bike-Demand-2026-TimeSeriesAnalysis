"""Korean figures for the slide deck: data, EDA, clusters and the experiment timeline."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, pacf

from eda_panel import FIGURES, ROOT
from forecast_figures import INK, MUTED, style

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
MORNING, EVENING = "#6a4ce2", "#008a17"
METRICS = ROOT / "results/metrics"
HOURLY = ROOT / "data/processed/hourly"
WINDOW = ("2024-07-30 00:00", "2024-10-21 23:00")
SPLITS = [("학습", "2023.07–2024.12 (18개월)", 0, 18), ("검증", "2025.01–06", 18, 24),
          ("테스트", "2025.07–2026.06", 24, 36)]
SHADE = {"학습": "#f2f2f2", "검증": "#e4effc", "테스트": "#fdebe1"}
THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")
DAYS = ["월", "화", "수", "목", "금", "토", "일"]


def save(fig, name):
    fig.savefig(FIGURES / f"deck_{name}.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def monthly():
    c = pd.read_csv(ROOT / "data/metadata/coverage.csv", dtype={"period": str})
    if len(c) != 36 or c.parquet_rentals.sum() != 121_613_389:
        raise ValueError("monthly totals changed")
    y = c.parquet_rentals.to_numpy() / 1e4
    fig, ax = plt.subplots(figsize=(12, 4.2))
    top = y.max() * 1.25
    for name, period, a, b in SPLITS:
        ax.axvspan(a - 0.5, b - 0.5, color=SHADE[name], lw=0, zorder=0)
        ax.text((a + b - 1) / 2, top * 0.985, f"{name}  {period}", ha="center", va="top", fontsize=11,
                fontweight="bold")
    gap = int(np.flatnonzero(c.period == "202502")[0])
    colors = [GRAY if i == gap else BLUE for i in range(36)]
    ax.bar(np.arange(36), y, width=0.72, color=colors, zorder=2)
    hi, lo = int(np.argmax(y[:18])), int(np.argmin(y[:18]))
    for i, text in ((hi, "2023.10 최대 529만 건"), (lo, "2024.01 최저\n198만 건")):
        ax.annotate(text, (i, y[i]), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9.5, color=MUTED)
    ax.annotate("2025.02\n17–28일 자료 없음", (gap, y[gap]), xytext=(gap + 0.5, 420), ha="center", va="bottom",
                fontsize=9.5, color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ticks = list(range(0, 36, 3))
    ax.set_xticks(ticks, [f"{c.period[i][2:4]}.{c.period[i][4:]}" for i in ticks])
    ax.set_xlim(-0.7, 35.7)
    ax.set_ylim(0, top)
    ax.set_ylabel("월 대여건수 (만 건)")
    ax.grid(axis="x", visible=False)
    save(fig, "monthly")


def pattern():
    h = pd.read_csv(METRICS / "eda/hourly.csv").query("series == 'city' and policy == 'recorded'")
    w = pd.read_csv(METRICS / "eda/weekday.csv").query("series == 'city'").sort_values("weekday")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for daytype, label, color in (("weekday", "평일", BLUE), ("weekend", "주말", ORANGE)):
        d = h[h.daytype == daytype].sort_values("hour")
        a.plot(d.hour, d["mean"], color=color, marker="o", ms=3.5, label=label)
    a.legend(loc="upper left", fontsize=11)
    wd = h[h.daytype == "weekday"].set_index("hour")["mean"]
    for hour in (8, 18):
        a.annotate(f"{hour:02d}시 {wd[hour]:,.0f}건", (hour, wd[hour]), xytext=(0, 7), textcoords="offset points",
                   ha="center", fontsize=9.5, color=MUTED)
    a.set_title("시간대별 평균 대여건수 (서울 전체)", loc="left", fontsize=12)
    a.set_xticks(range(0, 24, 3), [f"{x:02d}시" for x in range(0, 24, 3)])
    a.set_xlim(-0.5, 23.5)
    a.set_ylim(0, wd.max() * 1.15)
    a.yaxis.set_major_formatter(THOUSANDS)
    a.set_ylabel("시간당 대여 (건)")
    v = w.mean_recorded_daily.to_numpy() / 1e4
    b.bar(DAYS, v, color=[BLUE] * 5 + [ORANGE] * 2, width=0.65)
    for i, x in enumerate(v):
        b.text(i, x + 0.15, f"{x:.1f}", ha="center", va="bottom", fontsize=9.5, color=MUTED)
    b.set_title("요일별 하루 평균 대여건수 (만 건)", loc="left", fontsize=12)
    b.set_ylim(0, v.max() * 1.15)
    b.grid(axis="x", visible=False)
    fig.subplots_adjust(wspace=0.22)
    save(fig, "pattern")


def city_series():
    d = pd.concat([pd.read_parquet(HOURLY / f"{m}.parquet") for m in ("202407", "202408", "202409", "202410")])
    s = d.groupby("timestamp").rentals.sum().reindex(pd.date_range(*WINDOW, freq="h"))
    if len(s) != 2016 or s.isna().any():
        raise ValueError("city window is not complete")
    return s.astype(float)


def mstl(x, ref):
    fit = MSTL(x, periods=(24, 168), stl_kwargs={"robust": True}).fit()
    resid = np.asarray(fit.resid)
    seasonal = np.asarray(fit.seasonal)
    strength = [max(0.0, 1 - np.var(resid) / np.var(resid + seasonal[:, j])) for j in range(2)]
    if not np.allclose(strength, [ref.daily_strength, ref.weekly_strength], atol=1e-6):
        raise ValueError(f"MSTL strength differs from EDA: {strength}")
    rows = [("원계열", x.to_numpy(), INK), ("추세", np.asarray(fit.trend), INK),
            (f"일간 계절성 (24시간)  강도 {strength[0]:.2f}", seasonal[:, 0], BLUE),
            (f"주간 계절성 (168시간)  강도 {strength[1]:.2f}", seasonal[:, 1], ORANGE)]
    fig, axes = plt.subplots(4, 1, figsize=(12, 6.6), sharex=True)
    for ax, (title, values, color) in zip(axes, rows):
        ax.plot(x.index, values, color=color, lw=0.8 if "계절" in title or title == "원계열" else 2)
        ax.set_title(title, loc="left", fontsize=11, pad=3)
        ax.yaxis.set_major_formatter(THOUSANDS)
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m.%d"))
    fig.subplots_adjust(hspace=0.45)
    save(fig, "mstl")
    return strength


def correlogram(x, ref):
    lags = 200
    ac = acf(x, nlags=lags, fft=True)
    pc = pacf(x, nlags=lags, method="ldbiased")
    dc = acf(x.diff(24).dropna(), nlags=lags, fft=True)
    if not np.allclose([ac[24], pc[24], ac[168]], [ref.acf_24, ref.pacf_24, ref.acf_168], atol=1e-6):
        raise ValueError("ACF differs from EDA")
    band = 1.96 / np.sqrt(len(x))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
    k = np.arange(1, lags + 1)
    seasonal = k % 24 == 0
    for ax, values, title in zip(axes, (ac, pc, dc), ("ACF (원계열)", "PACF (원계열)", "ACF (24시간 차분 후)")):
        v = values[1:]
        ax.vlines(k[~seasonal], 0, v[~seasonal], color=GRAY, lw=1)
        ax.vlines(k[seasonal], 0, v[seasonal], color=BLUE, lw=2.2)
        ax.axhspan(-band, band, color="#e4effc", lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168, 192])
        ax.set_xlabel("시차 (시간)")
        ax.grid(axis="x", visible=False)
    for lag in (24, 168):
        axes[0].annotate(f"{ac[lag]:.2f}", (lag, ac[lag]), xytext=(0, 4), textcoords="offset points",
                         ha="center", fontsize=9.5, color=INK)
        axes[2].annotate(f"{dc[lag]:.2f}", (lag, dc[lag]), xytext=(0, 4 if dc[lag] >= 0 else -13),
                         textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    axes[1].annotate(f"24시간 {pc[24]:.2f}", (24, pc[24]), xytext=(6, 18), textcoords="offset points",
                     fontsize=9.5, color=INK)
    axes[0].set_ylim(-0.6, 1.05)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "acf")
    return ac, pc, dc


def clusters():
    p = pd.read_csv(METRICS / "missing_sensitivity/cluster_profiles.csv").query(
        "policy == 'active_zero' and space == 'A48' and k == 2")
    labels = pd.read_csv(METRICS / "missing_sensitivity/labels.csv.gz").query(
        "window == 'full' and space == 'A48' and k == 2")
    n = labels.active_zero.value_counts()
    share = {c: g.sort_values("bin").mean_share.to_numpy() * 100 for c, g in p.groupby("cluster")}
    morning = min(share, key=lambda c: np.argmax(share[c][:24]))
    names = {morning: ("아침 집중형", MORNING)}
    names.update({c: ("저녁 집중형", EVENING) for c in share if c != morning})
    if [int(np.argmax(share[c][:24])) for c in sorted(share, key=lambda c: c != morning)] != [8, 18]:
        raise ValueError("weekday peaks are not 08 and 18")
    if (n[morning], n.drop(morning).iloc[0]) != (804, 1134):
        raise ValueError(f"cluster sizes changed: {n.to_dict()}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, part, title in zip(axes, (slice(0, 24), slice(24, 48)), ("평일 24시간", "주말 24시간")):
        for c, (name, color) in names.items():
            v = share[c][part]
            ax.plot(range(24), v, color=color, marker="o", ms=3.5, label=f"{name} ({n[c]:,}곳)")
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xticks(range(0, 24, 3), [f"{x:02d}시" for x in range(0, 24, 3)])
        ax.set_xlim(-0.5, 23.5)
    axes[0].set_ylabel("48개 칸 합계 대비 비중 (%)")
    axes[1].legend(loc="upper left", fontsize=11)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "clusters")
    return {names[c][0]: (int(n[c]), int(np.argmax(share[c][:24])), int(np.argmax(share[c][24:]))) for c in share}


def timeline():
    t = pd.Timestamp
    rows = [
        ("데이터 구분", [(t("2023-07-01"), t("2025-01-01"), "학습 2023.07–2024.12 (550일)", "#d9d9d9"),
                       (t("2025-01-01"), t("2025-07-01"), "검증 181일", "#b6d5f8"),
                       (t("2025-07-01"), t("2026-07-01"), "테스트 365일", "#fbd0b9")]),
        ("검증 단계", [(t("2024-11-06"), t("2025-01-01"), "추정 56일", "#666666"),
                    (t("2025-01-01"), t("2025-07-01"), "매일 00시 예측", "#84b9f3")]),
        ("테스트 단계", [(t("2025-05-06"), t("2025-07-01"), "추정 56일", "#666666"),
                     (t("2025-07-01"), t("2026-07-01"), "매일 00시 예측 (모수 고정)", "#f8a77d")]),
    ]
    fig, ax = plt.subplots(figsize=(12, 3.4))
    for i, (name, bars) in enumerate(rows):
        y = len(rows) - 1 - i
        for a, b, text, color in bars:
            ax.barh(y, b - a, left=a, height=0.56, color=color, edgecolor="white", lw=1)
            if color == "#666666":
                ax.text(a - pd.Timedelta(days=8), y, text, ha="right", va="center", fontsize=10, color=INK)
                continue
            mid = t("2025-05-01") if a == t("2025-01-01") else a + (b - a) / 2
            ax.text(mid, y, text, ha="center", va="center", fontsize=10, color=INK)
    ax.fill_betweenx([0.62, 2.45], t("2025-02-17"), t("2025-03-01"), color="#dc3c3d", alpha=0.7, lw=0)
    ax.annotate("서울 전체 자료 누락\n2025.02.17–28 (평가 제외)", (t("2025-02-23"), 2.3), xytext=(t("2025-03-20"), 2.62),
                fontsize=9.5, color="#b12c2d", va="center", arrowprops={"arrowstyle": "-", "color": "#b12c2d", "lw": 0.8})
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ticks = pd.date_range("2023-07-01", "2026-07-01", freq="6MS")
    ax.set_xticks(ticks, [d.strftime("%y.%m") for d in ticks])
    ax.set_xlim(t("2023-06-15"), t("2026-07-15"))
    ax.set_ylim(-0.5, 2.9)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK)
    save(fig, "timeline")


def residual_acf(sid="1011"):
    r = np.load(ROOT / f"data/processed/forecasting/resid_{sid}.npy")
    lags = 200
    ac = acf(r, nlags=lags, fft=True)[1:]
    k = np.arange(1, lags + 1)
    seasonal = k % 24 == 0
    band = 1.96 / np.sqrt(len(r))
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.vlines(k[~seasonal], 0, ac[~seasonal], color=GRAY, lw=1)
    ax.vlines(k[seasonal], 0, ac[seasonal], color=BLUE, lw=2.2)
    ax.axhspan(-band, band, color="#e4effc", lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.annotate(f"168시간 {ac[167]:.2f}", (168, ac[167]), xytext=(6, 4), textcoords="offset points", fontsize=10)
    ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168, 192])
    ax.set_xlabel("시차 (시간)")
    ax.set_title(f"{sid}번 대여소 SARIMA(1,0,0)(1,1,1)₂₄ 잔차의 ACF (추정 구간 2025.05.06–06.30)", loc="left", fontsize=12)
    ax.grid(axis="x", visible=False)
    save(fig, "resid_acf")
    return ac[23], ac[167]


def station_map():
    labels = pd.read_csv(METRICS / "missing_sensitivity/labels.csv.gz", dtype={"station_id": str}).query(
        "window == 'full' and space == 'A48' and k == 2")[["station_id", "active_zero"]]
    snap = pd.read_parquet(ROOT / "data/metadata/station_snapshots.parquet").query("period == '202412'")
    snap = snap.assign(station_id=snap["대여소번호"].astype(str), lat=snap["위도"].astype(float), lon=snap["경도"].astype(float))
    d = labels.merge(snap[["station_id", "lat", "lon"]], on="station_id", how="inner")
    if len(d) != len(labels):
        raise ValueError(f"{len(labels) - len(d)} stations without Dec 2024 coordinates")
    sample = pd.read_csv(METRICS / "forecasting/sample.csv", dtype={"station_id": str}).query("in_sample")
    peak = {c: g for c, g in d.groupby("active_zero")}
    morning = min(peak, key=lambda c: len(peak[c]))
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    for c, g in peak.items():
        name, color = ("아침 집중형", MORNING) if c == morning else ("저녁 집중형", EVENING)
        ax.scatter(g.lon, g.lat, s=7, color=color, alpha=0.55, lw=0, label=f"{name} ({len(g):,}곳)")
    s = d[d.station_id.isin(sample.station_id)]
    ax.scatter(s.lon, s.lat, s=38, facecolor="none", edgecolor=INK, lw=1, label=f"예측 표본 ({len(s)}곳)")
    ax.set_aspect(1 / np.cos(np.radians(37.55)))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", fontsize=10.5, markerscale=2, frameon=True, facecolor="white", edgecolor="#c2c2c2", framealpha=0.95)
    save(fig, "map")
    return len(d), len(s)


def results_without_titles():
    """Same result figures as forecast_figures.py, without the title band (the slide carries the title)."""
    import forecast_figures as ff

    def band(fig, title, sub=None, bottom=0.6, wspace=0.12, hspace=None):
        h = fig.get_figheight()
        fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.4 / h, bottom=bottom / h, wspace=wspace, hspace=hspace)

    ff.headline = band
    ff.finish = lambda fig, name: save(fig, f"result_{name}")
    ff.main()


def main():
    style()
    print("residual ACF 24/168", np.round(residual_acf(), 3))
    print("map stations/sample", station_map())
    results_without_titles()
    style()
    ref = pd.read_csv(METRICS / "eda/seasonality.csv").set_index("series").loc["city"]
    x = city_series()
    monthly()
    pattern()
    print("MSTL strength", np.round(mstl(x, ref), 3))
    ac, pc, dc = correlogram(x, ref)
    print("ACF 24/168", round(ac[24], 3), round(ac[168], 3), "PACF 24", round(pc[24], 3),
          "diff ACF 24/168", round(dc[24], 3), round(dc[168], 3))
    print("clusters", clusters())
    timeline()


if __name__ == "__main__":
    main()
