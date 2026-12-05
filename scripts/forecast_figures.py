"""Presentation figures for the test-year forecast comparison (Korean labels)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_panel import FIGURES
from forecast_run import LOCAL, OUT, START

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"sarima_global": "#257de0", "hw_global": "#f47230", "snaive168": "#00b894", "y": INK}
LABEL = {"naive": "Naive", "snaive24": "Seasonal Naive 24", "snaive168": "Seasonal Naive 168",
         "hw_global": "Holt-Winters", "arima_global": "ARIMA(2,0,3)", "sarima_global": "SARIMA(1,0,0)(1,1,1)₂₄",
         "sarima_aicc": "SARIMA (대여소별 AICc)"}
CLUSTER = {1: "아침 집중형", 2: "저녁 집중형"}
PERIOD = "테스트 2025.07–2026.06 · 표본 120곳 · 매일 00시에 다음 24시간 예측"


def style():
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def finish(fig, name):
    fig.savefig(FIGURES / f"forecast_{name}.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def headline(fig, title, sub=PERIOD, bottom=0.6, wspace=0.12, hspace=None):
    """Title band of fixed height in inches; axes start right below it."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.05 / h, title, ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.01, 1 - 0.40 / h, sub, ha="left", va="top", color=MUTED, fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.0 / h, bottom=bottom / h, wspace=wspace, hspace=hspace)


def models(score, sample):
    """Mean relative MAE with a station bootstrap 95% interval, overall and by cluster."""
    order = ["sarima_aicc", "sarima_global", "hw_global", "snaive168", "snaive24", "naive", "arima_global"]
    rel = score.pivot(index="station_id", columns="model", values="rel_mae")[order]
    cluster = sample.set_index("station_id").cluster.reindex(rel.index)
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True, sharex=True)
    for ax, (title, keep) in zip(axes, [("전체", slice(None)), (CLUSTER[1], cluster.eq(1)),
                                        (CLUSTER[2], cluster.eq(2))]):
        sub = rel[keep]
        boot = rng.choice(len(sub), (5000, len(sub)))
        lo, hi = np.quantile(sub.to_numpy()[boot].mean(axis=1), [.025, .975], axis=0)
        for i, m in enumerate(order):
            c = COLOR.get(m, MUTED)
            ax.plot([lo[i], hi[i]], [i, i], color=c, lw=2.5, solid_capstyle="round")
            ax.plot(sub[m].mean(), i, "o", ms=9, color=c, mec="white", mew=2)
            ax.text(hi[i] + 0.012, i, f"{sub[m].mean():.3f}", va="center", fontsize=10, color=INK)
        ax.axvline(1, color=AXIS, lw=1.2, zorder=0)
        ax.set_title(f"{title} ({len(sub)}곳)", loc="left", fontweight="bold", fontsize=12)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [LABEL[m] for m in order])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.8, 1.32)
    headline(fig, "SARIMA와 Holt-Winters가 기준 모델보다 약 9% 정확하다", bottom=0.75)
    fig.text(0.5, 0.02, "상대 MAE (Seasonal Naive 168 = 1, 낮을수록 정확) · 점: 평균, 막대: 대여소 부트스트랩 95% 구간",
             ha="center", color=MUTED, fontsize=10.5)
    finish(fig, "models")


def by_hour(by_h):
    keys = ["snaive168", "hw_global", "sarima_global"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, c in zip(axes, (1, 2)):
        g = by_h[by_h.cluster.eq(c)].sort_values("h")
        hour = g.h - 1
        for m in keys:
            ax.plot(hour, g[m], color=COLOR[m], marker="o", ms=4, label=LABEL[m])
        ax.axvspan(6.5, 8.5, color=GRID, zorder=0)
        ax.set_title(CLUSTER[c], loc="left", fontweight="bold", fontsize=12)
        ax.set_xticks(range(0, 24, 3), [f"{h}시" for h in range(0, 24, 3)])
        ax.set_xlim(-0.5, 23.5)
        ax.set_xlabel("예측 대상 시각")
    axes[0].set_ylabel("MAE (건/시간)")
    axes[0].legend(loc="upper left", fontsize=9.5)
    headline(fig, "아침 출근 첨두(07–08시)에서만 지난주 같은 시각을 쓰는 Seasonal Naive 168이 가장 정확하다",
             PERIOD + " · 음영: 07–08시")
    finish(fig, "by_hour")


def ratio(table, by):
    """Pool cluster means back to total absolute error, then divide by Seasonal Naive 168."""
    cols = ["sarima_global", "hw_global", "snaive24", "snaive168"]
    total = table[cols].mul(table.n, axis=0).groupby(table[by]).sum()
    return total.div(total.snaive168, axis=0)


def by_month(month):
    order = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
    r = ratio(month, "month").reindex(order)
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axvspan(4.5, 7.5, color=GRID, zorder=0)
    ax.axhline(1, color=AXIS, lw=1.2)
    for m in ("sarima_global", "hw_global"):
        ax.plot(x, r[m], color=COLOR[m], marker="o", ms=6, mec="white", mew=1.5)
        ax.annotate(LABEL[m], (x[-1], r[m].iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=10)
    ax.text(0, 1.01, "Seasonal Naive 168", color=MUTED, fontsize=9.5, va="bottom")
    ax.text(6, 0.81, "12–2월", ha="center", color=MUTED, fontsize=10)
    ax.set_xticks(x, [f"{'26' if m < 7 else '25'}.{m:02d}" for m in order])
    ax.set_xlim(-0.4, 13.6)
    ax.set_ylabel("상대 MAE (낮을수록 정확)")
    ax.grid(axis="x", visible=False)
    headline(fig, "SARIMA는 겨울에 기준 모델보다 나빠진다 — 5–6월에 추정한 계절 패턴이 고정되기 때문",
             PERIOD + " · 두 군집 합산")
    finish(fig, "by_month")


def by_daytype(day):
    names = {"weekday": "평일", "weekend": "주말", "holiday": "공휴일"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    w = 0.36
    for ax, c in zip(axes, (1, 2)):
        r = ratio(day[day.cluster.eq(c)], "day_type").reindex(list(names))
        x = np.arange(3)
        for k, m in enumerate(("sarima_global", "hw_global")):
            bars = ax.bar(x + (k - 0.5) * w, r[m], w - 0.03, color=COLOR[m], label=LABEL[m])
            ax.bar_label(bars, fmt="%.2f", fontsize=9.5, padding=2)
        ax.axhline(1, color=INK, lw=1, ls=(0, (4, 3)))
        ax.set_xticks(x, list(names.values()))
        ax.set_title(CLUSTER[c], loc="left", fontweight="bold", fontsize=12)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.25)
    axes[0].set_ylabel("상대 MAE (점선: Seasonal Naive 168)")
    axes[1].legend(loc="upper right", fontsize=9.5)
    headline(fig, "24시간 계절 모형은 주간 패턴이 없어 주말에 이점이 사라진다")
    finish(fig, "by_daytype")


def paired(score, sample):
    rel = score.pivot(index="station_id", columns="model", values="rel_mae")
    d = (rel.sarima_global - rel.hw_global).rename("d").to_frame().join(sample.set_index("station_id").cluster)
    paired_ci = pd.read_csv(OUT / "test_paired.csv").query("model == 'sarima_global' and versus == 'hw_global'")
    rng = np.random.default_rng(7)
    lo, hi = -0.25, 0.14
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color=INK, lw=1)
    for i, c in enumerate((1, 2)):
        v = d.d[d.cluster.eq(c)]
        x = i + rng.uniform(-0.16, 0.16, len(v))
        inside = v >= lo
        ax.scatter(x[inside], v[inside], s=24, color=MUTED, alpha=0.55, lw=0)
        if (~inside).any():
            ax.scatter(x[~inside], np.full((~inside).sum(), lo + 0.006), marker="v", s=30, color=MUTED)
            ax.text(i + 0.2, lo + 0.006, f"{(~inside).sum()}곳은 {lo} 미만", ha="left", va="center", color=MUTED,
                    fontsize=9)
        row = paired_ci[paired_ci.cluster.astype(str).eq(str(c))].iloc[0]
        ax.plot([i + 0.28, i + 0.28], [row.ci_low, row.ci_high], color=INK, lw=3, solid_capstyle="round")
        ax.plot(i + 0.28, row.mean_diff, "o", color=INK, ms=8, mec="white", mew=2)
        ax.annotate(f"평균 {row.mean_diff:+.3f}\n95% [{row.ci_low:+.3f}, {row.ci_high:+.3f}]\nSARIMA 우세 {row.wins:.0%}",
                    (i + 0.28, row.mean_diff), xytext=(12, 0), textcoords="offset points", va="center",
                    fontsize=9.5, linespacing=1.4)
    ax.set_xticks([0, 1], [f"{CLUSTER[1]} (60곳)", f"{CLUSTER[2]} (60곳)"])
    ax.set_xlim(-0.75, 1.85)
    ax.set_ylim(lo, hi)
    ax.text(-0.72, 0.008, "↑ Holt-Winters가 더 정확", ha="left", va="bottom", color=MUTED, fontsize=9.5)
    ax.text(-0.72, -0.008, "↓ SARIMA가 더 정확", ha="left", va="top", color=MUTED, fontsize=9.5)
    ax.set_ylabel("상대 MAE 차이 (SARIMA - Holt-Winters)")
    ax.grid(axis="x", visible=False)
    headline(fig, "군집에 따라 더 나은 모델이 다르다",
             "대여소별 차이(점)와 평균 · 대여소 부트스트랩 95% 구간(검은 막대) · 테스트 1년")
    finish(fig, "paired")


def example(sid, weeks):
    panel = pd.read_parquet(LOCAL / "panel.parquet", columns=["station_id", "y"])
    y = panel[panel.station_id.eq(sid)].y.to_numpy()
    z = np.load(LOCAL / "test" / f"{sid}.npz")
    origins = z["origins"]
    days = START + pd.to_timedelta(origins, unit="h")
    fig, axes = plt.subplots(len(weeks), 1, figsize=(13, 3.3 * len(weeks)), sharey=False)
    for ax, (title, first) in zip(np.atleast_1d(axes), weeks):
        i = int(np.flatnonzero(days == pd.Timestamp(first))[0])
        t = np.arange(7 * 24)
        truth = y[origins[i]:origins[i] + 7 * 24]
        ax.plot(t, truth, color=INK, lw=1.4, label="실제")
        for m, key in (("sarima_global", "sarima_100_111_24"), ("hw_global", "hw24")):
            ax.plot(t, np.clip(z[key][i:i + 7].ravel(), 0, None), color=COLOR[m], lw=1.8, label=LABEL[m])
        for k in range(1, 7):
            ax.axvline(24 * k, color=AXIS, lw=0.8)
        dates = pd.date_range(first, periods=7)
        ax.set_xticks(24 * np.arange(7) + 12, [f"{d.month}/{d.day} ({'월화수목금토일'[d.dayofweek]})" for d in dates])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(0, 7 * 24)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
        ax.set_ylabel("대여건수/시간")
    np.atleast_1d(axes)[0].legend(loc="upper right", ncol=3, fontsize=9.5)
    headline(fig, f"예측 예시 — {sid}번 대여소 (아침 집중형, 이용량 상위)",
             "각 날짜 00시에 그날 24시간을 예측한 값을 이어 붙임 · 음수 예측은 0으로 표시", hspace=0.4)
    finish(fig, "example")


def main():
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(OUT / "sample.csv", dtype={"station_id": str})
    score = pd.read_csv(OUT / "test_scores.csv", dtype={"station_id": str})
    models(score, sample)
    by_hour(pd.read_csv(OUT / "test_by_h.csv"))
    by_month(pd.read_csv(OUT / "test_by_month.csv"))
    by_daytype(pd.read_csv(OUT / "test_by_day_type.csv"))
    paired(score, sample)
    example("1011", [("평일·주말: 2025.09.15–21", "2025-09-15"), ("겨울: 2026.01.12–18", "2026-01-12")])
    print(f"Wrote 6 figures to {FIGURES}")


if __name__ == "__main__":
    main()
