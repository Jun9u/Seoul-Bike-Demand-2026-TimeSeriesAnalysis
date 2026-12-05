"""Figures that replace tables in the slide deck (second revision)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_panel import FIGURES, ROOT
from forecast_figures import INK, MUTED, style

BLUE, GRAY, LIGHT = "#257de0", "#9a9a9a", "#c9ddf5"
METRICS = ROOT / "results/metrics/forecasting"


def save(fig, name):
    fig.savefig(FIGURES / f"deck_{name}.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def funnel():
    rows = [("36개월 전체 대여소 ID", 2936, ""),
            ("학습 기간에 한 번이라도 관측", 2845, "대여량 100%"),
            ("지속 운영 조건 충족 (분석 대상)", 2511, "대여량 94.8%"),
            ("48칸 프로필 조건 (군집, 예측 공통)", 1938, ""),
            ("예측 비교 표본", 120, "")]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    y = np.arange(len(rows))[::-1]
    for yi, (label, n, extra) in zip(y, rows):
        color = BLUE if n == 2511 else LIGHT
        ax.barh(yi, n, height=0.62, color=color)
        ax.text(n + 40, yi, f"{n:,}곳" + (f"   ({extra})" if extra else ""), va="center", fontsize=11, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK)
    ax.set_xlim(0, 3900)
    ax.xaxis.set_visible(False)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    save(fig, "funnel")


def missing():
    names = ["관측 기록만", "고립 1시간\n공백만 0", "운영 정황일\n공백 0 (채택)"]
    share = [56.32, 62.55, 99.29]
    mean = [3.409, 3.069, 1.933]
    colors = [LIGHT, LIGHT, BLUE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for ax, v, fmt, title, top in ((a, share, "{:.1f}%", "사용 가능한 시간 비율", 115),
                                   (b, mean, "{:.2f}건", "시간당 평균 대여", 4.0)):
        ax.bar(range(3), v, color=colors, width=0.6)
        for i, x in enumerate(v):
            ax.text(i, x + top * 0.02, fmt.format(x), ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(range(3), names, fontsize=10)
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.yaxis.set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(False)
    fig.tight_layout(w_pad=3)
    save(fig, "missing")


def sample_split():
    rows = [("학습", 1032805, 600731, 3264), ("검증", 290867, 210157, 37632), ("테스트", 635984, 440632, 9624)]
    parts = [("기록 있음", BLUE), ("빈 시간 → 0건", LIGHT), ("결측", "#e0603a")]
    fig, ax = plt.subplots(figsize=(8.6, 2.5))
    for yi, (name, *v) in zip([2, 1, 0], rows):
        total = sum(v)
        left = 0
        for x, (label, color) in zip(v, parts):
            w = x / total * 100
            ax.barh(yi, w, left=left, height=0.6, color=color, label=label if yi == 2 else None,
                    edgecolor="white", lw=1.5)
            if w > 6:
                ax.text(left + w / 2, yi, f"{w:.1f}%", ha="center", va="center", fontsize=10.5,
                        color="white" if color != LIGHT else INK)
            left += w
        ax.text(101, yi, f"{total:,}", va="center", fontsize=10, color=MUTED)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=11.5, labelcolor=INK)
    ax.set_xlim(0, 112)
    ax.xaxis.set_visible(False)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.text(101, 2.55, "대여소 × 시간", fontsize=9.5, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.3), ncol=3, fontsize=10.5)
    save(fig, "sample_split")


def coefficients():
    c = pd.read_csv(METRICS / "test_coefficients.csv")
    cols = [("phi1", "φ₁ (1시간 전 AR)"), ("Phi1", "Φ₁ (24시간 전 계절 AR)"), ("Theta1", "Θ₁ (24시간 전 계절 MA)")]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 3.9), sharex=True)
    rng = np.random.default_rng(1)
    for ax, (col, label) in zip(axes, cols):
        v = c[col].to_numpy()
        ax.scatter(v, rng.uniform(-0.25, 0.25, len(v)), s=12, color=BLUE, alpha=0.45, lw=0)
        med = np.median(v)
        ax.plot([med, med], [-0.38, 0.38], color=INK, lw=2)
        ax.text(med, 0.48, f"중앙값 {med:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_ylim(-0.5, 0.95)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10.5, color=INK)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=MUTED, lw=0.8)
    axes[-1].set_xlim(-1.1, 0.6)
    axes[-1].set_xlabel("추정값 (점 하나 = 대여소 하나, 120곳)")
    fig.tight_layout(h_pad=0.4)
    save(fig, "coef")
    return {k: round(float(np.median(c[k])), 3) for k, _ in cols}


def validation():
    s = pd.read_csv(METRICS / "validation_summary.csv")
    s = s[s.cluster == "all"].set_index("model").rel_mae
    groups = [("Naive", ["naive"], "naive"), ("Seasonal Naive 24", ["snaive24"], "snaive24"),
              ("Seasonal Naive 168", ["snaive168"], "snaive168"),
              ("Holt-Winters (2개)", ["hw24", "hw168"], "hw24"),
              ("ARIMA (16개)", [m for m in s.index if m.startswith("arima")], "arima_203"),
              ("SARIMA (6개)", [m for m in s.index if m.startswith("sarima")], "sarima_100_111_24")]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for yi, (label, models, pick) in zip(range(len(groups))[::-1], groups):
        v = s[models]
        ax.scatter(v, [yi] * len(v), s=36, facecolor="white", edgecolor=GRAY, lw=1.2, zorder=2)
        ax.scatter([s[pick]], [yi], s=70, color=BLUE, zorder=3)
        ax.text(s[pick], yi + 0.3, f"{s[pick]:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.axvline(1, color=MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(groups))[::-1], [g[0] for g in groups])
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK)
    ax.set_ylim(-0.6, len(groups) - 0.3)
    ax.set_xlabel("검증 기간 상대 MAE (1 = Seasonal Naive 168, 왼쪽일수록 정확)")
    ax.scatter([], [], s=70, color=BLUE, label="선택된 설정")
    ax.scatter([], [], s=36, facecolor="white", edgecolor=GRAY, lw=1.2, label="다른 후보")
    ax.legend(loc="lower right", fontsize=10)
    save(fig, "validation")


def main():
    style()
    funnel()
    missing()
    sample_split()
    print("coef medians", coefficients())
    validation()


if __name__ == "__main__":
    main()
