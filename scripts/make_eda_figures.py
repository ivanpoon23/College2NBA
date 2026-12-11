"""Exploratory figures for the report, from the TRAINING set only (2010-2020).

    python scripts/make_eda_figures.py
Writes figures/base_rate_by_year_round.png and figures/base_rate_by_pick.png.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import TARGET, load_train  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FIG = ROOT / "figures"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def by_year_round(df):
    g = df.groupby(["draft_year", "round"])[TARGET].agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    for rnd, color in ((1, BLUE), (2, ORANGE)):
        s = g[g["round"] == rnd]
        ax.plot(s.draft_year, s["mean"], color=color, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"Round {rnd}", (s.draft_year.iloc[-1], s["mean"].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    overall = df.groupby("draft_year")[TARGET].mean()
    ax.plot(overall.index, overall.values, color=MUTED, lw=1, ls="--")
    ax.annotate("All picks", (overall.index[-1], overall.values[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=MUTED, fontsize=9)
    _style(ax)
    ax.set_xticks(sorted(df.draft_year.unique()))
    ax.set_xlim(df.draft_year.min() - 0.4, df.draft_year.max() + 1.4)
    ax.set_xlabel("Draft year", color=INK)
    ax.set_ylabel("Share still in the NBA in season 3", color=INK)
    ax.set_title("Base rate by draft year and round (training classes 2010–2020)",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "base_rate_by_year_round.png")
    plt.close(fig)


def by_pick(df):
    bins = np.arange(0, 61, 5)
    labels = [f"{a + 1}–{a + 5}" for a in bins[:-1]]
    d = df.assign(pick_bin=np.digitize(df["pick"], bins[1:], right=True))
    g = d.groupby("pick_bin")[TARGET].agg(["mean", "size"]).reindex(range(12))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    colors = [BLUE if i < 6 else ORANGE for i in range(12)]
    ax.bar(range(12), g["mean"], width=0.8, color=colors, edgecolor="white", linewidth=2)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, m + 0.02, f"{m:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.text(i, 0.03, f"n={n}", ha="center", va="bottom", fontsize=7, color="white")
    _style(ax)
    ax.set_xticks(range(12), labels, fontsize=8)
    ax.set_xlabel("Pick (groups of 5); blue = round 1, orange = round 2", color=INK)
    ax.set_ylabel("Share still in the NBA in season 3", color=INK)
    ax.set_title("Base rate by draft pick (training classes 2010–2020)", loc="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "base_rate_by_pick.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    df = load_train()
    by_year_round(df)
    by_pick(df)
    print("figures written to figures/")
