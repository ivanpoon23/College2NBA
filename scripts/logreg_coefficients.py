"""Refit the frozen logistic models on all of train.csv and save their coefficients.

    python scripts/logreg_coefficients.py
Writes results/tables/logreg_coefficients.csv and figures/logreg_coefficients.png.
test.csv is never loaded.

Numeric inputs (missing-value indicators included) are standardized inside the
pipeline, so a coefficient is the change in log-odds for a one-standard-deviation
increase. The position columns (pos_G, pos_F, pos_C) are one-hot and not scaled.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import models  # noqa: E402
from src.data import TARGET, load_train  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FIG = ROOT / "figures"
TABLE = ROOT / "results" / "tables" / "logreg_coefficients.csv"
TOP_N = 15
MODEL_C = {"logreg_stats": models.C_LOGREG_STATS,
           "logreg_stats_pick": models.C_LOGREG_STATS_PICK}
LABELS = {"logreg_stats": "Stats only", "logreg_stats_pick": "Stats + pick"}


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _clean(name):
    """'num__missingindicator_obpm' -> 'obpm_missing', 'cat__pos_G' -> 'pos_G'."""
    name = name.split("__", 1)[-1]
    if name.startswith("missingindicator_"):
        return name[len("missingindicator_"):] + "_missing"
    return name


def coefficients(df):
    parts = []
    for name, C in MODEL_C.items():
        spec = models.MODELS[name]
        pipe = spec.make_pipeline().fit(df[spec.features], df[TARGET].to_numpy())
        clf = pipe.named_steps["clf"]
        t = pd.DataFrame({
            "model": name, "C": C,
            "feature": [_clean(n) for n in pipe.named_steps["prep"].get_feature_names_out()],
            "coef": clf.coef_.ravel(),
        })
        t["abs_coef"] = t.coef.abs()
        t["odds_ratio"] = np.exp(t.coef)
        t = t.sort_values("abs_coef", ascending=False)
        t["rank"] = np.arange(1, len(t) + 1)
        intercept = {"model": name, "C": C, "feature": "(intercept)",
                     "coef": float(clf.intercept_[0]), "rank": 0}
        parts += [pd.DataFrame([intercept]), t]
    cols = ["model", "C", "rank", "feature", "coef", "abs_coef", "odds_ratio"]
    return pd.concat(parts, ignore_index=True)[cols]


def plot(table):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), dpi=200)
    for ax, name in zip(axes, MODEL_C):
        t = table[(table.model == name) & table["rank"].between(1, TOP_N)].iloc[::-1]
        ax.barh(t.feature, t.coef, height=0.7, edgecolor="white", linewidth=1,
                color=[BLUE if v > 0 else ORANGE for v in t.coef])
        ax.axvline(0, color=MUTED, lw=1)
        lim = t.coef.abs().max() * 1.15
        ax.set_xlim(-lim, lim)
        _style(ax)
        ax.set_title(f"{LABELS[name]} (C = {MODEL_C[name]:.3g})", loc="left", color=INK,
                     fontsize=10)
        ax.set_xlabel("Change in log-odds per 1 SD", color=INK, fontsize=9)
    fig.suptitle(f"Top {TOP_N} standardized logistic regression coefficients "
                 "(fit on 2010–2020 classes)", x=0.01, ha="left", color=INK, fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    fig.legend(handles, ["Raises chance of a 3rd season", "Lowers it"], loc="lower center",
               ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(FIG / "logreg_coefficients.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table = coefficients(load_train())
    table.to_csv(TABLE, index=False)
    plot(table)
    for name in MODEL_C:
        t = table[(table.model == name) & table["rank"].between(1, TOP_N)]
        print(f"\n{name}")
        print(t[["rank", "feature", "coef", "odds_ratio"]].round(4).to_string(index=False))
    print("\nwritten: results/tables/logreg_coefficients.csv, figures/logreg_coefficients.png")
