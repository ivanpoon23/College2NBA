"""Tune C for the logistic models and run the feature experiments (validation only).

    python scripts/tune_logreg.py
Writes results/tables/logreg_C_search.csv, results/tables/logreg_feature_experiments.csv
and figures/logreg_C_search.png. Every run uses fc_predict(save=False), so
results/oof/ keeps one file per registered model. test.csv is never loaded.
"""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import models  # noqa: E402
from src.cv import OOF_DIR, fc_predict  # noqa: E402
from src.data import FEATURES_PICK, FEATURES_STATS, load_train  # noqa: E402
from src.evaluate import compute_metrics, delong_test  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FIG = ROOT / "figures"
TABLES = ROOT / "results" / "tables"

C_GRID = np.logspace(-3, 2, 11)
TOL = 0.005       # prefer the smaller C when AUCs are within this of the best
KEEP_GAIN = 0.01  # keep a feature variant only if it beats its base by more than this

# Final-season per-40 columns that have a career per-40 version in FEATURES_STATS.
FINAL_PER40_WITH_CAREER = ["pts_per40", "trb_per40", "ast_per40", "stl_per40",
                           "blk_per40", "tov_per40"]
ADVANCED = ["per", "ts_pct", "usg_pct", "ast_pct", "trb_pct", "stl_pct", "blk_pct",
            "tov_pct", "ws_per_40", "obpm", "dbpm", "bpm", "fg3a_per_fga_pct",
            "fta_per_fga_pct"]
assert set(FINAL_PER40_WITH_CAREER + ADVANCED) <= set(FEATURES_STATS)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def score(make_pipeline, df, features):
    """Pooled out-of-fold metrics plus the mean per-year AUC, and the predictions."""
    oof = fc_predict(make_pipeline, df, features, "search", save=False)
    m = compute_metrics(oof.y_true, oof.y_prob)
    m["auc_year_mean"] = float(np.mean([compute_metrics(g.y_true, g.y_prob)["auc"]
                                        for _, g in oof.groupby("draft_year")]))
    return m, oof


def choose_c(g):
    """Smallest C whose pooled AUC is within TOL of the best."""
    return float(g.loc[g["auc"] >= g["auc"].max() - TOL, "C"].min())


def c_search(df):
    rows = []
    for name, features in (("logreg_stats", FEATURES_STATS),
                           ("logreg_stats_pick", FEATURES_PICK)):
        for C in C_GRID:
            m, _ = score(partial(models.make_logreg, features, C=C), df, features)
            rows.append({"model": name, "C": C, **m})
            print(f"{name:18s} C={C:<9.4g} auc={m['auc']:.4f}")
    table = pd.DataFrame(rows)
    chosen = {name: choose_c(g) for name, g in table.groupby("model")}
    table["best_auc"] = table.groupby("model")["auc"].transform("max")
    table["chosen"] = [np.isclose(c, chosen[n]) for n, c in zip(table.model, table.C)]
    table = table[["model", "C", "auc", "auc_year_mean", "accuracy", "brier", "log_loss",
                   "best_auc", "chosen"]]
    table.to_csv(TABLES / "logreg_C_search.csv", index=False)
    return table, chosen


def plot_c_search(table, chosen, pick_only_auc):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    for name, label, color in (("logreg_stats", "Stats only", ORANGE),
                               ("logreg_stats_pick", "Stats + pick", BLUE)):
        g = table[table.model == name]
        ax.plot(g.C, g.auc, color=color, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5)
        a = float(g.loc[g.chosen, "auc"].iloc[0])
        ax.plot([chosen[name]], [a], marker="o", ms=11, mfc="none", mec=INK, mew=1.5)
        ax.annotate(f"chosen C = {chosen[name]:.3g}", (chosen[name], a), xytext=(6, 12),
                    textcoords="offset points", color=INK, fontsize=8)
        ax.annotate(label, (g.C.iloc[-1], g.auc.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    if pick_only_auc is not None:
        ax.axhline(pick_only_auc, color=MUTED, lw=1, ls="--")
        ax.annotate(f"Pick only ({pick_only_auc:.3f})", (C_GRID[0], pick_only_auc),
                    xytext=(0, 5), textcoords="offset points", color=MUTED, fontsize=8)
    _style(ax)
    ax.set_xscale("log")
    ax.set_xlim(C_GRID[0] / 1.6, C_GRID[-1] * 8)
    ax.set_xlabel("C (inverse L2 regularization strength, log scale)", color=INK)
    ax.set_ylabel("Pooled out-of-fold AUC (2016–2020)", color=INK)
    ax.set_title("Validation AUC of logistic regression by C (forward-chained, 246 players)",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "logreg_C_search.png")
    plt.close(fig)


def feature_experiments(df, chosen):
    """Each variant is scored at its base model's chosen C and kept only if it gains > 0.01 AUC."""
    stats_career = [f for f in FEATURES_STATS if f not in FINAL_PER40_WITH_CAREER]
    stats_no_adv = [f for f in FEATURES_STATS if f not in ADVANCED]
    # (variant, base model, change, base features, variant factory, variant features)
    variants = [
        ("career_per40", "logreg_stats",
         "drop the 6 final-season per-40 stats that have career per-40 versions",
         FEATURES_STATS, partial(models.make_logreg, stats_career), stats_career),
        ("log_pick", "logreg_stats_pick", "log(pick) in place of pick",
         FEATURES_PICK, partial(models.make_logreg_log_pick, FEATURES_PICK), FEATURES_PICK),
        ("no_advanced", "logreg_stats", "drop the 14 advanced stats",
         FEATURES_STATS, partial(models.make_logreg, stats_no_adv), stats_no_adv),
    ]
    rows = []
    for name, base, change, base_feats, make_variant, feats in variants:
        C = chosen[base]
        mb, ob = score(partial(models.make_logreg, base_feats, C=C), df, base_feats)
        mv, ov = score(partial(make_variant, C=C), df, feats)
        _, _, _, p = delong_test(ob.y_true, ov.y_prob, ob.y_prob)
        # Sensitivity check: the variant's best AUC anywhere on the C grid.
        grid = [score(partial(make_variant, C=c), df, feats)[0]["auc"] for c in C_GRID]
        delta = mv["auc"] - mb["auc"]
        rows.append({
            "variant": name, "base_model": base, "change": change,
            "n_input_columns": len(feats), "C": C,
            "auc_base": mb["auc"], "auc_variant": mv["auc"], "auc_delta": delta,
            "auc_year_mean_base": mb["auc_year_mean"],
            "auc_year_mean_variant": mv["auc_year_mean"],
            "brier_base": mb["brier"], "brier_variant": mv["brier"],
            "delong_p_vs_base": p,
            "auc_variant_best_over_C_grid": max(grid),
            "best_C_for_variant": float(C_GRID[int(np.argmax(grid))]),
            "kept": bool(delta > KEEP_GAIN),
        })
        print(f"{name:13s} base={mb['auc']:.4f} variant={mv['auc']:.4f} "
              f"delta={delta:+.4f} kept={delta > KEEP_GAIN}")
    pd.DataFrame(rows).to_csv(TABLES / "logreg_feature_experiments.csv", index=False)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load_train()

    table, chosen = c_search(df)
    pick_auc = None
    if (OOF_DIR / "pick_only.csv").exists():
        p = pd.read_csv(OOF_DIR / "pick_only.csv")
        pick_auc = compute_metrics(p.y_true, p.y_prob)["auc"]
    plot_c_search(table, chosen, pick_auc)
    print(f"chosen C: {chosen}")
    frozen = {"logreg_stats": models.C_LOGREG_STATS,
              "logreg_stats_pick": models.C_LOGREG_STATS_PICK}
    for name, c in chosen.items():
        if not np.isclose(frozen[name], c):
            print(f"NOTE: src/models.py freezes C={frozen[name]:g} for {name}, "
                  f"but this search chose C={c:g}.")

    feature_experiments(df, chosen)
    print("written: results/tables/logreg_C_search.csv, "
          "results/tables/logreg_feature_experiments.csv, figures/logreg_C_search.png")
