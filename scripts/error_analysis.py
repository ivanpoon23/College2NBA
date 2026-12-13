"""Error analysis on the out-of-fold validation predictions (2016-2020, 246 players).

    python scripts/error_analysis.py
Reads results/oof/*.csv, results/tables/validation_metrics.csv and train.csv (for
names, final-season games and NBA games, which are used here only to describe
errors, never as features). test.csv is never loaded.

Writes:
  results/tables/error_analysis.csv          metrics for every model on groups of players
  results/tables/error_analysis_players.csv  one row per player: every model's
                                             probability, flags and miss ranks
  results/tables/validation_gbm_vs_logreg.csv DeLong and McNemar, GBM vs logistic
  figures/auc_by_round_validation.png        AUC with 95% CI by round
  figures/largest_misses_validation.png      pick vs predicted probability, misses named
  figures/calibration_validation.png         reliability curves, best model and pick_only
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
from sklearn.calibration import calibration_curve  # noqa: E402

from src.cv import OOF_DIR  # noqa: E402
from src.data import DATA_DIR, ID_COL  # noqa: E402
from src.evaluate import compute_metrics, paired_tests  # noqa: E402
from src.models import MODELS  # noqa: E402
from src.plotting import INK, MUTED, ORANGE, STYLE, style_axes as _style  # noqa: E402

FIG = ROOT / "figures"
TABLES = ROOT / "results" / "tables"

BASELINE = "pick_only"
# The non-baseline model with the highest pooled validation AUC (checked in main()).
BEST_MODEL = "gbm_stats_pick"
# Injury cases named in CLAUDE.md that fall in the validation years.
KNOWN_INJURY = ["willizi01", "murrade01", "valende01"]
TINY_GAMES = 10
N_MISSES = 10
N_CAL_BINS = 8

def load_players():
    """One row per validation player with every model's out-of-fold probability."""
    players = None
    for name in MODELS:
        oof = pd.read_csv(OOF_DIR / f"{name}.csv")
        if players is None:
            players = oof[[ID_COL, "draft_year", "round", "pick", "y_true"]].copy()
        part = oof[[ID_COL, "y_prob"]].rename(columns={"y_prob": f"p_{name}"})
        players = players.merge(part, on=ID_COL, how="inner", validate="one_to_one")
    assert len(players) == 246
    info = pd.read_csv(DATA_DIR / "train.csv")[
        [ID_COL, "player", "college", "games", "nba_g_season1", "nba_g_season2",
         "nba_g_season3"]]
    players = players.merge(info, on=ID_COL, how="left", validate="one_to_one")
    players["tiny_sample"] = players["games"] < TINY_GAMES
    players["known_injury"] = players[ID_COL].isin(KNOWN_INJURY)
    players["s2_20plus_no_s3"] = (players["nba_g_season2"] >= 20) & (players["y_true"] == 0)
    return players


def group_metrics(players):
    """Metrics for every model on each group of players."""
    groups = [("all", np.ones(len(players), bool)),
              ("round1", (players["round"] == 1).to_numpy()),
              ("round2", (players["round"] == 2).to_numpy())]
    for year in sorted(players["draft_year"].unique()):
        groups.append((f"year_{year}", (players["draft_year"] == year).to_numpy()))
    for year in sorted(players["draft_year"].unique()):
        mask = ((players["draft_year"] == year) & (players["round"] == 2)).to_numpy()
        groups.append((f"round2_year_{year}", mask))
    groups.append(("games_lt_10", players["tiny_sample"].to_numpy()))
    groups.append(("games_ge_10", (~players["tiny_sample"]).to_numpy()))
    groups.append(("known_injury", players["known_injury"].to_numpy()))
    groups.append(("s2_20plus_no_s3", players["s2_20plus_no_s3"].to_numpy()))

    rows = []
    for group, mask in groups:
        g = players[mask]
        y = g["y_true"].to_numpy()
        for name in MODELS:
            p = g[f"p_{name}"].to_numpy()
            m = compute_metrics(y, p)
            rows.append({"group": group, "model": name, "n": int(mask.sum()),
                         "base_rate": float(y.mean()), "mean_prob": float(p.mean()),
                         "auc": m["auc"], "accuracy": m["accuracy"], "brier": m["brier"],
                         "log_loss": m["log_loss"]})
    return pd.DataFrame(rows)


def add_miss_ranks(players):
    """Rank confident wrong predictions (wrong side of 0.5, largest |y - p| first)."""
    for name in (BEST_MODEL, BASELINE):
        p = players[f"p_{name}"]
        error = (players["y_true"] - p).abs()
        wrong = ((p >= 0.5).astype(int) != players["y_true"])
        players[f"abs_error_{name}"] = error
        ranks = error.where(wrong).rank(ascending=False, method="first")
        players[f"miss_rank_{name}"] = ranks
    return players


def plot_auc_by_round(table):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=200, sharey=True)
    names = list(MODELS)[::-1]
    for ax, subset, title in ((axes[0], "round1", "Round 1 (126 players, 92% made it)"),
                              (axes[1], "round2", "Round 2 (120 players, 50% made it)")):
        for i, name in enumerate(names):
            r = table[(table.model == name) & (table.subset == subset)].iloc[0]
            s = STYLE[name]
            ax.plot([r.auc_low, r.auc_high], [i, i], color=s["color"], lw=2,
                    solid_capstyle="round")
            ax.plot([r.auc], [i], marker="o", ms=8, color=s["color"],
                    mfc=s["color"] if s["filled"] else "white", mew=2)
            ax.annotate(f"{r.auc:.2f}", (r.auc_high, i), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK)
        ax.axvline(0.5, color=MUTED, lw=1, ls=":")
        _style(ax, grid_axis="x")
        ax.set_xlim(0.1, 1.0)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Pooled out-of-fold AUC (95% bootstrap CI)", color=INK, fontsize=8)
    labels = []
    for name in names:
        labels.append(STYLE[name]["label"])
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(labels)
    axes[0].tick_params(axis="y", length=0)
    fig.suptitle("Validation AUC by draft round (2016–2020)", x=0.01, ha="left", color=INK,
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "auc_by_round_validation.png")
    plt.close(fig)


def plot_largest_misses(players):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    p = players[f"p_{BEST_MODEL}"]
    made = players["y_true"] == 1
    ax.scatter(players.loc[made, "pick"], p[made], s=22, color=INK, edgecolor="white",
               linewidth=0.8, label="Reached a 3rd season", zorder=3)
    ax.scatter(players.loc[~made, "pick"], p[~made], s=22, facecolor="white",
               edgecolor=ORANGE, linewidth=1.2, label="Did not", zorder=3)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    # Number the misses next to their points (odd ranks above, even below, so close
    # points do not collide) and list the names in the empty upper right.
    rank_col = f"miss_rank_{BEST_MODEL}"
    top = players[players[rank_col] <= N_MISSES].sort_values(rank_col)
    lines = []
    for _, r in top.iterrows():
        rank = int(r[rank_col])
        offset = (4, 3) if rank % 2 == 1 else (4, -10)
        ax.annotate(str(rank), (r.pick, r[f"p_{BEST_MODEL}"]), xytext=offset,
                    textcoords="offset points", fontsize=7, color=INK, fontweight="bold")
        line = f"{rank:>2}  {r.player} ({int(r.draft_year)}, pick {int(r.pick)}, "
        line = line + f"p = {r[f'p_{BEST_MODEL}']:.2f})"
        if r.known_injury:
            line = line + ", injury"
        lines.append(line)
    ax.text(0.99, 0.98, "Most confident misses\n" + "\n".join(lines), transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=INK, family="monospace",
            linespacing=1.4)
    _style(ax)
    ax.set_xlabel("Draft pick", color=INK, fontsize=9)
    ax.set_ylabel(f"Out-of-fold probability ({STYLE[BEST_MODEL]['label']})", color=INK,
                  fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_title("Predicted probability by draft pick, validation 2016–2020 "
                 f"({N_MISSES} most confident misses numbered)",
                 loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "largest_misses_validation.png")
    plt.close(fig)


def plot_calibration(players):
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=200)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    for name in (BASELINE, BEST_MODEL):
        s = STYLE[name]
        frac, mean_pred = calibration_curve(players["y_true"], players[f"p_{name}"],
                                            n_bins=N_CAL_BINS, strategy="quantile")
        ax.plot(mean_pred, frac, color=s["color"], ls=s["ls"], lw=2, marker="o", ms=6,
                mec="white", mew=1.2, label=s["label"])
    _style(ax, grid_axis="both")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Mean predicted probability (8 equal-count bins)", color=INK, fontsize=9)
    ax.set_ylabel("Share that reached a 3rd season", color=INK, fontsize=9)
    ax.set_title("Calibration on validation (2016–2020, 246 players)", loc="left",
                 color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_validation.png")
    plt.close(fig)


def main():
    validation = pd.read_csv(TABLES / "validation_metrics.csv")
    overall = validation[(validation.subset == "all") & (validation.model != BASELINE)
                         & (validation.model != "majority")]
    best = overall.sort_values("auc", ascending=False).iloc[0].model
    assert best == BEST_MODEL, f"best validation model is now {best}"

    players = add_miss_ranks(load_players())
    summary = group_metrics(players)
    summary.to_csv(TABLES / "error_analysis.csv", index=False)
    players.to_csv(TABLES / "error_analysis_players.csv", index=False)
    oof_files = {}
    for name in MODELS:
        oof_files[name] = OOF_DIR / f"{name}.csv"
    pairs = paired_tests(oof_files, [("gbm_stats", "logreg_stats"),
                                     ("gbm_stats_pick", "logreg_stats_pick")])
    pairs.to_csv(TABLES / "validation_gbm_vs_logreg.csv", index=False)
    print(pairs.round(4).to_string(index=False))

    plot_auc_by_round(validation)
    plot_largest_misses(players)
    plot_calibration(players)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        keep = summary.model.isin([BASELINE, "logreg_stats_pick", BEST_MODEL])
        print(summary[keep].round(3).to_string(index=False))
        for name in (BEST_MODEL, BASELINE):
            col = f"miss_rank_{name}"
            top = players[players[col] <= N_MISSES].sort_values(col)
            print(f"\nlargest misses, {name}")
            print(top[["player", "draft_year", "pick", "y_true", f"p_{name}", "games",
                       "nba_g_season2", "nba_g_season3", "known_injury"]]
                  .round(3).to_string(index=False))
    print("\nwritten: results/tables/error_analysis.csv, "
          "results/tables/error_analysis_players.csv, figures/auc_by_round_validation.png, "
          "figures/largest_misses_validation.png, figures/calibration_validation.png")


if __name__ == "__main__":
    main()
