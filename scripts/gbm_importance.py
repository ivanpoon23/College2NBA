"""Feature importance for the two frozen GBM models (training data only).

    python scripts/gbm_importance.py
Writes results/tables/gbm_importance.csv and figures/gbm_importance.png.
test.csv is never loaded.

Two measures, both per input column (as in FEATURES_STATS / FEATURES_PICK):
  gain         Each model is refit on all of train.csv. XGBoost's total gain is
               summed over every tree column that comes from the input column
               (its value, its missing-value indicator, and for pos the three
               one-hot columns), then divided by the model's total so the
               shares add up to 1.
  permutation  Out-of-fold setup: for each validation year 2016-2020 the model
               is fit on the earlier years and sklearn's permutation_importance
               (scoring="roc_auc", 20 repeats) shuffles each input column in the
               validation year. auc_drop is the mean drop in AUC over the five
               years, weighted by the number of players in each year.

The table also gives each column's rank in the matching logistic model
(results/tables/logreg_coefficients.csv, by |standardized coefficient|; a
column's missing indicator is not counted separately).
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
from sklearn.inspection import permutation_importance  # noqa: E402

from src import models  # noqa: E402
from src.cv import forward_chain_splits  # noqa: E402
from src.data import RANDOM_STATE, TARGET, load_train  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FIG = ROOT / "figures"
TABLES = ROOT / "results" / "tables"
TABLE = TABLES / "gbm_importance.csv"
TOP_N = 15
N_REPEATS = 20
GBM_TO_LOGREG = {"gbm_stats": "logreg_stats", "gbm_stats_pick": "logreg_stats_pick"}
LABELS = {"gbm_stats": "Stats only", "gbm_stats_pick": "Stats + pick"}


def input_column(tree_column, features):
    """Map a preprocessor output name to its input column.

    'num__age_draft' -> 'age_draft', 'num__missingindicator_obpm' -> 'obpm',
    'cat__pos_G' -> 'pos'.
    """
    name = tree_column.split("__", 1)[-1]
    if name.startswith("missingindicator_"):
        return name[len("missingindicator_"):]
    if name not in features and name.startswith("pos_"):
        return "pos"
    return name


def gain_shares(name, df):
    """Share of total gain for each input column, from a fit on all of train.csv."""
    spec = models.MODELS[name]
    pipe = spec.make_pipeline().fit(df[spec.features], df[TARGET].to_numpy())
    out_names = pipe.named_steps["prep"].get_feature_names_out()
    # XGBoost names the columns f0, f1, ... because it is given a numpy array.
    scores = pipe.named_steps["clf"].get_booster().get_score(importance_type="total_gain")
    gain = {}
    for feature in spec.features:
        gain[feature] = 0.0
    for key, value in scores.items():
        position = int(key[1:])
        gain[input_column(out_names[position], spec.features)] += value
    total = sum(gain.values())
    for feature in gain:
        gain[feature] = gain[feature] / total
    return gain


def permutation_drops(name, df):
    """Weighted mean (over validation years) and SD (across years) of the AUC drop."""
    spec = models.MODELS[name]
    per_year = []
    weights = []
    for train_idx, val_idx, year in forward_chain_splits(df):
        train, val = df.iloc[train_idx], df.iloc[val_idx]
        pipe = spec.make_pipeline().fit(train[spec.features], train[TARGET].to_numpy())
        result = permutation_importance(pipe, val[spec.features], val[TARGET].to_numpy(),
                                        scoring="roc_auc", n_repeats=N_REPEATS,
                                        random_state=RANDOM_STATE)
        per_year.append(result.importances_mean)
        weights.append(len(val_idx))
        print(f"  {name} {year}: done")
    per_year = np.array(per_year)
    mean = np.average(per_year, axis=0, weights=weights)
    sd = per_year.std(axis=0)
    drops = {}
    for i, feature in enumerate(spec.features):
        drops[feature] = (float(mean[i]), float(sd[i]))
    return drops


def logreg_ranks(logreg_name):
    """Rank of each input column in the logistic model by its largest |coefficient|."""
    coefs = pd.read_csv(TABLES / "logreg_coefficients.csv")
    coefs = coefs[(coefs.model == logreg_name) & (coefs["rank"] > 0)]
    best = {}
    for _, row in coefs.iterrows():
        feature = row.feature
        if feature.endswith("_missing"):
            continue
        if feature.startswith("pos_"):
            feature = "pos"
        if feature not in best or row.abs_coef > best[feature][0]:
            best[feature] = (row.abs_coef, row.coef)
    ordered = sorted(best, key=lambda f: -best[f][0])
    ranks = {}
    for i, feature in enumerate(ordered):
        ranks[feature] = (i + 1, best[feature][1])
    return ranks


def build_table(df):
    parts = []
    for name in GBM_TO_LOGREG:
        print(f"{name}: gain and permutation importance")
        gain = gain_shares(name, df)
        drops = permutation_drops(name, df)
        lr = logreg_ranks(GBM_TO_LOGREG[name])
        rows = []
        for feature in models.MODELS[name].features:
            lr_rank, lr_coef = lr.get(feature, (np.nan, np.nan))
            rows.append({"model": name, "feature": feature, "gain_share": gain[feature],
                         "perm_auc_drop": drops[feature][0],
                         "perm_auc_drop_sd_years": drops[feature][1],
                         "logreg_model": GBM_TO_LOGREG[name], "logreg_rank": lr_rank,
                         "logreg_coef": lr_coef})
        t = pd.DataFrame(rows)
        t["gain_rank"] = t.gain_share.rank(ascending=False, method="first").astype(int)
        t["perm_rank"] = t.perm_auc_drop.rank(ascending=False, method="first").astype(int)
        parts.append(t.sort_values("perm_rank"))
    cols = ["model", "feature", "perm_rank", "perm_auc_drop", "perm_auc_drop_sd_years",
            "gain_rank", "gain_share", "logreg_model", "logreg_rank", "logreg_coef"]
    return pd.concat(parts, ignore_index=True)[cols]


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(table):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), dpi=200)
    for row, name in enumerate(GBM_TO_LOGREG):
        t = table[table.model == name]
        perm = t.sort_values("perm_rank").head(TOP_N).iloc[::-1]
        gain = t.sort_values("gain_rank").head(TOP_N).iloc[::-1]

        ax = axes[row, 0]
        colors = []
        for v in perm.perm_auc_drop:
            colors.append(ORANGE if v > 0 else MUTED)
        ax.barh(perm.feature, perm.perm_auc_drop, xerr=perm.perm_auc_drop_sd_years,
                height=0.7, color=colors, edgecolor="white", linewidth=1,
                error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capsize": 0})
        ax.axvline(0, color=MUTED, lw=1)
        _style(ax)
        ax.set_title(f"{LABELS[name]}: permutation (drop in AUC)", loc="left",
                     color=INK, fontsize=10)

        ax = axes[row, 1]
        ax.barh(gain.feature, gain.gain_share, height=0.7, color=ORANGE,
                edgecolor="white", linewidth=1)
        _style(ax)
        ax.set_title(f"{LABELS[name]}: share of total gain", loc="left", color=INK,
                     fontsize=10)
    axes[1, 0].set_xlabel("Mean drop in validation AUC, 2016–2020 (bar: SD across years)",
                          color=INK, fontsize=8)
    axes[1, 1].set_xlabel("Share of total split gain (fit on 2010–2020)", color=INK,
                          fontsize=8)
    fig.suptitle(f"Top {TOP_N} input columns of the gradient-boosting models",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "gbm_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    table = build_table(load_train())
    table.to_csv(TABLE, index=False)
    plot(table)
    for name in GBM_TO_LOGREG:
        t = table[table.model == name].head(TOP_N)
        print(f"\n{name}")
        print(t[["perm_rank", "feature", "perm_auc_drop", "gain_rank", "gain_share",
                 "logreg_rank", "logreg_coef"]].round(4).to_string(index=False))
    print(f"\nwritten: {TABLE.relative_to(ROOT)}, figures/gbm_importance.png")
