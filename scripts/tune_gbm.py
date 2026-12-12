"""Grid search for the two gradient-boosting models (validation only).

    python scripts/tune_gbm.py
Writes results/tables/gbm_grid_search.csv. Every run uses fc_predict(save=False),
so results/oof/ keeps one file per registered model. test.csv is never loaded.

Grid (24 settings): max_depth in {2, 3, 4}, n_estimators in {100, 300},
learning_rate in {0.03, 0.1}, min_child_weight in {1, 5}, with subsample and
colsample_bytree fixed at 0.8. Each setting is scored by pooled forward-chained
out-of-fold AUC (2016-2020).

Selection rule: among the settings whose AUC is within 0.005 of the best, take
the shallowest (smallest max_depth), then the smallest (fewest n_estimators),
and among those the highest AUC.
"""
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import models  # noqa: E402
from src.cv import fc_predict  # noqa: E402
from src.data import FEATURES_PICK, FEATURES_STATS, load_train  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402

TABLE = ROOT / "results" / "tables" / "gbm_grid_search.csv"

MAX_DEPTHS = [2, 3, 4]
N_ESTIMATORS = [100, 300]
LEARNING_RATES = [0.03, 0.1]
MIN_CHILD_WEIGHTS = [1, 5]
TOL = 0.005
PARAM_NAMES = ["max_depth", "n_estimators", "learning_rate", "min_child_weight"]


def grid():
    """All 24 settings as a list of dicts."""
    settings = []
    for max_depth in MAX_DEPTHS:
        for n_estimators in N_ESTIMATORS:
            for learning_rate in LEARNING_RATES:
                for min_child_weight in MIN_CHILD_WEIGHTS:
                    settings.append({"max_depth": max_depth,
                                     "n_estimators": n_estimators,
                                     "learning_rate": learning_rate,
                                     "min_child_weight": min_child_weight})
    return settings


def score(features, setting, df):
    """Pooled out-of-fold metrics and the mean per-year AUC for one setting."""
    make_pipeline = partial(models.make_gbm, features, **setting)
    oof = fc_predict(make_pipeline, df, features, "search", save=False)
    m = compute_metrics(oof.y_true, oof.y_prob)
    year_aucs = []
    for _, g in oof.groupby("draft_year"):
        year_aucs.append(compute_metrics(g.y_true, g.y_prob)["auc"])
    m["auc_year_mean"] = float(np.mean(year_aucs))
    round2 = oof[oof["round"] == 2]
    m["auc_round2"] = compute_metrics(round2.y_true, round2.y_prob)["auc"]
    return m


def choose(table):
    """Index of the chosen row in one model's part of the grid table (see module docstring)."""
    close = table[table["auc"] >= table["auc"].max() - TOL]
    close = close.sort_values(["max_depth", "n_estimators", "auc"],
                              ascending=[True, True, False])
    return close.index[0]


def main():
    df = load_train()
    rows = []
    for name, features in (("gbm_stats", FEATURES_STATS), ("gbm_stats_pick", FEATURES_PICK)):
        for setting in grid():
            m = score(features, setting, df)
            row = {"model": name}
            row.update(setting)
            row.update(m)
            rows.append(row)
            print(f"{name:15s} depth={setting['max_depth']} n={setting['n_estimators']:<3d} "
                  f"lr={setting['learning_rate']:<4} mcw={setting['min_child_weight']} "
                  f"auc={m['auc']:.4f}")
    table = pd.DataFrame(rows)
    table["best_auc"] = table.groupby("model")["auc"].transform("max")
    table["chosen"] = False

    frozen = {"gbm_stats": models.GBM_PARAMS_STATS,
              "gbm_stats_pick": models.GBM_PARAMS_STATS_PICK}
    for name, part in table.groupby("model"):
        idx = choose(part)
        table.loc[idx, "chosen"] = True
        chosen = {}
        for p in PARAM_NAMES:
            chosen[p] = table.loc[idx, p].item()
        print(f"chosen for {name}: {chosen}  auc={table.loc[idx, 'auc']:.4f} "
              f"(best {table.loc[idx, 'best_auc']:.4f})")
        for p in PARAM_NAMES:
            if not np.isclose(frozen[name][p], chosen[p]):
                print(f"NOTE: src/models.py freezes {p}={frozen[name][p]} for {name}, "
                      f"but this search chose {chosen[p]}.")

    columns = ["model"] + PARAM_NAMES + ["auc", "auc_year_mean", "auc_round2", "accuracy",
                                         "brier", "log_loss", "best_auc", "chosen"]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table[columns].to_csv(TABLE, index=False)
    print(f"written: {TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
