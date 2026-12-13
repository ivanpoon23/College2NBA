"""The one-time test evaluation (Task 3, step 7). Run it only after the FREEZE commit.

    python scripts/run_test.py
For each of the six models in MODELS, refits on all of train.csv (2010-2020) with
the frozen settings, predicts test.csv (2021-2023) and writes results/test/<model>.csv.
Then writes results/tables/test_metrics.csv: compare_models against pick_only (AUC,
accuracy, Brier and log-loss with 2000-sample bootstrap 95% CIs, DeLong and
McNemar p-values, overall and by round), plus the GBM-vs-logistic tests in the
columns vs_logreg_* (gbm_stats vs logreg_stats, gbm_stats_pick vs logreg_stats_pick).

The test set is meant to be used once, so the script stops if results/test/
already holds predictions. After a bug fix (never a model change) re-run it
with --rerun and record the re-run in HANDOFF_3.md.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.cv import PRED_COLUMNS  # noqa: E402
from src.data import ID_COL, TARGET, YEAR_COL, load_test, load_train  # noqa: E402
from src.evaluate import compare_models, paired_tests  # noqa: E402
from src.models import MODELS  # noqa: E402

BASELINE = "pick_only"
GBM_VS_LOGREG = [("gbm_stats", "logreg_stats"), ("gbm_stats_pick", "logreg_stats_pick")]
TEST_DIR = ROOT / "results" / "test"
TABLE = ROOT / "results" / "tables" / "test_metrics.csv"


def predict_holdout(train: pd.DataFrame, holdout: pd.DataFrame) -> dict:
    """Fit every model in MODELS on `train` and predict `holdout`.

    Returns {model_name: DataFrame with PRED_COLUMNS, one row per holdout player}.
    """
    preds = {}
    for name, spec in MODELS.items():
        model = spec.make_pipeline()
        model.fit(train[spec.features], train[TARGET].to_numpy())
        prob = model.predict_proba(holdout[spec.features])[:, 1]
        preds[name] = pd.DataFrame({
            ID_COL: holdout[ID_COL].to_numpy(),
            YEAR_COL: holdout[YEAR_COL].to_numpy(),
            "pick": holdout["pick"].to_numpy(),
            "round": holdout["round"].to_numpy(),
            "y_true": holdout[TARGET].to_numpy().astype(int),
            "y_prob": prob,
            "model": name,
        })[PRED_COLUMNS]
    return preds


def metrics_table(preds: dict) -> pd.DataFrame:
    """compare_models against pick_only, with the GBM-vs-logistic tests merged in."""
    table = compare_models(preds, baseline=BASELINE)
    pairs = paired_tests(preds, GBM_VS_LOGREG)
    pairs = pairs.rename(columns={"reference": "vs_logreg_model",
                                  "delong_p": "vs_logreg_delong_p",
                                  "mcnemar_b": "vs_logreg_mcnemar_b",
                                  "mcnemar_c": "vs_logreg_mcnemar_c",
                                  "mcnemar_p": "vs_logreg_mcnemar_p"})
    keep = ["model", "subset", "vs_logreg_model", "vs_logreg_delong_p",
            "vs_logreg_mcnemar_b", "vs_logreg_mcnemar_c", "vs_logreg_mcnemar_p"]
    return table.merge(pairs[keep], on=["model", "subset"], how="left", validate="one_to_one")


def write_predictions(preds: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in preds.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)


def main(rerun: bool = False):
    existing = []
    for name in MODELS:
        if (TEST_DIR / f"{name}.csv").exists():
            existing.append(name)
    if existing and not rerun:
        sys.exit(f"results/test/ already has predictions for {existing}. The test set is "
                 "used once; re-run with --rerun only to fix a bug, and note it in "
                 "HANDOFF_3.md.")

    train = load_train()
    test = load_test()
    print(f"train: {len(train)} rows, test: {len(test)} rows "
          f"(base rate {test[TARGET].mean():.3f})")
    preds = predict_holdout(train, test)
    write_predictions(preds, TEST_DIR)
    table = metrics_table(preds)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE, index=False)

    cols = ["model", "subset", "n", "auc", "auc_low", "auc_high", "accuracy", "brier",
            "log_loss", "delong_p", "mcnemar_p", "vs_logreg_delong_p", "vs_logreg_mcnemar_p"]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table[cols].round(4).to_string(index=False))
    print(f"written: results/test/<model>.csv for {len(preds)} models, "
          f"{TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main(rerun="--rerun" in sys.argv[1:])
