"""Run every model in MODELS through forward-chained validation (2016-2020).

Writes results/oof/<model>.csv for each model and
results/tables/validation_metrics.csv comparing them, with pick_only as the
baseline for the significance tests.

    python scripts/run_validation.py            # all models
    python scripts/run_validation.py lr xgb     # only these (table still uses every oof file present for MODELS)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.cv import OOF_DIR, fc_predict  # noqa: E402
from src.data import load_train  # noqa: E402
from src.evaluate import compare_models  # noqa: E402
from src.models import MODELS  # noqa: E402

BASELINE = "pick_only"
TABLE = ROOT / "results" / "tables" / "validation_metrics.csv"


def main(only=None):
    df = load_train()
    names = only or list(MODELS)
    for name in names:
        spec = MODELS[name]
        fc_predict(spec.make_pipeline, df, spec.features, name)
        print(f"oof written: results/oof/{name}.csv")

    files = {n: OOF_DIR / f"{n}.csv" for n in MODELS if (OOF_DIR / f"{n}.csv").exists()}
    table = compare_models(files, baseline=BASELINE)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table[table.subset == "all"][["model", "n", "auc", "auc_low", "auc_high", "auc_year_mean",
                                            "accuracy", "brier", "log_loss", "delong_p", "mcnemar_p"]]
              .round(4).to_string(index=False))
    print(f"table written: {TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
