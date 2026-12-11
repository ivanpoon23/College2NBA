"""Forward-chaining (expanding-window) validation over draft years.

For validation year Y the model is trained on every draft class before Y and
predicts class Y. The default validation years are 2016-2020, so the first
fold trains on 2010-2015.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ID_COL, ROOT, TARGET, YEAR_COL

OOF_DIR = ROOT / "results" / "oof"

# Columns of every prediction file (results/oof/*.csv and results/test/*.csv).
PRED_COLUMNS = [ID_COL, YEAR_COL, "pick", "round", "y_true", "y_prob", "model"]


def forward_chain_splits(df: pd.DataFrame, val_years=range(2016, 2021)):
    """Yield (train_idx, val_idx, year) as positional index arrays into df."""
    years = df[YEAR_COL].to_numpy()
    for year in val_years:
        train_idx = np.flatnonzero(years < year)
        val_idx = np.flatnonzero(years == year)
        if len(val_idx) == 0:
            raise ValueError(f"no rows for validation year {year}")
        if len(train_idx) == 0:
            raise ValueError(f"no training rows before {year}")
        yield train_idx, val_idx, year


def fc_predict(make_pipeline, df: pd.DataFrame, features, model_name: str,
               val_years=range(2016, 2021), save: bool = True,
               out_dir: Path = OOF_DIR) -> pd.DataFrame:
    """Forward-chained out-of-fold predictions for one model.

    make_pipeline: zero-argument callable returning an unfitted sklearn
        estimator/Pipeline that accepts a DataFrame of `features` and has
        predict_proba. A fresh one is built for every fold.
    Returns a DataFrame with PRED_COLUMNS (one row per validation player) and,
    if save=True, writes it to results/oof/<model_name>.csv.
    """
    features = list(features)
    parts = []
    for train_idx, val_idx, year in forward_chain_splits(df, val_years):
        train, val = df.iloc[train_idx], df.iloc[val_idx]
        model = make_pipeline()
        model.fit(train[features], train[TARGET].to_numpy())
        prob = model.predict_proba(val[features])[:, 1]
        parts.append(pd.DataFrame({
            ID_COL: val[ID_COL].to_numpy(),
            YEAR_COL: year,
            "pick": val["pick"].to_numpy(),
            "round": val["round"].to_numpy(),
            "y_true": val[TARGET].to_numpy().astype(int),
            "y_prob": prob,
            "model": model_name,
        }))
    out = pd.concat(parts, ignore_index=True)[PRED_COLUMNS]
    if save:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_dir / f"{model_name}.csv", index=False)
    return out
