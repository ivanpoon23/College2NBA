"""Model registry.

MODELS maps a model name to a ModelSpec:
    make_pipeline  zero-argument callable returning a fresh, unfitted sklearn
                   Pipeline that takes a DataFrame of `features`
    features       list of input columns (usually FEATURES_STATS or FEATURES_PICK)

scripts/run_validation.py runs every entry. To add a model, write a factory
function and register it (see HANDOFF_1.md for an example).
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.data import FEATURES_PICK, FEATURES_STATS, RANDOM_STATE, build_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    make_pipeline: Callable[[], Pipeline]
    features: list


def make_majority() -> Pipeline:
    """Predicts the training base rate for everyone (AUC 0.5)."""
    return Pipeline([
        ("prep", build_preprocessor(FEATURES_STATS, scale=False)),
        ("clf", DummyClassifier(strategy="prior")),
    ])


def make_pick_only() -> Pipeline:
    """Logistic regression on draft pick alone."""
    return Pipeline([
        ("prep", build_preprocessor(["pick"], scale=True)),
        ("clf", LogisticRegression(random_state=RANDOM_STATE)),
    ])


MODELS: dict[str, ModelSpec] = {
    "majority": ModelSpec(make_majority, list(FEATURES_STATS)),
    "pick_only": ModelSpec(make_pick_only, ["pick"]),
}


# Frozen 2026-12-11 by scripts/tune_logreg.py: the smallest C in np.logspace(-3, 2, 11)
# whose pooled out-of-fold AUC is within 0.005 of the best (results/tables/logreg_C_search.csv).
C_LOGREG_STATS = 1e-3
C_LOGREG_STATS_PICK = 10 ** -0.5  # 0.3162


def make_logreg(features, C: float = 1.0) -> Pipeline:
    """Scaled shared preprocessor followed by L2 logistic regression."""
    return Pipeline([
        ("prep", build_preprocessor(features, scale=True)),
        ("clf", LogisticRegression(C=C, solver="lbfgs", max_iter=5000,
                                   random_state=RANDOM_STATE)),
    ])


def make_logreg_stats(C: float = C_LOGREG_STATS) -> Pipeline:
    """L2 logistic regression on FEATURES_STATS (no draft position)."""
    return make_logreg(FEATURES_STATS, C)


def make_logreg_stats_pick(C: float = C_LOGREG_STATS_PICK) -> Pipeline:
    """L2 logistic regression on FEATURES_PICK (college stats plus pick)."""
    return make_logreg(FEATURES_PICK, C)


def _log_pick(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["pick"] = np.log(X["pick"].astype(float))
    return X


def make_logreg_log_pick(features, C: float = 1.0) -> Pipeline:
    """Like make_logreg, but replaces `pick` with log(pick) before preprocessing.

    Used for the log(pick) feature experiment; the input columns are unchanged, so
    `features` can still be FEATURES_PICK.
    """
    return Pipeline([
        ("log_pick", FunctionTransformer(_log_pick)),
        ("prep", build_preprocessor(features, scale=True)),
        ("clf", LogisticRegression(C=C, solver="lbfgs", max_iter=5000,
                                   random_state=RANDOM_STATE)),
    ])


MODELS["logreg_stats"] = ModelSpec(make_logreg_stats, list(FEATURES_STATS))
MODELS["logreg_stats_pick"] = ModelSpec(make_logreg_stats_pick, list(FEATURES_PICK))


# ---------------------------------------------------------------- gradient boosting (Task 3)
# Fixed for every GBM setting (not tuned).
GBM_FIXED = {"subsample": 0.8, "colsample_bytree": 0.8}

# Frozen 2026-12-12 by scripts/tune_gbm.py: of the 24-setting grid, the shallowest, then
# smallest, setting whose pooled out-of-fold AUC is within 0.005 of the best
# (results/tables/gbm_grid_search.csv).
#   gbm_stats:      AUC 0.6774; the best was 0.6790 at max_depth=4, n_estimators=100.
#   gbm_stats_pick: AUC 0.7970; this is also the best setting.
GBM_PARAMS_STATS = {"max_depth": 3, "n_estimators": 300, "learning_rate": 0.1,
                    "min_child_weight": 1}
GBM_PARAMS_STATS_PICK = {"max_depth": 2, "n_estimators": 100, "learning_rate": 0.03,
                         "min_child_weight": 1}


def make_gbm(features, max_depth: int = 3, n_estimators: int = 100,
             learning_rate: float = 0.1, min_child_weight: float = 1) -> Pipeline:
    """Unscaled shared preprocessor followed by an XGBoost classifier.

    subsample and colsample_bytree are fixed at 0.8 (GBM_FIXED). n_jobs=1 keeps
    the fits identical from machine to machine.
    """
    clf = XGBClassifier(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=GBM_FIXED["subsample"],
        colsample_bytree=GBM_FIXED["colsample_bytree"],
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return Pipeline([
        ("prep", build_preprocessor(features, scale=False)),
        ("clf", clf),
    ])


def make_gbm_stats() -> Pipeline:
    """Gradient-boosted trees on FEATURES_STATS (no draft position), frozen settings."""
    return make_gbm(FEATURES_STATS, **GBM_PARAMS_STATS)


def make_gbm_stats_pick() -> Pipeline:
    """Gradient-boosted trees on FEATURES_PICK (college stats plus pick), frozen settings."""
    return make_gbm(FEATURES_PICK, **GBM_PARAMS_STATS_PICK)


MODELS["gbm_stats"] = ModelSpec(make_gbm_stats, list(FEATURES_STATS))
MODELS["gbm_stats_pick"] = ModelSpec(make_gbm_stats_pick, list(FEATURES_PICK))
