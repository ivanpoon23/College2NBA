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

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import FEATURES_STATS, RANDOM_STATE, build_preprocessor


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
