"""Run with `python -m pytest tests` or `python tests/test_models.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import models  # noqa: E402
from src.data import FEATURES_PICK, FEATURES_STATS, TARGET, load_train  # noqa: E402


def test_logreg_models_registered_with_frozen_c():
    assert models.MODELS["logreg_stats"].features == list(FEATURES_STATS)
    assert models.MODELS["logreg_stats_pick"].features == list(FEATURES_PICK)
    assert "pick" not in models.MODELS["logreg_stats"].features
    assert np.isclose(models.MODELS["logreg_stats"].make_pipeline()
                      .named_steps["clf"].C, models.C_LOGREG_STATS)
    assert np.isclose(models.MODELS["logreg_stats_pick"].make_pipeline()
                      .named_steps["clf"].C, models.C_LOGREG_STATS_PICK)
    # The frozen values are points of the searched grid np.logspace(-3, 2, 11).
    grid = np.logspace(-3, 2, 11)
    for c in (models.C_LOGREG_STATS, models.C_LOGREG_STATS_PICK):
        assert np.isclose(grid, c).any()


def test_logreg_pipelines_fit_and_predict():
    df = load_train()
    for name in ("logreg_stats", "logreg_stats_pick"):
        spec = models.MODELS[name]
        pipe = spec.make_pipeline().fit(df[spec.features], df[TARGET])
        prob = pipe.predict_proba(df[spec.features])[:, 1]
        assert prob.shape == (len(df),)
        assert np.all((prob > 0) & (prob < 1))


def test_log_pick_changes_only_pick():
    df = load_train()[FEATURES_PICK]
    out = models._log_pick(df)
    assert np.allclose(out["pick"], np.log(df["pick"]))
    other = [c for c in FEATURES_PICK if c != "pick"]
    assert out[other].equals(df[other])
    assert df["pick"].min() >= 1  # input untouched, log defined


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
